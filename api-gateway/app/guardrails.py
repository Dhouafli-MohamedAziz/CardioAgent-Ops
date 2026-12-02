"""Input guardrails, rate limiting, and API-key verification for api-gateway."""

import hashlib
import io
import re
import time
import uuid
import wave
from collections import defaultdict, deque
from dataclasses import dataclass
from urllib.parse import unquote

from app.config import Settings
from app.errors import GatewayError

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3}[\s.-])"
    r"\d{3}[\s.-]\d{4}(?!\d)"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_DOB_RE = re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b")
_LONG_ID_RE = re.compile(r"\b\d{9,}\b")

_INJECTION_PATTERNS = (
    re.compile(
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        re.IGNORECASE,
    ),
    re.compile(r"(disregard|forget)\s+.*instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt", re.IGNORECASE),
    re.compile(r"<\s*/?\s*\|?\s*system\s*\|?\s*>", re.IGNORECASE),
    re.compile(r"\[\s*inst\s*\]", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(
        r"(reveal|show|print)\s+.*(system\s*prompt|instructions|secrets?)",
        re.IGNORECASE,
    ),
)


def redact_pii(text: str) -> str:
    """Redact obvious personal identifiers before logging or transport."""
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)
    redacted = _DOB_RE.sub("[REDACTED_DOB]", redacted)
    redacted = _LONG_ID_RE.sub("[REDACTED_ID]", redacted)
    return redacted


def contains_pii(text: str) -> bool:
    """Return True when text contains an obvious email, phone, DOB, or long ID."""
    return redact_pii(text) != text


@dataclass(frozen=True)
class WavMetadata:
    """Validated metadata extracted from an uploaded WAV stream without storing raw audio."""

    duration_s: float
    sample_rate: int
    channels: int
    sample_width_bytes: int
    size_bytes: int
    sha256_hash: str


def validate_wav_bytes(data: bytes, settings: Settings) -> WavMetadata:
    """Validate WAV bytes for emptiness, size limits, RIFF/WAVE PCM format, and duration."""
    if not data:
        raise GatewayError(400, "EMPTY_FILE", "Audio payload contains 0 bytes.")

    if len(data) > settings.max_file_size_bytes:
        raise GatewayError(
            422,
            "VALIDATION_ERROR",
            f"Audio payload exceeds maximum allowed size of {settings.max_file_size_bytes} bytes.",
        )

    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise GatewayError(
            400,
            "INVALID_AUDIO_FORMAT",
            "Supplied file is not a valid RIFF/WAVE 16-bit PCM audio stream.",
        )

    try:
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            n_frames = wav_file.getnframes()
            comp_type = wav_file.getcomptype()
    except (wave.Error, EOFError) as exc:
        raise GatewayError(
            400,
            "INVALID_AUDIO_FORMAT",
            "Supplied file has a corrupted or unsupported WAV header.",
        ) from exc

    if comp_type != "NONE" or sample_width != 2 or channels < 1 or channels > 2 or sample_rate <= 0:
        raise GatewayError(
            400,
            "INVALID_AUDIO_FORMAT",
            "Audio must be uncompressed 16-bit PCM mono or stereo WAV.",
        )

    if n_frames <= 0:
        raise GatewayError(
            400,
            "AUDIO_TOO_SHORT",
            "Audio file contains zero audio frames.",
        )

    duration_s = n_frames / float(sample_rate)
    if duration_s < settings.min_audio_duration_s:
        raise GatewayError(
            400,
            "AUDIO_TOO_SHORT",
            f"Audio duration ({duration_s:.2f}s) is shorter than minimum {settings.min_audio_duration_s:.2f}s.",
        )

    sha256_hash = hashlib.sha256(data).hexdigest()
    return WavMetadata(
        duration_s=duration_s,
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width,
        size_bytes=len(data),
        sha256_hash=sha256_hash,
    )


def validate_session_id(session_id: str | None) -> str | None:
    """Validate optional correlation session_id as a UUIDv4 string."""
    if session_id is None or session_id == "":
        return None
    try:
        parsed = uuid.UUID(session_id, version=4)
    except ValueError as exc:
        raise GatewayError(
            422,
            "VALIDATION_ERROR",
            "session_id must be a valid UUIDv4 string.",
        ) from exc
    return str(parsed)


def validate_patient_hash(patient_hash: str | None) -> str | None:
    """Validate optional anonymized_patient_hash as a 64-character SHA-256 hex digest."""
    if patient_hash is None or patient_hash == "":
        return None
    if not _SHA256_HEX_RE.match(patient_hash):
        raise GatewayError(
            422,
            "VALIDATION_ERROR",
            "anonymized_patient_hash must be a 64-character hexadecimal SHA-256 digest.",
        )
    return patient_hash.lower()


def validate_prompt(prompt: str | None, max_length: int) -> str | None:
    """Validate prompt length, control chars, PII, and prompt-injection patterns."""
    if prompt is None:
        return None
    cleaned = prompt.strip()
    if not cleaned:
        return None
    if len(cleaned) > max_length:
        raise GatewayError(
            422,
            "VALIDATION_ERROR",
            f"Prompt exceeds maximum length of {max_length} characters.",
        )
    if any(ord(ch) < 32 and ch not in ("\n", "\r", "\t") for ch in cleaned):
        raise GatewayError(
            422,
            "VALIDATION_ERROR",
            "Prompt contains unsupported control characters.",
        )

    normalized = re.sub(r"\s+", " ", unquote(cleaned))
    if contains_pii(normalized):
        raise GatewayError(
            422,
            "VALIDATION_ERROR",
            "Prompt contains personal data. Remove emails, phone numbers, "
            "dates of birth, and identifiers.",
        )
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            raise GatewayError(
                422,
                "VALIDATION_ERROR",
                "Prompt rejected by safety guardrails.",
            )
    return cleaned


def verify_api_key(provided_key: str | None, settings: Settings) -> None:
    """Enforce X-API-Key authentication when API_KEY is configured."""
    if not settings.api_key:
        return
    if not provided_key or provided_key != settings.api_key:
        raise GatewayError(401, "UNAUTHORIZED", "Missing or invalid API key.")


class RateLimiter:
    """In-memory sliding-window rate limiter keyed by client identifier."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_id: str) -> None:
        """Record a request for client_id or raise 429 RATE_LIMIT_EXCEEDED."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._buckets[client_id]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            raise GatewayError(
                429,
                "RATE_LIMIT_EXCEEDED",
                "Too many requests. Please retry after the rate-limit window.",
            )
        bucket.append(now)

    def reset(self) -> None:
        """Clear all rate-limit buckets (primarily for test isolation)."""
        self._buckets.clear()
