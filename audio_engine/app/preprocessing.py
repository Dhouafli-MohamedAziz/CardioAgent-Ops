"""Single-source-of-truth audio preprocessing shared by training and serving."""

import hashlib
import io
import math
import wave
from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from app.config import Settings
from app.errors import AudioEngineError
from app.schemas import SignalQuality


@dataclass(frozen=True)
class PreprocessedAudio:
    """Result of deterministic PCG preprocessing."""

    windows: list[np.ndarray]
    duration_s: float
    signal_quality: SignalQuality
    sha256_hash: str


def load_wav_bytes(data: bytes, settings: Settings) -> tuple[np.ndarray, int]:
    """Decode 16-bit PCM WAV bytes into a mono float32 waveform in [-1.0, 1.0]."""
    if not data:
        raise AudioEngineError(400, "EMPTY_FILE", "Audio payload contains 0 bytes.")

    if len(data) > settings.max_file_size_bytes:
        raise AudioEngineError(
            422,
            "VALIDATION_ERROR",
            f"Audio payload exceeds maximum allowed size of {settings.max_file_size_bytes} bytes.",
        )

    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioEngineError(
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
            raw_frames = wav_file.readframes(n_frames)
    except (wave.Error, EOFError) as exc:
        raise AudioEngineError(
            400,
            "INVALID_AUDIO_FORMAT",
            "Supplied file has a corrupted or unsupported WAV header.",
        ) from exc

    if comp_type != "NONE" or sample_width != 2 or channels < 1 or channels > 2 or sample_rate <= 0:
        raise AudioEngineError(
            400,
            "INVALID_AUDIO_FORMAT",
            "Audio must be uncompressed 16-bit PCM mono or stereo WAV.",
        )

    if n_frames <= 0:
        raise AudioEngineError(400, "AUDIO_TOO_SHORT", "Audio file contains zero audio frames.")

    pcm = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels == 2:
        pcm = pcm.reshape(-1, 2).mean(axis=1)
    return pcm, sample_rate


def resample_audio(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a 1D waveform deterministically from orig_sr to target_sr."""
    if orig_sr == target_sr:
        return waveform.astype(np.float32, copy=False)
    divisor = math.gcd(orig_sr, target_sr)
    up = target_sr // divisor
    down = orig_sr // divisor
    resampled = resample_poly(waveform, up=up, down=down)
    return resampled.astype(np.float32)


def compute_signal_quality(waveform: np.ndarray, settings: Settings) -> SignalQuality:
    """Compute RMS energy, clipped sample ratio, and silence flag."""
    if waveform.size == 0:
        return SignalQuality(rms=0.0, clipped_ratio=0.0, is_silent=True)
    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    clipped_ratio = float(
        np.mean(np.abs(waveform) >= settings.clip_amplitude_threshold)
    )
    is_silent = rms < settings.silence_rms_threshold
    return SignalQuality(rms=rms, clipped_ratio=clipped_ratio, is_silent=is_silent)


def validate_signal_quality(quality: SignalQuality, settings: Settings) -> None:
    """Reject silent or heavily clipped recordings with 422 SIGNAL_DEGRADED."""
    if quality.is_silent:
        raise AudioEngineError(
            422,
            "SIGNAL_DEGRADED",
            f"Signal is silent (RMS energy {quality.rms:.4f} below minimum threshold {settings.silence_rms_threshold:.4f}).",
        )
    if quality.clipped_ratio > settings.max_clipped_ratio:
        raise AudioEngineError(
            422,
            "SIGNAL_DEGRADED",
            f"Signal exhibits excessive clipping ({quality.clipped_ratio:.3f} exceeds limit {settings.max_clipped_ratio:.3f}).",
        )


def normalize_waveform(waveform: np.ndarray) -> np.ndarray:
    """Remove DC offset and peak-normalize waveform to [-1.0, 1.0]."""
    centered = waveform - np.mean(waveform)
    peak = float(np.max(np.abs(centered))) if centered.size > 0 else 0.0
    if peak > 1e-8:
        centered = centered / peak
    return centered.astype(np.float32)


def slice_windows(
    waveform: np.ndarray,
    sample_rate: int,
    window_duration_s: float,
    window_hop_s: float,
) -> list[np.ndarray]:
    """Slice a 1D waveform into fixed-duration sliding windows."""
    win_samples = round(window_duration_s * sample_rate)
    hop_samples = round(window_hop_s * sample_rate)
    if win_samples <= 0 or hop_samples <= 0:
        raise ValueError("Window duration and hop must yield positive sample counts.")

    if waveform.size < win_samples:
        actual_s = waveform.size / float(sample_rate)
        raise AudioEngineError(
            400,
            "AUDIO_TOO_SHORT",
            f"Audio duration ({actual_s:.2f}s) is shorter than minimum window ({window_duration_s:.2f}s).",
        )

    windows: list[np.ndarray] = []
    for start in range(0, waveform.size - win_samples + 1, hop_samples):
        windows.append(waveform[start : start + win_samples])
    return windows


def preprocess_wav_bytes(data: bytes, settings: Settings) -> PreprocessedAudio:
    """Run the full deterministic PCG preprocessing pipeline on raw WAV bytes."""
    raw_waveform, orig_sr = load_wav_bytes(data, settings)
    duration_s = raw_waveform.size / float(orig_sr)

    if duration_s < settings.min_audio_duration_s:
        raise AudioEngineError(
            400,
            "AUDIO_TOO_SHORT",
            f"Audio duration ({duration_s:.2f}s) is shorter than minimum {settings.min_audio_duration_s:.2f}s.",
        )

    quality = compute_signal_quality(raw_waveform, settings)
    validate_signal_quality(quality, settings)

    resampled = resample_audio(raw_waveform, orig_sr, settings.target_sample_rate)
    normalized = normalize_waveform(resampled)
    windows = slice_windows(
        normalized,
        sample_rate=settings.target_sample_rate,
        window_duration_s=settings.window_duration_s,
        window_hop_s=settings.window_hop_s,
    )
    sha256_hash = hashlib.sha256(data).hexdigest()
    return PreprocessedAudio(
        windows=windows,
        duration_s=duration_s,
        signal_quality=quality,
        sha256_hash=sha256_hash,
    )
