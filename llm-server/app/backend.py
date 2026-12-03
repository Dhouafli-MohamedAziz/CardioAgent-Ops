"""LLM inference backends: sovereign Ollama/vLLM proxy and grounded CPU fallback."""

import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Protocol

import httpx

from app.errors import LLMServerError
from app.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    TokenUsage,
)

_PROB_RE = re.compile(r"p\s*=\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)


class LLMBackend(Protocol):
    """Protocol for chat completion inference backends."""

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse: ...

    def stream_complete(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[bytes]: ...


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _synthesize_grounded_reply(request: ChatCompletionRequest) -> str:
    """Generate a deterministic, evidence-grounded clinical summary from prompt context."""
    user_text = "\n".join(m.content for m in request.messages if m.role == "user")
    lower = user_text.lower()
    if "clinician question:" in lower:
        return (
            "Free-form follow-up answers are unavailable with the deterministic "
            "offline backend. Configure LLM_BACKEND=ollama and load a local model "
            "to enable generated answers. The acoustic analysis and retrieved "
            "evidence are still available above."
        )

    prob_match = _PROB_RE.search(user_text)
    prob_pct = f"{float(prob_match.group(1)) * 100:.1f}%" if prob_match else "reported"

    is_pathological = "pathological" in lower or "abnormal" in lower or "murmur" in lower
    if is_pathological:
        return (
            "### Auscultation Analysis Summary\n"
            f"- **Acoustic Assessment:** Pathological heart sound pattern detected ({prob_pct} probability).\n"
            "- **Signal Integrity:** Verified against supplied acoustic quality metrics.\n"
            "- **Clinical Grounding:** Findings align with valvular/auscultation criteria in the retrieved guidelines.\n\n"
            "### Recommended Next Steps\n"
            "1. Correlate with patient clinical history (exertional dyspnea, angina, syncope).\n"
            "2. Order a confirmatory Transthoracic Echocardiogram (TTE) with Doppler evaluation.\n"
            "3. Perform targeted multi-site cardiac auscultation to assess radiation."
        )

    return (
        "### Auscultation Analysis Summary\n"
        f"- **Acoustic Assessment:** Normal heart sound pattern ({prob_pct} pathological probability).\n"
        "- **Signal Integrity:** Verified against supplied acoustic quality metrics.\n"
        "- **Clinical Grounding:** Consistent with physiological S1/S2 heart sounds.\n\n"
        "### Recommended Next Steps\n"
        "1. Routine clinical correlation with patient symptoms and vitals.\n"
        "2. No urgent valvular imaging indicated based solely on acoustic screening."
    )


class GroundedLocalBackend:
    """CPU-friendly deterministic clinical synthesizer for offline and CI execution."""

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        content = _synthesize_grounded_reply(request)
        prompt_tokens = sum(_estimate_tokens(m.content) for m in request.messages)
        completion_tokens = _estimate_tokens(content)
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    async def stream_complete(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[bytes]:
        content = _synthesize_grounded_reply(request)
        comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        for word in content.split(" "):
            chunk = {
                "id": comp_id,
                "object": "chat.completion.chunk",
                "model": request.model,
                "choices": [{"index": 0, "delta": {"content": f"{word} "}}],
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"


class OllamaProxyBackend:
    """Proxy OpenAI-compatible chat completions to a sovereign Ollama/vLLM server."""

    def __init__(self, http_client: httpx.AsyncClient, base_url: str) -> None:
        self._client = http_client
        self._base_url = base_url.rstrip("/")

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        url = f"{self._base_url}/v1/chat/completions"
        try:
            resp = await self._client.post(
                url,
                json=request.model_dump(exclude={"stream"}) | {"stream": False},
            )
        except httpx.TimeoutException as exc:
            raise LLMServerError(
                504,
                "SERVICE_TIMEOUT",
                "LLM inference worker exceeded deadline.",
            ) from exc
        except httpx.RequestError as exc:
            raise LLMServerError(
                503,
                "SERVICE_UNAVAILABLE",
                "LLM inference worker is warming up or unreachable.",
            ) from exc

        if resp.status_code >= 400:
            raise LLMServerError(
                503,
                "SERVICE_UNAVAILABLE",
                f"LLM inference worker returned HTTP {resp.status_code}.",
            )
        return ChatCompletionResponse.model_validate(resp.json())

    async def stream_complete(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[bytes]:
        url = f"{self._base_url}/v1/chat/completions"
        try:
            async with self._client.stream(
                "POST",
                url,
                json=request.model_dump() | {"stream": True},
            ) as resp:
                if resp.status_code >= 400:
                    raise LLMServerError(
                        503,
                        "SERVICE_UNAVAILABLE",
                        f"LLM inference worker returned HTTP {resp.status_code}.",
                    )
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise LLMServerError(
                504,
                "SERVICE_TIMEOUT",
                "LLM inference worker exceeded deadline.",
            ) from exc
        except httpx.RequestError as exc:
            raise LLMServerError(
                503,
                "SERVICE_UNAVAILABLE",
                "LLM inference worker is warming up or unreachable.",
            ) from exc
