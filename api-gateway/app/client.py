"""Async HTTP client for delegating validated PCG requests to agent-orchestrator."""

from collections.abc import AsyncIterator

import httpx

from app.errors import GatewayError
from app.schemas import OrchestrateResponse


def _extract_downstream_error(response: httpx.Response) -> GatewayError:
    """Parse standard downstream error JSON or map to SERVICE_UNAVAILABLE."""
    try:
        payload = response.json()
        err = payload.get("error")
        if isinstance(err, dict) and "code" in err and "message" in err:
            return GatewayError(
                status_code=response.status_code,
                code=str(err["code"]),
                message=str(err["message"]),
            )
    except ValueError:
        pass

    return GatewayError(
        status_code=502,
        code="SERVICE_UNAVAILABLE",
        message=f"Downstream agent-orchestrator returned HTTP {response.status_code}.",
    )


def _build_multipart_payload(
    audio_bytes: bytes,
    session_id: str | None,
    anonymized_patient_hash: str | None,
    prompt: str | None,
    question: str | None,
) -> tuple[dict[str, tuple[str, bytes, str]], dict[str, str]]:
    """Build privacy-safe multipart form payload without leaking raw patient filenames."""
    files = {"file": ("pcg_recording.wav", audio_bytes, "audio/wav")}
    data: dict[str, str] = {}
    if session_id:
        data["session_id"] = session_id
    if anonymized_patient_hash:
        data["anonymized_patient_hash"] = anonymized_patient_hash
    if prompt:
        data["prompt"] = prompt
    if question:
        data["question"] = question
    return files, data


class OrchestratorClient:
    """HTTP client communicating with agent-orchestrator over docker-network."""

    def __init__(self, http_client: httpx.AsyncClient, base_url: str) -> None:
        self._client = http_client
        self._base_url = base_url.rstrip("/")

    async def orchestrate(
        self,
        audio_bytes: bytes,
        session_id: str | None = None,
        anonymized_patient_hash: str | None = None,
        prompt: str | None = None,
        question: str | None = None,
    ) -> OrchestrateResponse:
        """Send validated audio and metadata to POST /api/v1/orchestrate."""
        files, data = _build_multipart_payload(
            audio_bytes, session_id, anonymized_patient_hash, prompt, question
        )
        url = f"{self._base_url}/api/v1/orchestrate"
        try:
            response = await self._client.post(url, files=files, data=data)
        except httpx.TimeoutException as exc:
            raise GatewayError(
                504,
                "SERVICE_TIMEOUT",
                "agent-orchestrator exceeded allotted SLA deadline.",
            ) from exc
        except httpx.RequestError as exc:
            raise GatewayError(
                502,
                "SERVICE_UNAVAILABLE",
                "agent-orchestrator is unreachable.",
            ) from exc

        if response.status_code >= 400:
            raise _extract_downstream_error(response)

        try:
            return OrchestrateResponse.model_validate(response.json())
        except Exception as exc:
            raise GatewayError(
                502,
                "SERVICE_UNAVAILABLE",
                "agent-orchestrator returned an invalid response payload.",
            ) from exc

    async def stream_orchestrate(
        self,
        audio_bytes: bytes,
        session_id: str | None = None,
        anonymized_patient_hash: str | None = None,
        prompt: str | None = None,
        question: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Stream SSE events from agent-orchestrator."""
        files, data = _build_multipart_payload(
            audio_bytes, session_id, anonymized_patient_hash, prompt, question
        )
        url = f"{self._base_url}/api/v1/orchestrate"
        headers = {"Accept": "text/event-stream"}

        try:
            async with self._client.stream(
                "POST", url, files=files, data=data, headers=headers
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise _extract_downstream_error(response)
                async for chunk in response.aiter_bytes():
                    if chunk:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise GatewayError(
                504,
                "SERVICE_TIMEOUT",
                "agent-orchestrator exceeded allotted SLA deadline.",
            ) from exc
        except httpx.RequestError as exc:
            raise GatewayError(
                502,
                "SERVICE_UNAVAILABLE",
                "agent-orchestrator is unreachable.",
            ) from exc
