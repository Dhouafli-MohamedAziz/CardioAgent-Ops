"""Offline unit and API tests for the CardioAgent-Ops llm-server microservice."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from app.config import Settings
from app.main import create_app


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


@asynccontextmanager
async def _async_client(
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings=settings or Settings(), http_client=http_client)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        yield client


@pytest.mark.anyio
async def test_health_endpoint() -> None:
    async with _async_client() as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "llm-server"
    assert body["backend"] == "grounded"


@pytest.mark.anyio
async def test_grounded_chat_completion_pathological_and_normal() -> None:
    async with _async_client() as client:
        patho = await client.post(
            "/v1/chat/completions",
            json={
                "model": "meditron-7b",
                "temperature": 0.1,
                "max_tokens": 512,
                "messages": [
                    {"role": "system", "content": "You are CardioAgent."},
                    {
                        "role": "user",
                        "content": "Acoustic Model Prediction: pathological (p=0.875, 5 windows).",
                    },
                ],
            },
        )
        normal = await client.post(
            "/v1/chat/completions",
            json={
                "model": "meditron-7b",
                "messages": [
                    {
                        "role": "user",
                        "content": "Acoustic Model Prediction: normal (p=0.120, 4 windows).",
                    }
                ],
            },
        )

    assert patho.status_code == 200
    p_data = patho.json()
    assert p_data["object"] == "chat.completion"
    assert p_data["choices"][0]["message"]["role"] == "assistant"
    assert "Transthoracic Echocardiogram" in p_data["choices"][0]["message"]["content"]
    assert p_data["usage"]["total_tokens"] > 0

    assert normal.status_code == 200
    assert "physiological S1/S2" in normal.json()["choices"][0]["message"]["content"]


@pytest.mark.anyio
async def test_grounded_backend_explains_free_form_question_limitation() -> None:
    async with _async_client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "meditron-7b",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Acoustic Model Prediction: normal (p=0.120).\n"
                            "Clinician Question: What does this result mean?"
                        ),
                    }
                ],
            },
        )

    assert resp.status_code == 200
    content = resp.json()["choices"][0]["message"]["content"]
    assert "Free-form follow-up answers are unavailable" in content
    assert "LLM_BACKEND=ollama" in content


@pytest.mark.anyio
async def test_grounded_streaming_sse() -> None:
    async with _async_client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "meditron-7b",
                "stream": True,
                "messages": [
                    {"role": "user", "content": "pathological (p=0.90)"}
                ],
            },
        )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert "data: [DONE]" in resp.text


@pytest.mark.anyio
async def test_ollama_proxy_error_handling() -> None:
    def failing_handler(request: httpx.Request) -> Any:
        raise httpx.ConnectError("ollama down", request=request)

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(failing_handler))
    settings = Settings(llm_backend="ollama", ollama_base_url="http://ollama:11435")

    async with _async_client(settings=settings, http_client=mock_http) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "meditron-7b",
                "messages": [{"role": "user", "content": "Analyze"}],
            },
        )
    await mock_http.aclose()
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "SERVICE_UNAVAILABLE"


@pytest.mark.anyio
async def test_validation_error_format() -> None:
    async with _async_client() as client:
        resp = await client.post("/v1/chat/completions", json={"messages": []})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "VALIDATION_ERROR"
