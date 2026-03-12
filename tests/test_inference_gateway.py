from __future__ import annotations

import json

import httpx
import pytest

from tools.openrouter import InferenceGateway, ModelValidationError, ProviderConfig


async def immediate_sleep(_: float) -> None:
    return None


@pytest.mark.asyncio
async def test_gateway_retries_then_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    primary_attempts = {"count": 0}

    def primary_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            primary_attempts["count"] += 1
            return httpx.Response(500, json={"error": "upstream failed"})
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"data": [{"id": "primary-model", "supported_parameters": ["tools"]}]},
            )
        raise AssertionError(f"unexpected path: {request.url.path}")

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "id": "resp_fallback",
                    "model": "fallback-model",
                    "choices": [{"message": {"role": "assistant", "content": "hello from fallback"}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "cost": 0.12},
                },
            )
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"data": [{"id": "fallback-model", "supported_parameters": ["tools"]}]},
            )
        raise AssertionError(f"unexpected path: {request.url.path}")

    gateway = InferenceGateway(
        primary=ProviderConfig(
            name="openrouter",
            api_key="primary",
            base_url="https://primary.example/v1",
            model="primary-model",
        ),
        fallback=ProviderConfig(
            name="chutes",
            api_key="fallback",
            base_url="https://fallback.example/v1",
            model="fallback-model",
        ),
    )
    primary_client = httpx.AsyncClient(
        base_url="https://primary.example/v1",
        transport=httpx.MockTransport(primary_handler),
    )
    fallback_client = httpx.AsyncClient(
        base_url="https://fallback.example/v1",
        transport=httpx.MockTransport(fallback_handler),
    )
    monkeypatch.setattr("tools.openrouter.asyncio.sleep", immediate_sleep)
    monkeypatch.setattr(
        gateway,
        "_client_for",
        lambda provider: primary_client if provider.name == "openrouter" else fallback_client,
    )

    result = await gateway.complete(messages=[{"role": "user", "content": "hi"}], tools=[])

    assert result.provider == "chutes"
    assert result.content == "hello from fallback"
    assert primary_attempts["count"] == 2
    await primary_client.aclose()
    await fallback_client.aclose()


@pytest.mark.asyncio
async def test_validate_models_rejects_non_tool_model() -> None:
    gateway = InferenceGateway(
        primary=ProviderConfig(
            name="openrouter",
            api_key="primary",
            base_url="https://primary.example/v1",
            model="no-tools-model",
        ),
    )
    client = httpx.AsyncClient(
        base_url="https://primary.example/v1",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={"data": [{"id": "no-tools-model", "supported_parameters": ["temperature"]}]},
            )
        ),
    )
    gateway._client_for = lambda provider: client  # type: ignore[method-assign]

    with pytest.raises(ModelValidationError):
        await gateway.validate_models()

    await client.aclose()


@pytest.mark.asyncio
async def test_gateway_parses_tool_calls_and_estimated_cost() -> None:
    gateway = InferenceGateway(
        primary=ProviderConfig(
            name="openrouter",
            api_key="primary",
            base_url="https://primary.example/v1",
            model="tool-model",
            input_cost_per_1m=1.0,
            output_cost_per_1m=2.0,
        ),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "id": "resp_tool",
                    "model": "tool-model",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_positions",
                                            "arguments": json.dumps({}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 1_000, "completion_tokens": 500},
                },
            )
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"data": [{"id": "tool-model", "supported_parameters": ["tools"]}]},
            )
        raise AssertionError(f"unexpected path: {request.url.path}")

    client = httpx.AsyncClient(
        base_url="https://primary.example/v1",
        transport=httpx.MockTransport(handler),
    )
    gateway._client_for = lambda provider: client  # type: ignore[method-assign]

    result = await gateway.complete(messages=[{"role": "user", "content": "hi"}], tools=[])

    assert result.tool_calls[0].name == "get_positions"
    assert result.cost_usd == pytest.approx(0.002)
    await client.aclose()
