from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

import httpx


class InferenceError(RuntimeError):
    """Base inference failure."""


class ModelValidationError(InferenceError):
    """Raised when a configured model does not support tool calling."""


@dataclass(slots=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class CompletionResult:
    provider: str
    model: str
    assistant_message: dict[str, Any]
    content: str
    tool_calls: list[ToolCall]
    usage: dict[str, Any]
    cost_usd: float
    response_id: str | None = None


def supports_tool_calling(model_payload: dict[str, Any]) -> bool:
    supported = set(model_payload.get("supported_parameters", []) or [])
    capability_flags = {
        "tools",
        "tool_choice",
        "function_calling",
    }
    if capability_flags & supported:
        return True
    architecture = model_payload.get("architecture", {})
    modalities = set(architecture.get("input_modalities", []) or [])
    return "tool_use" in modalities


@dataclass(slots=True)
class ProviderConfig:
    name: str
    api_key: str
    base_url: str
    model: str
    site_url: str | None = None
    app_name: str | None = None
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0


class InferenceGateway:
    def __init__(
        self,
        primary: ProviderConfig,
        fallback: ProviderConfig | None = None,
        *,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.timeout_seconds = timeout_seconds
        self._clients: dict[str, httpx.AsyncClient] = {}

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.aclose()

    async def validate_models(self) -> None:
        await self._validate_provider_model(self.primary)
        if self.fallback:
            await self._validate_provider_model(self.fallback)

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1800,
    ) -> CompletionResult:
        errors: list[str] = []
        try:
            return await self._complete_with_retries(
                self.primary,
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except InferenceError as exc:
            errors.append(f"{self.primary.name}: {exc}")
        if self.fallback:
            try:
                return await self._complete_with_retries(
                    self.fallback,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except InferenceError as exc:
                errors.append(f"{self.fallback.name}: {exc}")
        raise InferenceError("; ".join(errors))

    async def _complete_with_retries(
        self,
        provider: ProviderConfig,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> CompletionResult:
        attempts = 2
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return await self._complete_once(
                    provider,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {429, 500, 502, 503, 504}:
                    raise InferenceError(f"{provider.name} returned {exc.response.status_code}") from exc
                last_error = exc
            if attempt < attempts - 1:
                await asyncio.sleep(2)
        raise InferenceError(f"{provider.name} request failed: {last_error}") from last_error

    async def _complete_once(
        self,
        provider: ProviderConfig,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> CompletionResult:
        client = self._client_for(provider)
        payload = {
            "model": provider.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if provider.name == "openrouter":
            payload["usage"] = {"include": True}
        response = await client.post("/chat/completions", json=payload)
        response.raise_for_status()
        body = response.json()
        if not body.get("choices"):
            raise InferenceError(f"{provider.name} returned no choices")
        message = body["choices"][0]["message"]
        content = self._flatten_content(message.get("content"))
        tool_calls = self._parse_tool_calls(message.get("tool_calls", []))
        usage = body.get("usage", {})
        cost_usd = self._extract_cost(provider, usage)
        return CompletionResult(
            provider=provider.name,
            model=body.get("model", provider.model),
            assistant_message=message,
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            cost_usd=cost_usd,
            response_id=body.get("id"),
        )

    async def _validate_provider_model(self, provider: ProviderConfig) -> None:
        client = self._client_for(provider)
        response = await client.get("/models")
        response.raise_for_status()
        data = response.json().get("data", [])
        for model in data:
            if model.get("id") == provider.model and supports_tool_calling(model):
                return
        raise ModelValidationError(f"{provider.name} model does not advertise tool calling: {provider.model}")

    def _client_for(self, provider: ProviderConfig) -> httpx.AsyncClient:
        if provider.name not in self._clients:
            headers = {
                "Authorization": f"Bearer {provider.api_key}",
                "Content-Type": "application/json",
            }
            if provider.site_url:
                headers["HTTP-Referer"] = provider.site_url
            if provider.app_name:
                headers["X-Title"] = provider.app_name
            self._clients[provider.name] = httpx.AsyncClient(
                base_url=provider.base_url.rstrip("/"),
                headers=headers,
                timeout=self.timeout_seconds,
            )
        return self._clients[provider.name]

    @staticmethod
    def _flatten_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            return "".join(parts)
        return ""

    @staticmethod
    def _parse_tool_calls(raw_tool_calls: list[dict[str, Any]]) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for call in raw_tool_calls:
            function = call.get("function", {})
            arguments = function.get("arguments", "{}")
            if isinstance(arguments, str):
                parsed = json.loads(arguments or "{}")
            else:
                parsed = arguments
            calls.append(
                ToolCall(
                    call_id=call.get("id", ""),
                    name=function.get("name", ""),
                    arguments=parsed,
                )
            )
        return calls

    @staticmethod
    def _extract_cost(provider: ProviderConfig, usage: dict[str, Any]) -> float:
        raw_cost = usage.get("cost")
        if raw_cost is not None:
            return float(raw_cost)
        prompt_tokens = float(usage.get("prompt_tokens", 0))
        completion_tokens = float(usage.get("completion_tokens", 0))
        estimated = (prompt_tokens / 1_000_000.0) * provider.input_cost_per_1m
        estimated += (completion_tokens / 1_000_000.0) * provider.output_cost_per_1m
        return estimated
