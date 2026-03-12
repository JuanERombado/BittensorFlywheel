from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from selffundbot import (
    AgentState,
    RiskViolation,
    SelfFundBotApp,
    Settings,
    StateStore,
    access_error,
)
from tools.openrouter import CompletionResult


class FakeMessenger:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []

    async def send(self, channel_kind: str, content: str) -> None:
        self.messages.append((channel_kind, content))


class FakeProvider:
    def __init__(self, responses: list[CompletionResult]) -> None:
        self.responses = deque(responses)
        self.called = asyncio.Event()
        self.validated = False

    async def validate_models(self) -> None:
        self.validated = True

    async def complete(self, *, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> CompletionResult:
        self.called.set()
        if not self.responses:
            raise AssertionError("no fake inference responses left")
        return self.responses.popleft()

    async def aclose(self) -> None:
        return None


class FakeCoinglass:
    async def get_funding_rates(self, **_: Any) -> dict[str, Any]:
        return {"funding": "ok"}

    async def get_open_interest(self, **_: Any) -> dict[str, Any]:
        return {"open_interest": "ok"}

    async def get_liquidations(self, **_: Any) -> dict[str, Any]:
        return {"liquidations": "ok"}

    async def get_long_short_ratio(self, **_: Any) -> dict[str, Any]:
        return {"ratio": "ok"}

    async def aclose(self) -> None:
        return None


class FakeHyperliquid:
    def __init__(self) -> None:
        self.account_value = 1_000.0
        self.positions: list[dict[str, Any]] = []
        self.recent_fills: list[dict[str, Any]] = []
        self.mids = {"BTC": "100.0"}
        self.order_calls: list[dict[str, Any]] = []
        self.stop_calls: list[dict[str, Any]] = []
        self.flatten_calls = 0
        self.order_response = {"status": "ok", "response": {"data": {"statuses": ["resting"]}}}
        self.stop_response = {"status": "ok", "response": {"data": {"statuses": ["resting"]}}}

    async def get_account_state(self) -> dict[str, Any]:
        return {"marginSummary": {"accountValue": str(self.account_value)}}

    async def get_positions(self) -> list[dict[str, Any]]:
        return list(self.positions)

    async def get_account_snapshot(self) -> dict[str, Any]:
        unrealized = sum(float(position.get("unrealizedPnl", 0.0)) for position in self.positions)
        return {
            "account_value": self.account_value,
            "positions": list(self.positions),
            "unrealized_pnl": unrealized,
            "raw": await self.get_account_state(),
        }

    async def get_orderbook(self, symbol: str) -> dict[str, Any]:
        mid = float(self.mids[symbol.upper()])
        return {
            "levels": [
                [{"px": str(mid - 0.5)}],
                [{"px": str(mid + 0.5)}],
            ]
        }

    async def get_candles(self, **_: Any) -> list[dict[str, Any]]:
        return []

    async def get_all_mids(self) -> dict[str, str]:
        return dict(self.mids)

    async def get_recent_fills(self) -> list[dict[str, Any]]:
        return list(self.recent_fills)

    async def place_order(self, **kwargs: Any) -> dict[str, Any]:
        self.order_calls.append(kwargs)
        return self.order_response

    async def place_stop_loss(self, **kwargs: Any) -> dict[str, Any]:
        self.stop_calls.append(kwargs)
        return self.stop_response

    async def cancel_order(self, symbol: str, order_id: int) -> dict[str, Any]:
        return {"ok": True, "symbol": symbol, "order_id": order_id}

    async def flatten_all_positions(self) -> list[Any]:
        self.flatten_calls += 1
        return []

    async def estimate_mid_price(self, symbol: str) -> float:
        return float(self.mids[symbol.upper()])

    @staticmethod
    def order_succeeded(result: Any) -> bool:
        return result.get("status") == "ok"

    async def aclose(self) -> None:
        return None


def make_settings(root: Path, *, status_interval_seconds: int = 0) -> Settings:
    return Settings(
        root_dir=root,
        discord_bot_token="token",
        discord_guild_id=1,
        discord_operator_ids={11},
        discord_command_channel_id=2,
        discord_trading_channel_id=3,
        discord_alerts_channel_id=4,
        discord_status_channel_id=5,
        openrouter_api_key="or-key",
        openrouter_base_url="https://openrouter.ai/api/v1",
        openrouter_site_url=None,
        openrouter_app_name="SelfFundBot",
        default_model="anthropic/claude-sonnet-4",
        chutes_api_key=None,
        chutes_base_url="https://llm.chutes.ai/v1",
        fallback_model=None,
        chutes_input_cost_per_1m=0.0,
        chutes_output_cost_per_1m=0.0,
        hyperliquid_account_address="0xabc",
        hyperliquid_private_key="0x1234",
        hyperliquid_testnet=True,
        coinglass_api_key="cg-key",
        coinglass_base_url="https://open-api-v4.coinglass.com/api",
        max_position_size_pct=5.0,
        max_daily_drawdown_pct=10.0,
        max_concurrent_positions=3,
        loss_streak_limit=3,
        required_stop_loss_pct=1.5,
        daily_fixed_overhead_usd=2.0,
        status_interval_seconds=status_interval_seconds,
        memory_max_chars=8_000,
    )


def make_completion(content: str, *, cost: float = 0.25) -> CompletionResult:
    return CompletionResult(
        provider="openrouter",
        model="anthropic/claude-sonnet-4",
        assistant_message={"role": "assistant", "content": content},
        content=content,
        tool_calls=[],
        usage={"prompt_tokens": 10, "completion_tokens": 20, "cost": cost},
        cost_usd=cost,
        response_id="resp_1",
    )


async def wait_for(condition, timeout: float = 1.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition was not met in time")


@pytest.mark.asyncio
async def test_agent_loop_persists_memory_and_consumes_messages(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "test.md").write_text("You are a test agent.", encoding="utf-8")
    provider = FakeProvider([make_completion("hello operator\nMEMORY_UPDATE:\nremember this")])
    messenger = FakeMessenger()
    hyperliquid = FakeHyperliquid()
    app = SelfFundBotApp(
        make_settings(tmp_path),
        StateStore(tmp_path),
        provider,
        FakeCoinglass(),
        hyperliquid,
        messenger,
    )

    await app.start()
    await app.start_agent("test", 60, "@file:test.md")
    await app.queue_message("test", "operator ping", author_id=11)
    await provider.called.wait()
    await wait_for(lambda: any(kind == "trading" for kind, _ in messenger.messages))
    await app.stop_agent("test")
    await app.shutdown()

    memory = (tmp_path / "state" / "test" / "memory.md").read_text(encoding="utf-8")
    assert memory == "remember this"
    inbox = (tmp_path / "state" / "test" / "inbox.jsonl").read_text(encoding="utf-8")
    assert inbox == ""
    log_lines = (tmp_path / "state" / "test" / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert any('"type": "message"' in line for line in log_lines)
    assert any('"type": "cost"' in line for line in log_lines)
    status = await app.build_status_report()
    assert "daily costs" in status
    assert "$0.25" in status


@pytest.mark.asyncio
async def test_missing_memory_update_keeps_previous_memory(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "test.md").write_text("You are a test agent.", encoding="utf-8")
    provider = FakeProvider([make_completion("summary only without memory")])
    messenger = FakeMessenger()
    app = SelfFundBotApp(
        make_settings(tmp_path),
        StateStore(tmp_path),
        provider,
        FakeCoinglass(),
        FakeHyperliquid(),
        messenger,
    )

    await app.start()
    await app.pause()
    agent = await app.start_agent("test", 60, "@file:test.md")
    await app.store.save_memory(agent.name, "existing memory")
    await app.resume()
    await provider.called.wait()
    await wait_for(lambda: any(kind == "trading" for kind, _ in messenger.messages))
    await app.stop_agent("test")
    await app.shutdown()

    memory = (tmp_path / "state" / "test" / "memory.md").read_text(encoding="utf-8")
    assert memory == "existing memory"
    log_lines = (tmp_path / "state" / "test" / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert any("missing or oversized MEMORY_UPDATE" in line for line in log_lines)


@pytest.mark.asyncio
async def test_restart_recovers_enabled_agents(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "test.md").write_text("You are a test agent.", encoding="utf-8")
    settings = make_settings(tmp_path)
    store = StateStore(tmp_path)
    await store.ensure_layout()
    agent = AgentState.create_new(
        name="recovered",
        delay_seconds=60,
        prompt_source="@file:test.md",
        model=settings.default_model,
    )
    await store.save_agent(agent)
    provider = FakeProvider([make_completion("recovered\nMEMORY_UPDATE:\nstate restored")])
    app = SelfFundBotApp(settings, store, provider, FakeCoinglass(), FakeHyperliquid(), FakeMessenger())

    await app.start()
    await provider.called.wait()
    await wait_for(lambda: "recovered" in app.agent_tasks)
    await app.stop_agent("recovered")
    await app.shutdown()

    memory = (tmp_path / "state" / "recovered" / "memory.md").read_text(encoding="utf-8")
    assert memory == "state restored"


@pytest.mark.asyncio
async def test_position_size_risk_gate_rejects_oversized_trade(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "test.md").write_text("You are a test agent.", encoding="utf-8")
    settings = make_settings(tmp_path)
    hyperliquid = FakeHyperliquid()
    provider = FakeProvider([])
    app = SelfFundBotApp(settings, StateStore(tmp_path), provider, FakeCoinglass(), hyperliquid, FakeMessenger())
    await app.start()
    agent = AgentState.create_new(
        name="risk",
        delay_seconds=60,
        prompt_source="@file:test.md",
        model=settings.default_model,
    )
    await app.store.save_agent(agent)

    with pytest.raises(RiskViolation):
        await app._place_order_with_risk(
            agent,
            {
                "symbol": "BTC",
                "side": "buy",
                "size": 10.0,
                "price": 100.0,
                "stop_loss": 99.0,
            },
            iteration_id="iter-1",
        )

    await app.shutdown()


@pytest.mark.asyncio
async def test_drawdown_breach_flattens_and_disables_agent(tmp_path: Path) -> None:
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "test.md").write_text("You are a test agent.", encoding="utf-8")
    settings = make_settings(tmp_path)
    hyperliquid = FakeHyperliquid()
    app = SelfFundBotApp(
        settings,
        StateStore(tmp_path),
        FakeProvider([]),
        FakeCoinglass(),
        hyperliquid,
        FakeMessenger(),
    )
    await app.start()
    agent = AgentState.create_new(
        name="risk",
        delay_seconds=60,
        prompt_source="@file:test.md",
        model=settings.default_model,
    )
    await app.store.save_agent(agent)
    agent.day_start_equity = 1_000.0
    snapshot = {"account_value": 850.0, "positions": [], "unrealized_pnl": 0.0}

    with pytest.raises(RiskViolation):
        await app._enforce_drawdown(agent, snapshot, iteration_id="iter-2")

    saved_agent = await app.store.load_agent("risk", settings)
    assert saved_agent is not None
    assert saved_agent.enabled is False
    assert hyperliquid.flatten_calls == 1
    await app.shutdown()


def test_access_error_and_env_scope(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    assert access_error(settings, guild_id=1, channel_id=2, user_id=11) is None
    assert access_error(settings, guild_id=999, channel_id=2, user_id=11) == "command must be used in the configured guild"
    assert access_error(settings, guild_id=1, channel_id=999, user_id=11) == "command must be used in the configured command channel"
    assert access_error(settings, guild_id=1, channel_id=2, user_id=999) == "user is not in the operator allowlist"
