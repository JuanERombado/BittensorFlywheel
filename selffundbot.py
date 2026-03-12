from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import discord
from discord import app_commands
from dotenv import load_dotenv

from tools.coinglass import CoinglassClient, CoinglassError
from tools.hyperliquid import HyperliquidClient, HyperliquidError
from tools.openrouter import (
    CompletionResult,
    InferenceError,
    InferenceGateway,
    ModelValidationError,
    ProviderConfig,
    ToolCall,
)

LOGGER = logging.getLogger("selffundbot")
MAX_TOOL_ROUNDS = 6
MEMORY_MARKER = "MEMORY_UPDATE:"


def utc_now() -> datetime:
    return datetime.now(tz=UTC)


def utc_today() -> str:
    return utc_now().date().isoformat()


def parse_bool(value: str | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"missing required environment variable: {name}")
    return value


def parse_int_set(value: str) -> set[int]:
    parts = [item.strip() for item in value.split(",") if item.strip()]
    return {int(item) for item in parts}


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def format_money(value: float) -> str:
    return f"${value:,.2f}"


def validate_agent_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name):
        raise ValueError("agent name must match [A-Za-z0-9_-]{1,32}")
    return name


@dataclass(slots=True)
class Settings:
    root_dir: Path
    discord_bot_token: str
    discord_guild_id: int
    discord_operator_ids: set[int]
    discord_command_channel_id: int
    discord_trading_channel_id: int
    discord_alerts_channel_id: int
    discord_status_channel_id: int
    openrouter_api_key: str
    openrouter_base_url: str
    openrouter_site_url: str | None
    openrouter_app_name: str | None
    default_model: str
    chutes_api_key: str | None
    chutes_base_url: str
    fallback_model: str | None
    chutes_input_cost_per_1m: float
    chutes_output_cost_per_1m: float
    hyperliquid_account_address: str
    hyperliquid_private_key: str
    hyperliquid_testnet: bool
    coinglass_api_key: str
    coinglass_base_url: str
    max_position_size_pct: float
    max_daily_drawdown_pct: float
    max_concurrent_positions: int
    loss_streak_limit: int
    required_stop_loss_pct: float
    daily_fixed_overhead_usd: float
    status_interval_seconds: int
    memory_max_chars: int

    @classmethod
    def from_env(cls, root_dir: Path | None = None) -> Settings:
        root = root_dir or Path(__file__).resolve().parent
        fallback_model = os.getenv("FALLBACK_MODEL", "").strip() or None
        chutes_api_key = os.getenv("CHUTES_API_KEY", "").strip() or None
        settings = cls(
            root_dir=root,
            discord_bot_token=require_env("DISCORD_BOT_TOKEN"),
            discord_guild_id=int(require_env("DISCORD_GUILD_ID")),
            discord_operator_ids=parse_int_set(require_env("DISCORD_OPERATOR_IDS")),
            discord_command_channel_id=int(require_env("DISCORD_COMMAND_CHANNEL_ID")),
            discord_trading_channel_id=int(require_env("DISCORD_TRADING_CHANNEL_ID")),
            discord_alerts_channel_id=int(require_env("DISCORD_ALERTS_CHANNEL_ID")),
            discord_status_channel_id=int(require_env("DISCORD_STATUS_CHANNEL_ID")),
            openrouter_api_key=require_env("OPENROUTER_API_KEY"),
            openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip(),
            openrouter_site_url=os.getenv("OPENROUTER_SITE_URL", "").strip() or None,
            openrouter_app_name=os.getenv("OPENROUTER_APP_NAME", "SelfFundBot").strip() or None,
            default_model=require_env("DEFAULT_MODEL"),
            chutes_api_key=chutes_api_key,
            chutes_base_url=os.getenv("CHUTES_BASE_URL", "https://llm.chutes.ai/v1").strip(),
            fallback_model=fallback_model,
            chutes_input_cost_per_1m=safe_float(os.getenv("CHUTES_INPUT_COST_PER_1M", "0")),
            chutes_output_cost_per_1m=safe_float(os.getenv("CHUTES_OUTPUT_COST_PER_1M", "0")),
            hyperliquid_account_address=require_env("HYPERLIQUID_ACCOUNT_ADDRESS"),
            hyperliquid_private_key=require_env("HYPERLIQUID_PRIVATE_KEY"),
            hyperliquid_testnet=parse_bool(os.getenv("HYPERLIQUID_TESTNET"), default=True),
            coinglass_api_key=require_env("COINGLASS_API_KEY"),
            coinglass_base_url=os.getenv(
                "COINGLASS_BASE_URL",
                "https://open-api-v4.coinglass.com/api",
            ).strip(),
            max_position_size_pct=safe_float(os.getenv("MAX_POSITION_SIZE_PCT", "5")),
            max_daily_drawdown_pct=safe_float(os.getenv("MAX_DAILY_DRAWDOWN_PCT", "10")),
            max_concurrent_positions=safe_int(os.getenv("MAX_CONCURRENT_POSITIONS", "3")),
            loss_streak_limit=safe_int(os.getenv("LOSS_STREAK_LIMIT", "3")),
            required_stop_loss_pct=safe_float(os.getenv("REQUIRED_STOP_LOSS_PCT", "1.5")),
            daily_fixed_overhead_usd=safe_float(os.getenv("DAILY_FIXED_OVERHEAD_USD", "0")),
            status_interval_seconds=safe_int(os.getenv("STATUS_INTERVAL_SECONDS", "3600")),
            memory_max_chars=safe_int(os.getenv("MEMORY_MAX_CHARS", "8000")),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if not self.hyperliquid_testnet:
            raise ValueError("v1 is testnet-only; HYPERLIQUID_TESTNET must be true")
        if self.fallback_model and not self.chutes_api_key:
            raise ValueError("FALLBACK_MODEL requires CHUTES_API_KEY")
        if self.memory_max_chars < 500:
            raise ValueError("MEMORY_MAX_CHARS must be at least 500")
        if self.max_position_size_pct <= 0:
            raise ValueError("MAX_POSITION_SIZE_PCT must be positive")
        if self.max_daily_drawdown_pct <= 0:
            raise ValueError("MAX_DAILY_DRAWDOWN_PCT must be positive")
        if self.max_concurrent_positions <= 0:
            raise ValueError("MAX_CONCURRENT_POSITIONS must be positive")
        if self.loss_streak_limit <= 0:
            raise ValueError("LOSS_STREAK_LIMIT must be positive")


@dataclass(slots=True)
class LedgerRollups:
    realized_pnl_daily: float = 0.0
    realized_pnl_lifetime: float = 0.0
    inference_spend_daily: float = 0.0
    inference_spend_lifetime: float = 0.0
    fixed_overhead_daily: float = 0.0
    fixed_overhead_lifetime: float = 0.0
    net_daily: float = 0.0
    net_lifetime: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> LedgerRollups:
        payload = payload or {}
        return cls(
            realized_pnl_daily=safe_float(payload.get("realized_pnl_daily")),
            realized_pnl_lifetime=safe_float(payload.get("realized_pnl_lifetime")),
            inference_spend_daily=safe_float(payload.get("inference_spend_daily")),
            inference_spend_lifetime=safe_float(payload.get("inference_spend_lifetime")),
            fixed_overhead_daily=safe_float(payload.get("fixed_overhead_daily")),
            fixed_overhead_lifetime=safe_float(payload.get("fixed_overhead_lifetime")),
            net_daily=safe_float(payload.get("net_daily")),
            net_lifetime=safe_float(payload.get("net_lifetime")),
        )


@dataclass(slots=True)
class RuntimeState:
    paused: bool
    ctx_vars: dict[str, str]
    current_day: str
    status_interval_seconds: int
    daily_fixed_overhead_usd: float
    lifetime_fixed_overhead_usd: float
    last_status_posted_at: str | None = None
    ledger_rollups: LedgerRollups = field(default_factory=LedgerRollups)

    @classmethod
    def create_default(cls, settings: Settings) -> RuntimeState:
        return cls(
            paused=False,
            ctx_vars={},
            current_day=utc_today(),
            status_interval_seconds=settings.status_interval_seconds,
            daily_fixed_overhead_usd=settings.daily_fixed_overhead_usd,
            lifetime_fixed_overhead_usd=settings.daily_fixed_overhead_usd,
            ledger_rollups=LedgerRollups(
                fixed_overhead_daily=settings.daily_fixed_overhead_usd,
                fixed_overhead_lifetime=settings.daily_fixed_overhead_usd,
                net_daily=-settings.daily_fixed_overhead_usd,
                net_lifetime=-settings.daily_fixed_overhead_usd,
            ),
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any], settings: Settings) -> RuntimeState:
        return cls(
            paused=bool(payload.get("paused", False)),
            ctx_vars={str(key): str(value) for key, value in (payload.get("ctx_vars") or {}).items()},
            current_day=str(payload.get("current_day", utc_today())),
            status_interval_seconds=safe_int(
                payload.get("status_interval_seconds"),
                settings.status_interval_seconds,
            ),
            daily_fixed_overhead_usd=safe_float(
                payload.get("daily_fixed_overhead_usd"),
                settings.daily_fixed_overhead_usd,
            ),
            lifetime_fixed_overhead_usd=safe_float(
                payload.get("lifetime_fixed_overhead_usd"),
                settings.daily_fixed_overhead_usd,
            ),
            last_status_posted_at=payload.get("last_status_posted_at"),
            ledger_rollups=LedgerRollups.from_dict(payload.get("ledger_rollups")),
        )


@dataclass(slots=True)
class AgentState:
    name: str
    delay_seconds: int
    prompt_source: str
    enabled: bool
    model: str
    current_day: str
    last_iteration_started_at: str | None = None
    last_iteration_completed_at: str | None = None
    last_error: str | None = None
    open_position_snapshot: list[dict[str, Any]] = field(default_factory=list)
    realized_pnl_today: float = 0.0
    realized_pnl_lifetime: float = 0.0
    inference_spend_today: float = 0.0
    inference_spend_lifetime: float = 0.0
    consecutive_loss_count: int = 0
    day_start_equity: float | None = None
    last_account_value: float | None = None
    last_processed_fill_time: int = 0
    processed_fill_ids: list[str] = field(default_factory=list)

    @classmethod
    def create_new(
        cls,
        *,
        name: str,
        delay_seconds: int,
        prompt_source: str,
        model: str,
    ) -> AgentState:
        return cls(
            name=name,
            delay_seconds=delay_seconds,
            prompt_source=prompt_source,
            enabled=True,
            model=model,
            current_day=utc_today(),
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any], settings: Settings) -> AgentState:
        return cls(
            name=str(payload["name"]),
            delay_seconds=safe_int(payload.get("delay_seconds"), 60),
            prompt_source=str(payload.get("prompt_source", "")),
            enabled=bool(payload.get("enabled", False)),
            model=str(payload.get("model", settings.default_model)),
            current_day=str(payload.get("current_day", utc_today())),
            last_iteration_started_at=payload.get("last_iteration_started_at"),
            last_iteration_completed_at=payload.get("last_iteration_completed_at"),
            last_error=payload.get("last_error"),
            open_position_snapshot=list(payload.get("open_position_snapshot", [])),
            realized_pnl_today=safe_float(payload.get("realized_pnl_today")),
            realized_pnl_lifetime=safe_float(payload.get("realized_pnl_lifetime")),
            inference_spend_today=safe_float(payload.get("inference_spend_today")),
            inference_spend_lifetime=safe_float(payload.get("inference_spend_lifetime")),
            consecutive_loss_count=safe_int(payload.get("consecutive_loss_count")),
            day_start_equity=payload.get("day_start_equity"),
            last_account_value=payload.get("last_account_value"),
            last_processed_fill_time=safe_int(payload.get("last_processed_fill_time")),
            processed_fill_ids=list(payload.get("processed_fill_ids", [])),
        )


@dataclass(slots=True)
class StatusSnapshot:
    runtime: RuntimeState
    agents: list[AgentState]
    running_agents: list[str]


class Messenger(Protocol):
    async def send(self, channel_kind: str, content: str) -> None: ...


class NullMessenger:
    async def send(self, channel_kind: str, content: str) -> None:
        LOGGER.info("suppressed %s message: %s", channel_kind, content)


class RiskViolation(RuntimeError):
    """Raised when a trade fails a hard risk rule."""


class StateStore:
    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.state_dir = root_dir / "state"
        self.prompt_dir = root_dir / "prompts"
        self.runtime_path = self.state_dir / "runtime.json"
        self._runtime_lock = asyncio.Lock()
        self._agent_locks: dict[str, asyncio.Lock] = {}

    async def ensure_layout(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.prompt_dir.mkdir(parents=True, exist_ok=True)

    def agent_dir(self, agent_name: str) -> Path:
        return self.state_dir / agent_name

    def agent_path(self, agent_name: str, filename: str) -> Path:
        return self.agent_dir(agent_name) / filename

    def _agent_lock(self, agent_name: str) -> asyncio.Lock:
        if agent_name not in self._agent_locks:
            self._agent_locks[agent_name] = asyncio.Lock()
        return self._agent_locks[agent_name]

    async def load_runtime(self, settings: Settings) -> RuntimeState:
        async with self._runtime_lock:
            if not self.runtime_path.exists():
                runtime = RuntimeState.create_default(settings)
                self._write_json_atomic(self.runtime_path, self._runtime_payload(runtime))
                return runtime
            payload = json.loads(self.runtime_path.read_text(encoding="utf-8"))
            return RuntimeState.from_dict(payload, settings)

    async def save_runtime(self, runtime: RuntimeState) -> None:
        async with self._runtime_lock:
            self._write_json_atomic(self.runtime_path, self._runtime_payload(runtime))

    async def list_agents(self, settings: Settings) -> dict[str, AgentState]:
        result: dict[str, AgentState] = {}
        if not self.state_dir.exists():
            return result
        for child in self.state_dir.iterdir():
            if not child.is_dir():
                continue
            state_path = child / "state.json"
            if not state_path.exists():
                continue
            payload = json.loads(state_path.read_text(encoding="utf-8"))
            agent = AgentState.from_dict(payload, settings)
            result[agent.name] = agent
        return result

    async def load_agent(self, agent_name: str, settings: Settings) -> AgentState | None:
        state_path = self.agent_path(agent_name, "state.json")
        if not state_path.exists():
            return None
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        return AgentState.from_dict(payload, settings)

    async def save_agent(self, agent: AgentState) -> None:
        async with self._agent_lock(agent.name):
            agent_dir = self.agent_dir(agent.name)
            agent_dir.mkdir(parents=True, exist_ok=True)
            self._write_json_atomic(self.agent_path(agent.name, "state.json"), asdict(agent))
            memory_path = self.agent_path(agent.name, "memory.md")
            if not memory_path.exists():
                self._write_text_atomic(memory_path, "")
            inbox_path = self.agent_path(agent.name, "inbox.jsonl")
            if not inbox_path.exists():
                self._write_text_atomic(inbox_path, "")
            log_path = self.agent_path(agent.name, "log.jsonl")
            if not log_path.exists():
                self._write_text_atomic(log_path, "")

    async def load_memory(self, agent_name: str) -> str:
        path = self.agent_path(agent_name, "memory.md")
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    async def save_memory(self, agent_name: str, content: str) -> None:
        async with self._agent_lock(agent_name):
            self._write_text_atomic(self.agent_path(agent_name, "memory.md"), content)

    async def enqueue_message(self, agent_name: str, message: str, author_id: int | None = None) -> None:
        entry = {
            "ts": utc_now().isoformat(),
            "message_id": uuid.uuid4().hex,
            "author_id": author_id,
            "text": message,
        }
        async with self._agent_lock(agent_name):
            self._append_jsonl(self.agent_path(agent_name, "inbox.jsonl"), entry)

    async def consume_messages(self, agent_name: str) -> list[dict[str, Any]]:
        async with self._agent_lock(agent_name):
            path = self.agent_path(agent_name, "inbox.jsonl")
            if not path.exists():
                return []
            messages: list[dict[str, Any]] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                messages.append(json.loads(line))
            self._write_text_atomic(path, "")
            return messages

    async def append_log(
        self,
        agent_name: str,
        entry_type: str,
        data: dict[str, Any],
        *,
        iteration_id: str,
    ) -> None:
        entry = {
            "ts": utc_now().isoformat(),
            "agent": agent_name,
            "iteration_id": iteration_id,
            "type": entry_type,
            "data": data,
        }
        async with self._agent_lock(agent_name):
            self._append_jsonl(self.agent_path(agent_name, "log.jsonl"), entry)

    @staticmethod
    def _runtime_payload(runtime: RuntimeState) -> dict[str, Any]:
        payload = asdict(runtime)
        payload["ledger_rollups"] = asdict(runtime.ledger_rollups)
        return payload

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        text = json.dumps(payload, indent=2, sort_keys=True)
        StateStore._write_text_atomic(path, text)

    @staticmethod
    def _write_text_atomic(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temp_path.write_text(content, encoding="utf-8")
        temp_path.replace(path)

    @staticmethod
    def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def split_memory_update(content: str) -> tuple[str, str | None]:
    if MEMORY_MARKER not in content:
        return content.strip(), None
    summary, memory = content.split(MEMORY_MARKER, 1)
    return summary.strip(), memory.strip()


def access_error(
    settings: Settings,
    *,
    guild_id: int | None,
    channel_id: int | None,
    user_id: int | None,
) -> str | None:
    if guild_id != settings.discord_guild_id:
        return "command must be used in the configured guild"
    if channel_id != settings.discord_command_channel_id:
        return "command must be used in the configured command channel"
    if user_id not in settings.discord_operator_ids:
        return "user is not in the operator allowlist"
    return None


class SelfFundBotApp:
    def __init__(
        self,
        settings: Settings,
        store: StateStore,
        provider: InferenceGateway,
        coinglass: CoinglassClient,
        hyperliquid: HyperliquidClient,
        messenger: Messenger | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.provider = provider
        self.coinglass = coinglass
        self.hyperliquid = hyperliquid
        self.messenger: Messenger = messenger or NullMessenger()
        self.agent_tasks: dict[str, asyncio.Task[None]] = {}
        self.runtime: RuntimeState | None = None
        self._status_task: asyncio.Task[None] | None = None
        self._started = False

    def attach_messenger(self, messenger: Messenger) -> None:
        self.messenger = messenger

    async def start(self) -> None:
        if self._started:
            return
        await self.store.ensure_layout()
        self.runtime = await self.store.load_runtime(self.settings)
        await self._rollover_runtime_day()
        await self.provider.validate_models()
        await self._refresh_runtime_rollups()
        if self.runtime.status_interval_seconds > 0:
            self._status_task = asyncio.create_task(self._status_loop(), name="status-loop")
        if not self.runtime.paused:
            await self._restore_enabled_agents()
        self._started = True

    async def shutdown(self) -> None:
        tasks = list(self.agent_tasks.values())
        for task in tasks:
            task.cancel()
        if self._status_task:
            self._status_task.cancel()
            tasks.append(self._status_task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self.provider.aclose()
        await self.coinglass.aclose()
        await self.hyperliquid.aclose()

    async def _restore_enabled_agents(self) -> None:
        agents = await self.store.list_agents(self.settings)
        for agent in agents.values():
            if agent.enabled and agent.name not in self.agent_tasks:
                self._spawn_agent(agent)

    def _spawn_agent(self, agent: AgentState) -> None:
        task = asyncio.create_task(self._agent_loop(agent.name), name=f"agent:{agent.name}")
        self.agent_tasks[agent.name] = task
        task.add_done_callback(lambda _, name=agent.name: self.agent_tasks.pop(name, None))

    async def start_agent(self, name: str, delay_seconds: int, prompt_source: str) -> AgentState:
        name = validate_agent_name(name)
        if delay_seconds < 1:
            raise ValueError("delay must be at least one second")
        self._resolve_prompt(prompt_source)
        existing = await self.store.load_agent(name, self.settings)
        if existing and existing.enabled and name in self.agent_tasks:
            raise ValueError(f"agent already running: {name}")
        if existing:
            agent = existing
            agent.delay_seconds = delay_seconds
            agent.prompt_source = prompt_source
            agent.enabled = True
            agent.model = self.settings.default_model
        else:
            agent = AgentState.create_new(
                name=name,
                delay_seconds=delay_seconds,
                prompt_source=prompt_source,
                model=self.settings.default_model,
            )
            agent.last_processed_fill_time = int(utc_now().timestamp() * 1000)
        await self.store.save_agent(agent)
        if self.runtime and not self.runtime.paused and name not in self.agent_tasks:
            self._spawn_agent(agent)
        return agent

    async def stop_agent(self, name: str) -> None:
        agent = await self.store.load_agent(name, self.settings)
        if agent is None:
            raise ValueError(f"unknown agent: {name}")
        agent.enabled = False
        await self.store.save_agent(agent)
        task = self.agent_tasks.get(name)
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def pause(self) -> None:
        runtime = await self._require_runtime()
        runtime.paused = True
        await self.store.save_runtime(runtime)

    async def resume(self) -> None:
        runtime = await self._require_runtime()
        runtime.paused = False
        await self.store.save_runtime(runtime)
        await self._restore_enabled_agents()

    async def set_context_var(self, assignment: str) -> tuple[str, str]:
        if "=" not in assignment:
            raise ValueError("expected KEY=VALUE")
        key, value = assignment.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key.startswith("CTX_"):
            raise ValueError("/env only accepts CTX_ variables")
        runtime = await self._require_runtime()
        runtime.ctx_vars[key] = value
        await self.store.save_runtime(runtime)
        return key, value

    async def queue_message(self, agent_name: str, text: str, author_id: int | None = None) -> None:
        agent = await self.store.load_agent(agent_name, self.settings)
        if agent is None:
            raise ValueError(f"unknown agent: {agent_name}")
        await self.store.enqueue_message(agent_name, text, author_id=author_id)

    async def build_status_report(self) -> str:
        snapshot = await self._status_snapshot()
        rollups = snapshot.runtime.ledger_rollups
        lines = [
            f"paused: {'yes' if snapshot.runtime.paused else 'no'}",
            f"running agents: {', '.join(snapshot.running_agents) if snapshot.running_agents else 'none'}",
            f"daily revenue: {format_money(rollups.realized_pnl_daily)}",
            (
                "daily costs: "
                f"{format_money(rollups.inference_spend_daily)} inference + "
                f"{format_money(rollups.fixed_overhead_daily)} fixed"
            ),
            f"daily net: {format_money(rollups.net_daily)}",
            f"lifetime revenue: {format_money(rollups.realized_pnl_lifetime)}",
            (
                "lifetime costs: "
                f"{format_money(rollups.inference_spend_lifetime)} inference + "
                f"{format_money(rollups.fixed_overhead_lifetime)} fixed"
            ),
            f"lifetime net: {format_money(rollups.net_lifetime)}",
        ]
        for agent in snapshot.agents:
            positions = self._format_positions(agent.open_position_snapshot)
            lines.extend(
                [
                    "",
                    f"[{agent.name}] enabled={agent.enabled} running={agent.name in snapshot.running_agents}",
                    f"delay={agent.delay_seconds}s last_ok={agent.last_iteration_completed_at or 'never'}",
                    f"last_error={agent.last_error or 'none'}",
                    f"realized_today={format_money(agent.realized_pnl_today)} inference_today={format_money(agent.inference_spend_today)}",
                    f"loss_streak={agent.consecutive_loss_count}",
                    f"positions={positions}",
                ]
            )
        return "\n".join(lines)

    async def _status_snapshot(self) -> StatusSnapshot:
        runtime = await self._require_runtime()
        agents = list((await self.store.list_agents(self.settings)).values())
        return StatusSnapshot(
            runtime=runtime,
            agents=sorted(agents, key=lambda item: item.name),
            running_agents=sorted(name for name, task in self.agent_tasks.items() if not task.done()),
        )

    async def _status_loop(self) -> None:
        while True:
            runtime = await self._require_runtime()
            await asyncio.sleep(max(5, runtime.status_interval_seconds))
            runtime = await self._require_runtime()
            if runtime.status_interval_seconds <= 0:
                continue
            await self._refresh_runtime_rollups()
            report = await self.build_status_report()
            await self.messenger.send("status", report)
            runtime.last_status_posted_at = utc_now().isoformat()
            await self.store.save_runtime(runtime)

    async def _agent_loop(self, agent_name: str) -> None:
        while True:
            runtime = await self._require_runtime()
            agent = await self.store.load_agent(agent_name, self.settings)
            if agent is None or not agent.enabled:
                return
            if runtime.paused:
                await asyncio.sleep(1)
                continue
            try:
                await self._run_iteration(agent)
            except asyncio.CancelledError:
                raise
            except RiskViolation as exc:
                LOGGER.warning("risk violation for %s: %s", agent.name, exc)
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                LOGGER.exception("agent iteration failed for %s", agent.name)
                agent.last_error = str(exc)
                await self.store.save_agent(agent)
                await self.store.append_log(
                    agent.name,
                    "error",
                    {"message": str(exc)},
                    iteration_id=uuid.uuid4().hex,
                )
                await self.messenger.send("alerts", f"{agent.name}: iteration failed: {exc}")
            await asyncio.sleep(max(1, agent.delay_seconds))

    async def _run_iteration(self, agent: AgentState) -> None:
        iteration_id = uuid.uuid4().hex
        agent.last_iteration_started_at = utc_now().isoformat()
        agent.last_error = None
        await self.store.save_agent(agent)
        snapshot = await self.hyperliquid.get_account_snapshot()
        agent = self._rollover_agent_day(agent, snapshot["account_value"])
        await self._sync_new_fills(agent, iteration_id=iteration_id)
        await self._enforce_drawdown(agent, snapshot, iteration_id=iteration_id)
        inbound_messages = await self.store.consume_messages(agent.name)
        for message in inbound_messages:
            await self.store.append_log(
                agent.name,
                "message",
                {"text": message["text"], "author_id": message.get("author_id")},
                iteration_id=iteration_id,
            )
        memory = await self.store.load_memory(agent.name)
        prompt_text = self._resolve_prompt(agent.prompt_source)
        market_snapshot = await self._market_snapshot()
        conversation = self._build_conversation(
            agent=agent,
            prompt_text=prompt_text,
            memory=memory,
            inbound_messages=inbound_messages,
            market_snapshot=market_snapshot,
            account_snapshot=snapshot,
        )
        final_result = await self._complete_with_tools(agent, conversation, iteration_id=iteration_id)
        summary, memory_update = split_memory_update(final_result.content)
        if memory_update is None or len(memory_update) > self.settings.memory_max_chars:
            await self.store.append_log(
                agent.name,
                "error",
                {
                    "message": "missing or oversized MEMORY_UPDATE; previous memory retained",
                    "content_length": len(final_result.content),
                },
                iteration_id=iteration_id,
            )
        else:
            await self.store.save_memory(agent.name, memory_update)
        snapshot = await self.hyperliquid.get_account_snapshot()
        agent.open_position_snapshot = snapshot["positions"]
        agent.last_account_value = snapshot["account_value"]
        agent.last_iteration_completed_at = utc_now().isoformat()
        await self.store.save_agent(agent)
        await self._refresh_runtime_rollups()
        rendered = summary or final_result.content
        await self.messenger.send("trading", f"[{agent.name}]\n{rendered}")

    async def _complete_with_tools(
        self,
        agent: AgentState,
        conversation: list[dict[str, Any]],
        *,
        iteration_id: str,
    ) -> CompletionResult:
        for _ in range(MAX_TOOL_ROUNDS):
            result = await self.provider.complete(messages=conversation, tools=self._tool_definitions())
            agent.inference_spend_today += result.cost_usd
            agent.inference_spend_lifetime += result.cost_usd
            await self.store.append_log(
                agent.name,
                "cost",
                {
                    "provider": result.provider,
                    "model": result.model,
                    "cost_usd": result.cost_usd,
                    "usage": result.usage,
                },
                iteration_id=iteration_id,
            )
            await self.store.save_agent(agent)
            assistant_message = {
                "role": result.assistant_message.get("role", "assistant"),
                "content": result.assistant_message.get("content"),
            }
            if result.assistant_message.get("tool_calls"):
                assistant_message["tool_calls"] = result.assistant_message["tool_calls"]
            conversation.append(assistant_message)
            if not result.tool_calls:
                return result
            for call in result.tool_calls:
                tool_result = await self._dispatch_tool_call(agent, call, iteration_id=iteration_id)
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.call_id,
                        "name": call.name,
                        "content": json.dumps(tool_result, sort_keys=True),
                    }
                )
        raise InferenceError("tool round limit exceeded")

    async def _dispatch_tool_call(
        self,
        agent: AgentState,
        call: ToolCall,
        *,
        iteration_id: str,
    ) -> dict[str, Any]:
        name = call.name
        args = call.arguments
        LOGGER.info("%s tool %s %s", agent.name, name, args)
        try:
            if name == "get_funding_rates":
                result = await self.coinglass.get_funding_rates(**args)
            elif name == "get_open_interest":
                result = await self.coinglass.get_open_interest(**args)
            elif name == "get_liquidations":
                result = await self.coinglass.get_liquidations(**args)
            elif name == "get_long_short_ratio":
                result = await self.coinglass.get_long_short_ratio(**args)
            elif name == "get_account_state":
                result = await self.hyperliquid.get_account_state()
            elif name == "get_positions":
                result = await self.hyperliquid.get_positions()
            elif name == "get_orderbook":
                result = await self.hyperliquid.get_orderbook(**args)
            elif name == "get_candles":
                result = await self.hyperliquid.get_candles(**args)
            elif name == "place_order":
                result = await self._place_order_with_risk(agent, args, iteration_id=iteration_id)
            elif name == "cancel_order":
                await self._ensure_runtime_not_paused()
                result = await self.hyperliquid.cancel_order(args["symbol"], int(args["order_id"]))
            else:
                raise ValueError(f"unknown tool: {name}")
        except (CoinglassError, HyperliquidError, RiskViolation, ValueError) as exc:
            await self.store.append_log(
                agent.name,
                "error",
                {"tool": name, "message": str(exc)},
                iteration_id=iteration_id,
            )
            result = {"ok": False, "error": str(exc)}
        await self.store.append_log(
            agent.name,
            "tool",
            {"name": name, "arguments": args, "result": result},
            iteration_id=iteration_id,
        )
        return result

    async def _place_order_with_risk(
        self,
        agent: AgentState,
        arguments: dict[str, Any],
        *,
        iteration_id: str,
    ) -> dict[str, Any]:
        await self._ensure_runtime_not_paused()
        symbol = str(arguments["symbol"]).upper()
        side = str(arguments["side"]).lower()
        size = safe_float(arguments["size"])
        order_type = str(arguments.get("order_type", "market")).lower()
        price = arguments.get("price")
        stop_loss = arguments.get("stop_loss")
        reduce_only = bool(arguments.get("reduce_only", False))
        if size <= 0:
            raise RiskViolation("size must be positive")
        if side not in {"buy", "sell"}:
            raise RiskViolation("side must be buy or sell")
        snapshot = await self.hyperliquid.get_account_snapshot()
        agent = self._rollover_agent_day(agent, snapshot["account_value"])
        await self._enforce_drawdown(agent, snapshot, iteration_id=iteration_id)
        if not reduce_only:
            if stop_loss is None:
                raise RiskViolation("entry orders require stop_loss")
            open_positions = len(snapshot["positions"])
            if open_positions >= self.settings.max_concurrent_positions:
                raise RiskViolation("max concurrent positions reached")
            reference_price = safe_float(price)
            if reference_price <= 0:
                reference_price = await self.hyperliquid.estimate_mid_price(symbol)
            notional = abs(size * reference_price)
            max_notional = snapshot["account_value"] * (self.settings.max_position_size_pct / 100.0)
            if notional > max_notional:
                raise RiskViolation("position size exceeds MAX_POSITION_SIZE_PCT")
            stop_price = safe_float(stop_loss)
            max_distance = reference_price * (self.settings.required_stop_loss_pct / 100.0)
            if side == "buy":
                if stop_price >= reference_price:
                    raise RiskViolation("long stop_loss must be below entry price")
                if (reference_price - stop_price) > max_distance:
                    raise RiskViolation("long stop_loss exceeds REQUIRED_STOP_LOSS_PCT")
            else:
                if stop_price <= reference_price:
                    raise RiskViolation("short stop_loss must be above entry price")
                if (stop_price - reference_price) > max_distance:
                    raise RiskViolation("short stop_loss exceeds REQUIRED_STOP_LOSS_PCT")
        result = await self.hyperliquid.place_order(
            symbol=symbol,
            side=side,
            size=size,
            order_type=order_type,
            price=safe_float(price) if price is not None else None,
            reduce_only=reduce_only,
        )
        if not self.hyperliquid.order_succeeded(result):
            raise RiskViolation("primary order was not accepted")
        stop_result: Any = None
        if not reduce_only:
            stop_side = "sell" if side == "buy" else "buy"
            stop_price = safe_float(stop_loss)
            stop_result = await self.hyperliquid.place_stop_loss(
                symbol=symbol,
                side=stop_side,
                size=size,
                trigger_price=stop_price,
            )
            if not self.hyperliquid.order_succeeded(stop_result):
                await self.hyperliquid.flatten_all_positions()
                await self._disable_agent(agent, "stop-loss confirmation failed", iteration_id=iteration_id)
                raise RiskViolation("stop-loss confirmation failed; flattened and disabled agent")
        return {
            "ok": True,
            "order": result,
            "stop_order": stop_result,
        }

    async def _enforce_drawdown(
        self,
        agent: AgentState,
        snapshot: dict[str, Any],
        *,
        iteration_id: str,
    ) -> None:
        account_value = snapshot["account_value"]
        if agent.day_start_equity is None:
            agent.day_start_equity = account_value
        threshold = agent.day_start_equity * (1.0 - (self.settings.max_daily_drawdown_pct / 100.0))
        if account_value < threshold:
            await self.hyperliquid.flatten_all_positions()
            await self._disable_agent(agent, "max daily drawdown breached", iteration_id=iteration_id)
            raise RiskViolation("max daily drawdown breached")

    async def _disable_agent(self, agent: AgentState, reason: str, *, iteration_id: str) -> None:
        agent.enabled = False
        agent.last_error = reason
        await self.store.save_agent(agent)
        await self.store.append_log(
            agent.name,
            "risk",
            {"message": reason},
            iteration_id=iteration_id,
        )
        await self.messenger.send("alerts", f"{agent.name}: {reason}")

    async def _sync_new_fills(self, agent: AgentState, *, iteration_id: str) -> None:
        fills = await self.hyperliquid.get_recent_fills()
        fills.sort(key=lambda item: safe_int(item.get("time")))
        seen_ids = set(agent.processed_fill_ids)
        for fill in fills:
            fill_time = safe_int(fill.get("time"))
            fill_id = str(fill.get("hash") or f"{fill_time}:{fill.get('oid')}:{fill.get('coin')}")
            if fill_time < agent.last_processed_fill_time or fill_id in seen_ids:
                continue
            closed_pnl = safe_float(fill.get("closedPnl"))
            agent.realized_pnl_lifetime += closed_pnl
            if utc_today() == datetime.fromtimestamp(fill_time / 1000, tz=UTC).date().isoformat():
                agent.realized_pnl_today += closed_pnl
            if closed_pnl < 0:
                agent.consecutive_loss_count += 1
            elif closed_pnl > 0:
                agent.consecutive_loss_count = 0
            await self.store.append_log(
                agent.name,
                "trade",
                {"fill": fill, "closed_pnl": closed_pnl},
                iteration_id=iteration_id,
            )
            agent.last_processed_fill_time = max(agent.last_processed_fill_time, fill_time)
            agent.processed_fill_ids.append(fill_id)
            if len(agent.processed_fill_ids) > 100:
                agent.processed_fill_ids = agent.processed_fill_ids[-100:]
            if agent.consecutive_loss_count >= self.settings.loss_streak_limit:
                await self.hyperliquid.flatten_all_positions()
                await self._disable_agent(agent, "loss streak limit reached", iteration_id=iteration_id)
                raise RiskViolation("loss streak limit reached")
        await self.store.save_agent(agent)

    def _build_conversation(
        self,
        *,
        agent: AgentState,
        prompt_text: str,
        memory: str,
        inbound_messages: list[dict[str, Any]],
        market_snapshot: dict[str, Any],
        account_snapshot: dict[str, Any],
    ) -> list[dict[str, Any]]:
        runtime = self.runtime
        assert runtime is not None
        system_prompt = (
            f"{prompt_text}\n\n"
            "You may call only the supplied tools.\n"
            "Use markdown for operator-facing summaries.\n"
            f"Your final response must contain {MEMORY_MARKER} on its own line followed by <= {self.settings.memory_max_chars} characters.\n"
            "If you place a trade, explain the thesis, size, invalidation, and stop level first.\n"
        )
        user_payload = {
            "timestamp_utc": utc_now().isoformat(),
            "agent_name": agent.name,
            "delay_seconds": agent.delay_seconds,
            "operator_ctx": runtime.ctx_vars,
            "queued_messages": inbound_messages,
            "memory": memory,
            "market_snapshot": market_snapshot,
            "account_snapshot": {
                "account_value": account_snapshot["account_value"],
                "unrealized_pnl": account_snapshot["unrealized_pnl"],
                "positions": account_snapshot["positions"],
            },
        }
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    "Current loop context:\n"
                    f"```json\n{json.dumps(user_payload, indent=2, sort_keys=True)}\n```"
                ),
            },
        ]

    async def _market_snapshot(self) -> dict[str, Any]:
        mids = await self.hyperliquid.get_all_mids()
        return {
            "mids": mids,
            "coinglass_available": True,
            "hyperliquid_testnet": self.settings.hyperliquid_testnet,
        }

    def _resolve_prompt(self, prompt_source: str) -> str:
        if not prompt_source.startswith("@file:"):
            return prompt_source
        prompt_name = prompt_source[len("@file:") :].strip()
        candidate = (self.store.prompt_dir / prompt_name).resolve()
        prompt_root = self.store.prompt_dir.resolve()
        if prompt_root not in candidate.parents:
            raise ValueError("prompt file references must stay inside prompts/")
        if not candidate.exists() or not candidate.is_file():
            raise ValueError(f"prompt file not found: {prompt_name}")
        return candidate.read_text(encoding="utf-8")

    async def _require_runtime(self) -> RuntimeState:
        if self.runtime is None:
            self.runtime = await self.store.load_runtime(self.settings)
        return self.runtime

    async def _ensure_runtime_not_paused(self) -> None:
        runtime = await self._require_runtime()
        if runtime.paused:
            raise RiskViolation("system is paused")

    async def _rollover_runtime_day(self) -> None:
        runtime = await self._require_runtime()
        today = utc_today()
        if runtime.current_day == today and runtime.daily_fixed_overhead_usd == self.settings.daily_fixed_overhead_usd:
            return
        if runtime.current_day != today:
            runtime.current_day = today
            runtime.daily_fixed_overhead_usd = self.settings.daily_fixed_overhead_usd
            runtime.lifetime_fixed_overhead_usd += self.settings.daily_fixed_overhead_usd
        else:
            delta = self.settings.daily_fixed_overhead_usd - runtime.daily_fixed_overhead_usd
            runtime.daily_fixed_overhead_usd = self.settings.daily_fixed_overhead_usd
            runtime.lifetime_fixed_overhead_usd += delta
        runtime.status_interval_seconds = self.settings.status_interval_seconds
        await self.store.save_runtime(runtime)

    def _rollover_agent_day(self, agent: AgentState, account_value: float) -> AgentState:
        today = utc_today()
        if agent.current_day == today:
            if agent.day_start_equity is None:
                agent.day_start_equity = account_value
            return agent
        agent.current_day = today
        agent.realized_pnl_today = 0.0
        agent.inference_spend_today = 0.0
        agent.day_start_equity = account_value
        return agent

    async def _refresh_runtime_rollups(self) -> None:
        runtime = await self._require_runtime()
        await self._rollover_runtime_day()
        agents = list((await self.store.list_agents(self.settings)).values())
        realized_daily = sum(agent.realized_pnl_today for agent in agents)
        realized_lifetime = sum(agent.realized_pnl_lifetime for agent in agents)
        inference_daily = sum(agent.inference_spend_today for agent in agents)
        inference_lifetime = sum(agent.inference_spend_lifetime for agent in agents)
        runtime.ledger_rollups = LedgerRollups(
            realized_pnl_daily=realized_daily,
            realized_pnl_lifetime=realized_lifetime,
            inference_spend_daily=inference_daily,
            inference_spend_lifetime=inference_lifetime,
            fixed_overhead_daily=runtime.daily_fixed_overhead_usd,
            fixed_overhead_lifetime=runtime.lifetime_fixed_overhead_usd,
            net_daily=realized_daily - inference_daily - runtime.daily_fixed_overhead_usd,
            net_lifetime=realized_lifetime - inference_lifetime - runtime.lifetime_fixed_overhead_usd,
        )
        await self.store.save_runtime(runtime)

    @staticmethod
    def _format_positions(positions: list[dict[str, Any]]) -> str:
        if not positions:
            return "none"
        parts = []
        for position in positions:
            coin = position.get("coin", "?")
            size = position.get("szi", "0")
            unrealized = position.get("unrealizedPnl", "0")
            parts.append(f"{coin}:{size} (uPnL {unrealized})")
        return ", ".join(parts)

    def _tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_funding_rates",
                    "description": "Fetch historical funding-rate data from CoinGlass.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "interval": {"type": "string"},
                            "limit": {"type": "integer"},
                        },
                        "required": ["symbol"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_open_interest",
                    "description": "Fetch historical open interest from CoinGlass.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "interval": {"type": "string"},
                            "limit": {"type": "integer"},
                        },
                        "required": ["symbol"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_liquidations",
                    "description": "Fetch liquidation data from CoinGlass.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "interval": {"type": "string"},
                            "limit": {"type": "integer"},
                        },
                        "required": ["symbol"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_long_short_ratio",
                    "description": "Fetch long/short ratio data from CoinGlass.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "exchange": {"type": "string"},
                            "interval": {"type": "string"},
                            "limit": {"type": "integer"},
                        },
                        "required": ["symbol"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_account_state",
                    "description": "Fetch the current Hyperliquid account state.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_positions",
                    "description": "Fetch current open Hyperliquid positions.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_orderbook",
                    "description": "Fetch the current Hyperliquid level-2 order book.",
                    "parameters": {
                        "type": "object",
                        "properties": {"symbol": {"type": "string"}},
                        "required": ["symbol"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_candles",
                    "description": "Fetch recent Hyperliquid candles.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "interval": {"type": "string"},
                            "lookback_hours": {"type": "integer"},
                        },
                        "required": ["symbol"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "place_order",
                    "description": "Place a Hyperliquid order subject to hard risk checks.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "side": {"type": "string", "enum": ["buy", "sell"]},
                            "size": {"type": "number"},
                            "order_type": {"type": "string", "enum": ["market", "limit"]},
                            "price": {"type": "number"},
                            "stop_loss": {"type": "number"},
                            "reduce_only": {"type": "boolean"},
                        },
                        "required": ["symbol", "side", "size"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "cancel_order",
                    "description": "Cancel a Hyperliquid order by exchange order id.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "order_id": {"type": "integer"},
                        },
                        "required": ["symbol", "order_id"],
                    },
                },
            },
        ]


class DiscordMessenger:
    def __init__(self, client: discord.Client, settings: Settings) -> None:
        self.client = client
        self.channel_ids = {
            "trading": settings.discord_trading_channel_id,
            "alerts": settings.discord_alerts_channel_id,
            "status": settings.discord_status_channel_id,
        }

    async def send(self, channel_kind: str, content: str) -> None:
        channel_id = self.channel_ids[channel_kind]
        channel = self.client.get_channel(channel_id)
        if channel is None:
            channel = await self.client.fetch_channel(channel_id)
        for chunk in self._chunks(content):
            await channel.send(chunk)

    @staticmethod
    def _chunks(content: str, limit: int = 1900) -> list[str]:
        if len(content) <= limit:
            return [content]
        chunks: list[str] = []
        remaining = content
        while remaining:
            chunks.append(remaining[:limit])
            remaining = remaining[limit:]
        return chunks


class DiscordControlPlane(discord.Client):
    def __init__(self, app: SelfFundBotApp, settings: Settings) -> None:
        intents = discord.Intents.default()
        super().__init__(intents=intents)
        self.app = app
        self.settings = settings
        self.tree = app_commands.CommandTree(self)
        self.guild = discord.Object(id=settings.discord_guild_id)
        self._synced = False
        self._booted = False
        self.app.attach_messenger(DiscordMessenger(self, settings))
        self._register_commands()

    def _register_commands(self) -> None:
        @self.tree.command(name="status", description="Show runtime status", guild=self.guild)
        async def status(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            report = await self.app.build_status_report()
            await interaction.response.send_message(report, ephemeral=True)

        @self.tree.command(name="agent", description="Start or update an agent loop", guild=self.guild)
        async def agent(
            interaction: discord.Interaction,
            name: str,
            delay: int,
            prompt: str,
        ) -> None:
            if not await self._authorize(interaction):
                return
            state = await self.app.start_agent(name=name, delay_seconds=delay, prompt_source=prompt)
            await interaction.response.send_message(
                f"agent {state.name} enabled with {state.delay_seconds}s delay",
                ephemeral=True,
            )

        @self.tree.command(name="kill", description="Stop a running agent", guild=self.guild)
        async def kill(interaction: discord.Interaction, name: str) -> None:
            if not await self._authorize(interaction):
                return
            await self.app.stop_agent(name)
            await interaction.response.send_message(f"agent {name} stopped", ephemeral=True)

        @self.tree.command(name="pause", description="Pause all new loop iterations", guild=self.guild)
        async def pause(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            await self.app.pause()
            await interaction.response.send_message("system paused", ephemeral=True)

        @self.tree.command(name="resume", description="Resume loop scheduling", guild=self.guild)
        async def resume(interaction: discord.Interaction) -> None:
            if not await self._authorize(interaction):
                return
            await self.app.resume()
            await interaction.response.send_message("system resumed", ephemeral=True)

        @self.tree.command(name="env", description="Set a CTX_ variable", guild=self.guild)
        async def env(interaction: discord.Interaction, assignment: str) -> None:
            if not await self._authorize(interaction):
                return
            key, value = await self.app.set_context_var(assignment)
            await interaction.response.send_message(f"set {key}={value}", ephemeral=True)

        @self.tree.command(name="message", description="Queue a message for an agent", guild=self.guild)
        async def message(interaction: discord.Interaction, name: str, text: str) -> None:
            if not await self._authorize(interaction):
                return
            await self.app.queue_message(name, text, author_id=interaction.user.id)
            await interaction.response.send_message(f"queued message for {name}", ephemeral=True)

    async def _authorize(self, interaction: discord.Interaction) -> bool:
        error = access_error(
            self.settings,
            guild_id=interaction.guild_id,
            channel_id=interaction.channel_id,
            user_id=interaction.user.id if interaction.user else None,
        )
        if error:
            if interaction.response.is_done():
                await interaction.followup.send(error, ephemeral=True)
            else:
                await interaction.response.send_message(error, ephemeral=True)
            return False
        return True

    async def setup_hook(self) -> None:
        if not self._synced:
            await self.tree.sync(guild=self.guild)
            self._synced = True

    async def on_ready(self) -> None:
        LOGGER.info("discord bot connected as %s", self.user)
        if not self._booted:
            await self.app.start()
            self._booted = True

    async def close(self) -> None:
        await self.app.shutdown()
        await super().close()


def build_inference_gateway(settings: Settings) -> InferenceGateway:
    primary = ProviderConfig(
        name="openrouter",
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        model=settings.default_model,
        site_url=settings.openrouter_site_url,
        app_name=settings.openrouter_app_name,
    )
    fallback = None
    if settings.chutes_api_key and settings.fallback_model:
        fallback = ProviderConfig(
            name="chutes",
            api_key=settings.chutes_api_key,
            base_url=settings.chutes_base_url,
            model=settings.fallback_model,
            input_cost_per_1m=settings.chutes_input_cost_per_1m,
            output_cost_per_1m=settings.chutes_output_cost_per_1m,
        )
    return InferenceGateway(primary=primary, fallback=fallback)


def build_app(
    settings: Settings,
    *,
    messenger: Messenger | None = None,
    provider: InferenceGateway | None = None,
    coinglass: CoinglassClient | None = None,
    hyperliquid: HyperliquidClient | None = None,
) -> SelfFundBotApp:
    store = StateStore(settings.root_dir)
    return SelfFundBotApp(
        settings=settings,
        store=store,
        provider=provider or build_inference_gateway(settings),
        coinglass=coinglass or CoinglassClient(settings.coinglass_api_key, settings.coinglass_base_url),
        hyperliquid=hyperliquid
        or HyperliquidClient(
            account_address=settings.hyperliquid_account_address,
            private_key=settings.hyperliquid_private_key,
            testnet=settings.hyperliquid_testnet,
        ),
        messenger=messenger,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    load_dotenv()
    settings = Settings.from_env()
    app = build_app(settings)
    client = DiscordControlPlane(app, settings)
    try:
        client.run(settings.discord_bot_token)
    except ModelValidationError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
