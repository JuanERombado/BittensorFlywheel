# SelfFundBot

Single-process Discord-operated trading agent MVP inspired by Arbos. The runtime is one Python entrypoint plus thin tool wrappers and flat-file state.

## What it does

- Runs named async agent loops from Discord slash commands
- Uses OpenRouter for native tool-calling completions, with optional Chutes failover
- Calls Coinglass for market data and Hyperliquid testnet for trading/account tools
- Persists runtime state in `state/` without a database
- Tracks inference spend, realized trade PnL, fixed overhead, and net result
- Enforces hard risk checks in code before any order is sent

## Project layout

```text
selffundbot.py
tools/
  coinglass.py
  hyperliquid.py
  openrouter.py
prompts/
  trading_agent.md
state/
  .gitkeep
tests/
```

## Requirements

- Python 3.12+
- `uv` for environment management
- Discord bot token and guild
- OpenRouter API key
- Hyperliquid testnet account and private key
- Coinglass API key

## Setup

1. Install `uv`.

```powershell
python -m pip install uv
```

2. Create the project environment and install dependencies.

```powershell
python -m uv sync --dev
```

3. Copy `.env.example` to `.env` and fill in the required values.

4. Start the bot.

```powershell
python -m uv run python selffundbot.py
```

## Slash commands

- `/agent <name> <delay> <prompt>`
- `/kill <name>`
- `/status`
- `/env <KEY=VALUE>`
- `/message <name> <text>`
- `/pause`
- `/resume`

`/env` accepts only `CTX_`-prefixed keys. These are injected into agent context and never mutate system config or secrets.

The `prompt` argument can be inline text or `@file:<name>.md`, which resolves only inside `prompts/`.

## State model

- `state/runtime.json`: global pause flag, operator context vars, ledger rollups, summary cadence
- `state/<agent>/state.json`: agent config, rolling counters, equity/drawdown state, last error
- `state/<agent>/memory.md`: bounded memory summary, capped by `MEMORY_MAX_CHARS`
- `state/<agent>/inbox.jsonl`: pending operator messages
- `state/<agent>/log.jsonl`: append-only typed log entries

## Safety

- Hyperliquid testnet only
- Max position size by equity
- Max concurrent positions
- Max daily drawdown auto-flatten and pause
- Three-loss circuit breaker auto-pause
- Entry orders require a confirmed protective stop

## Tests

```powershell
python -m uv run pytest
```
