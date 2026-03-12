from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from eth_account import Account
from hyperliquid.exchange import Exchange
from hyperliquid.info import Info
from hyperliquid.utils import constants


class HyperliquidError(RuntimeError):
    """Raised when the Hyperliquid adapter cannot satisfy a request."""


def _api_url(testnet: bool) -> str:
    return constants.TESTNET_API_URL if testnet else constants.MAINNET_API_URL


@dataclass(slots=True)
class HyperliquidClient:
    account_address: str
    private_key: str
    testnet: bool = True
    timeout_seconds: float = 20.0

    def __post_init__(self) -> None:
        wallet = Account.from_key(self.private_key)
        base_url = _api_url(self.testnet)
        self._info = Info(base_url=base_url, skip_ws=True, timeout=self.timeout_seconds)
        self._exchange = Exchange(
            wallet=wallet,
            base_url=base_url,
            account_address=self.account_address,
            timeout=self.timeout_seconds,
        )

    async def aclose(self) -> None:
        disconnect = getattr(self._info, "disconnect_websocket", None)
        if callable(disconnect):
            disconnect()

    async def get_account_state(self) -> Any:
        return self._info.user_state(self.account_address)

    async def get_positions(self) -> list[dict[str, Any]]:
        state = self._info.user_state(self.account_address)
        positions: list[dict[str, Any]] = []
        for wrapped in state.get("assetPositions", []):
            position = wrapped.get("position", {})
            size = float(position.get("szi", 0.0))
            if size == 0:
                continue
            positions.append(position)
        return positions

    async def get_account_snapshot(self) -> dict[str, Any]:
        state = await self.get_account_state()
        margin_summary = state.get("marginSummary", {})
        account_value = float(margin_summary.get("accountValue", 0.0))
        positions = await self.get_positions()
        unrealized = sum(float(item.get("unrealizedPnl", 0.0)) for item in positions)
        return {
            "account_value": account_value,
            "positions": positions,
            "unrealized_pnl": unrealized,
            "raw": state,
        }

    async def get_orderbook(self, symbol: str) -> Any:
        return self._info.l2_snapshot(symbol.upper())

    async def get_candles(
        self,
        symbol: str,
        interval: str = "1h",
        lookback_hours: int = 24,
    ) -> Any:
        end = datetime.now(tz=UTC)
        start = end - timedelta(hours=lookback_hours)
        return self._info.candles_snapshot(
            symbol.upper(),
            interval,
            int(start.timestamp() * 1000),
            int(end.timestamp() * 1000),
        )

    async def get_all_mids(self) -> Any:
        return self._info.all_mids()

    async def get_recent_fills(self) -> list[dict[str, Any]]:
        fills = self._info.user_fills(self.account_address)
        return list(fills or [])

    async def place_order(
        self,
        *,
        symbol: str,
        side: str,
        size: float,
        order_type: str = "market",
        price: float | None = None,
        reduce_only: bool = False,
    ) -> Any:
        symbol = symbol.upper()
        is_buy = side.lower() == "buy"
        if order_type == "market":
            if reduce_only:
                return self._exchange.market_close(symbol, sz=size, px=price)
            return self._exchange.market_open(symbol, is_buy=is_buy, sz=size, px=price)
        if price is None:
            raise HyperliquidError("limit orders require price")
        tif = {"limit": {"tif": "Gtc"}}
        return self._exchange.order(
            symbol,
            is_buy=is_buy,
            sz=size,
            limit_px=price,
            order_type=tif,
            reduce_only=reduce_only,
        )

    async def place_stop_loss(
        self,
        *,
        symbol: str,
        side: str,
        size: float,
        trigger_price: float,
    ) -> Any:
        symbol = symbol.upper()
        is_buy = side.lower() == "buy"
        order_type = {
            "trigger": {
                "isMarket": True,
                "triggerPx": trigger_price,
                "tpsl": "sl",
            }
        }
        return self._exchange.order(
            symbol,
            is_buy=is_buy,
            sz=size,
            limit_px=trigger_price,
            order_type=order_type,
            reduce_only=True,
        )

    async def cancel_order(self, symbol: str, order_id: int) -> Any:
        return self._exchange.cancel(symbol.upper(), order_id)

    async def flatten_all_positions(self) -> list[Any]:
        results: list[Any] = []
        for position in await self.get_positions():
            symbol = position["coin"]
            size = abs(float(position.get("szi", 0.0)))
            if size == 0:
                continue
            results.append(self._exchange.market_close(symbol, sz=size))
        return results

    async def estimate_mid_price(self, symbol: str) -> float:
        mids = await self.get_all_mids()
        if symbol.upper() in mids:
            return float(mids[symbol.upper()])
        book = await self.get_orderbook(symbol)
        levels = book.get("levels", [])
        if len(levels) < 2 or not levels[0] or not levels[1]:
            raise HyperliquidError(f"missing orderbook depth for {symbol}")
        best_bid = float(levels[0][0]["px"])
        best_ask = float(levels[1][0]["px"])
        return (best_bid + best_ask) / 2.0

    @staticmethod
    def order_succeeded(result: Any) -> bool:
        if isinstance(result, dict):
            if result.get("status") == "ok":
                return True
            response = result.get("response")
            if isinstance(response, dict):
                statuses = response.get("data", {}).get("statuses", [])
                if any(status == "resting" or status == "filled" or isinstance(status, dict) for status in statuses):
                    return True
        return False
