from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class CoinglassError(RuntimeError):
    """Raised when a CoinGlass request fails."""


@dataclass(slots=True)
class CoinglassClient:
    api_key: str
    base_url: str = "https://open-api-v4.coinglass.com/api"
    timeout_seconds: float = 20.0

    def __post_init__(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=self.base_url.rstrip("/"),
            timeout=self.timeout_seconds,
            headers={"CG-API-KEY": self.api_key},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def get_funding_rates(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 24,
    ) -> Any:
        return await self._get(
            "/futures/funding-rate/history",
            params={"symbol": symbol.upper(), "interval": interval, "limit": limit},
        )

    async def get_open_interest(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 24,
    ) -> Any:
        return await self._get(
            "/futures/open-interest/history",
            params={"symbol": symbol.upper(), "interval": interval, "limit": limit},
        )

    async def get_liquidations(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 24,
    ) -> Any:
        return await self._get(
            "/futures/liquidation/aggregated-history",
            params={"symbol": symbol.upper(), "interval": interval, "limit": limit},
        )

    async def get_long_short_ratio(
        self,
        symbol: str,
        exchange: str = "Hyperliquid",
        interval: str = "1h",
        limit: int = 24,
    ) -> Any:
        return await self._get(
            "/futures/global-long-short-account-ratio/history",
            params={
                "symbol": symbol.upper(),
                "exchange": exchange,
                "interval": interval,
                "limit": limit,
            },
        )

    async def _get(self, path: str, params: dict[str, Any]) -> Any:
        response = await self._client.get(path, params=params)
        response.raise_for_status()
        payload = response.json()
        code = str(payload.get("code", ""))
        if code not in {"0", "200", ""}:
            raise CoinglassError(payload.get("msg", "CoinGlass request failed"))
        return payload.get("data", payload)
