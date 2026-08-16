"""
market_data.py — Historical OHLCV + live quotes via AngelOne SmartAPI
"""

import time
import pandas as pd
import logging
from datetime import datetime, timedelta
from typing import Optional
from core.auth import AngelSession
from core.config import (
    EXCHANGE_NSE, EXCHANGE_NFO,
    INTERVAL_15MIN, INTERVAL_1DAY,
    DEFAULT_LOOKBACK_DAYS,
)

logger = logging.getLogger(__name__)


class MarketData:
    """
    Fetch historical candles and live LTP for NSE equities,
    Nifty index, and NFO derivatives.
    """

    def __init__(self, session: AngelSession):
        self.api = session.smart_api

    # ── Historical OHLCV ─────────────────────────────────────────────────────
    def get_candles(
        self,
        symbol_token: str,
        exchange: str = EXCHANGE_NSE,
        interval: str = INTERVAL_15MIN,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        days_back: int = DEFAULT_LOOKBACK_DAYS,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV candles and return a clean DataFrame.

        Args:
            symbol_token: SmartAPI instrument token (e.g. "3045" for SBIN)
            exchange:     "NSE" | "NFO" | "BSE"
            interval:     e.g. INTERVAL_15MIN, INTERVAL_1DAY
            from_date:    "YYYY-MM-DD HH:MM"  (optional, overrides days_back)
            to_date:      "YYYY-MM-DD HH:MM"  (optional)
            days_back:    how many calendar days to go back (default 90)

        Returns:
            DataFrame with columns: datetime, open, high, low, close, volume
        """
        if to_date is None:
            to_date = datetime.now().strftime("%Y-%m-%d %H:%M")
        if from_date is None:
            # Anchor to midnight so the current time-of-day never clips the
            # earliest day's candle (e.g. daily candles are stamped 00:00).
            from_dt = (datetime.now() - timedelta(days=days_back)).replace(hour=0, minute=0, second=0, microsecond=0)
            from_date = from_dt.strftime("%Y-%m-%d %H:%M")

        params = {
            "exchange":    exchange,
            "symboltoken": symbol_token,
            "interval":    interval,
            "fromdate":    from_date,
            "todate":      to_date,
        }

        # SmartAPI throttles historical requests hard and surfaces it as an
        # unparseable body ("Access denied because of exceeding access rate"),
        # so retry with backoff instead of failing the whole run.
        resp = None
        backoff = [3, 8, 15, 25]
        for attempt, wait in enumerate(backoff):
            try:
                resp = self.api.getCandleData(params)
                break
            except Exception as e:
                if attempt == len(backoff) - 1:
                    logger.error(f"getCandleData failed after retries: {e}")
                    raise
                logger.warning(f"rate limited, retrying in {wait}s…")
                time.sleep(wait)

        if not resp.get("status"):
            raise RuntimeError(f"API error: {resp.get('message')}")

        raw = resp["data"]
        if not raw:
            logger.warning("No candle data returned.")
            return pd.DataFrame()

        df = pd.DataFrame(raw, columns=["datetime", "open", "high", "low", "close", "volume"])
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("datetime").reset_index(drop=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col])

        logger.info(f"Fetched {len(df)} candles for token {symbol_token}")
        return df

    # ── Live LTP ──────────────────────────────────────────────────────────────
    def get_ltp(self, exchange: str, symbol: str, symbol_token: str) -> float:
        """
        Get the Last Traded Price for a single instrument.

        Args:
            exchange:     "NSE" | "NFO"
            symbol:       Trading symbol string e.g. "SBIN-EQ"
            symbol_token: Instrument token string

        Returns:
            float LTP
        """
        data = self.api.ltpData(exchange, symbol, symbol_token)
        if not data.get("status"):
            raise RuntimeError(f"LTP error: {data.get('message')}")
        return float(data["data"]["ltp"])

    # ── Instrument search ─────────────────────────────────────────────────────
    def search_symbol(self, query: str, exchange: str = EXCHANGE_NSE) -> pd.DataFrame:
        """
        Search for instruments by name/symbol fragment.
        Returns a DataFrame of matching instruments.
        """
        results = self.api.searchScrip(exchange, query)
        if not results.get("status"):
            return pd.DataFrame()
        return pd.DataFrame(results.get("data", []))

    # ── Portfolio positions ───────────────────────────────────────────────────
    def get_positions(self) -> pd.DataFrame:
        """Fetch open positions (intraday + carryforward)."""
        data = self.api.position()
        if not data.get("status"):
            return pd.DataFrame()
        return pd.DataFrame(data.get("data") or [])

    def get_holdings(self) -> pd.DataFrame:
        """Fetch DEMAT holdings."""
        data = self.api.holding()
        if not data.get("status"):
            return pd.DataFrame()
        return pd.DataFrame(data.get("data") or [])
