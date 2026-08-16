"""
instruments.py — Dynamic instrument resolution via AngelOne's full scrip master.

Downloads and caches the full OpenAPIScripMaster.json (all NSE/NFO instruments)
and resolves tokens for equities, index spot, futures, and options on demand —
always picking the *currently listed* contracts. Because the cache refreshes
automatically (default: every 12 hours), weekly option expiries and monthly
futures/option rollovers are picked up without any manual token updates.
"""

import os
import io
import time
import logging
import requests
import pandas as pd

logger = logging.getLogger(__name__)

MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "scrip_master.json")
CACHE_TTL_HOURS = 12

INDEX_TOKENS = {
    "NIFTY":     "99926000",
    "BANKNIFTY": "99926009",
}

_master_df = None
_master_loaded_at = 0.0


def _cache_is_fresh(path: str) -> bool:
    if not os.path.exists(path):
        return False
    age_hours = (time.time() - os.path.getmtime(path)) / 3600
    return age_hours < CACHE_TTL_HOURS


def load_master(force_refresh: bool = False) -> pd.DataFrame:
    """Load the full instrument master, using a time-based on-disk cache."""
    global _master_df, _master_loaded_at

    if not force_refresh and _master_df is not None and (time.time() - _master_loaded_at) < CACHE_TTL_HOURS * 3600:
        return _master_df

    if not force_refresh and _cache_is_fresh(CACHE_PATH):
        raw_text = open(CACHE_PATH, "r", encoding="utf-8").read()
    else:
        logger.info("Downloading fresh instrument master from AngelOne…")
        resp = requests.get(MASTER_URL, timeout=60)
        resp.raise_for_status()
        raw_text = resp.text
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            f.write(raw_text)

    df = pd.read_json(io.StringIO(raw_text))
    df["expiry"] = pd.to_datetime(df["expiry"], format="%d%b%Y", errors="coerce")
    if "strike" in df.columns:
        df["strike"] = pd.to_numeric(df["strike"], errors="coerce") / 100  # stored as paise

    _master_df = df
    _master_loaded_at = time.time()
    return df


def refresh_master() -> pd.DataFrame:
    """Force a fresh download, bypassing the cache (e.g. call from a scheduled job)."""
    return load_master(force_refresh=True)


# ── Equity (cash segment) ────────────────────────────────────────────────────
def get_equity_token(symbol: str, exchange: str = "NSE") -> str:
    """Resolve the NSE cash-segment token for any listed stock (not limited to Nifty 50)."""
    df = load_master()
    trading_symbol = f"{symbol.upper()}-EQ"
    hit = df[(df["exch_seg"] == exchange) & (df["symbol"].str.upper() == trading_symbol)]
    if hit.empty:
        raise ValueError(f"No equity token found for '{symbol}' on {exchange}")
    return str(hit.iloc[0]["token"])


def resolve_spot_token(symbol: str) -> tuple[str, str]:
    """Resolve (exchange, token) for an index or equity spot instrument."""
    upper = symbol.upper()
    if upper in INDEX_TOKENS:
        return "NSE", INDEX_TOKENS[upper]
    return "NSE", get_equity_token(symbol)


# ── Futures ───────────────────────────────────────────────────────────────────
def get_futures_instrument(underlying: str, month_offset: int = 0) -> dict:
    """
    Resolve the currently-listed futures contract for an index or stock.
    month_offset=0 -> nearest (current month) expiry, 1 -> next month, etc.
    Always reflects whatever AngelOne's master currently lists, so monthly
    rollovers require no code changes.
    """
    df = load_master()
    mask = (
        (df["exch_seg"] == "NFO")
        & (df["instrumenttype"].isin(["FUTIDX", "FUTSTK"]))
        & (df["name"].str.upper() == underlying.upper())
    )
    fut = df[mask].dropna(subset=["expiry"]).sort_values("expiry")
    fut = fut[fut["expiry"] >= pd.Timestamp.now().normalize()]

    if fut.empty:
        raise ValueError(f"No futures contract found for '{underlying}'")

    idx = min(month_offset, len(fut) - 1)
    row = fut.iloc[idx]
    return {
        "symbol":  row["symbol"],
        "token":   str(row["token"]),
        "expiry":  row["expiry"].strftime("%d-%b-%Y"),
        "lotsize": int(row.get("lotsize", 0) or 0),
    }


# ── Volatility index ──────────────────────────────────────────────────────────
def resolve_vix_token() -> tuple[str, str] | None:
    """
    Resolve (exchange, token) for India VIX by searching the master, rather than
    hardcoding a token that NSE could reassign. Returns None if not listed —
    callers must degrade gracefully (no VIX panel), not raise.
    """
    df = load_master()
    hit = df[(df["exch_seg"] == "NSE") & (df["name"].str.upper() == "INDIA VIX")]
    if hit.empty:
        return None
    return "NSE", str(hit.iloc[0]["token"])


# ── Lot sizes ─────────────────────────────────────────────────────────────────
def get_lot_size(underlying: str) -> int:
    """
    Resolve the current lot size for an index's F&O contracts from the master,
    instead of a hardcoded table — NSE revises lot sizes periodically (e.g.
    NIFTY moved 25 -> 65) and a stale constant silently mis-sizes every
    per-lot calculation (theta decay, backtested P&L, etc).
    """
    df = load_master()
    mask = (
        (df["exch_seg"] == "NFO")
        & (df["instrumenttype"].isin(["FUTIDX", "OPTIDX"]))
        & (df["name"].str.upper() == underlying.upper())
    )
    hit = df[mask].dropna(subset=["lotsize"])
    if hit.empty:
        raise ValueError(f"No lot size found for '{underlying}'")
    return int(hit.iloc[0]["lotsize"])


# ── Options ───────────────────────────────────────────────────────────────────
def get_option_expiries(underlying: str) -> list[str]:
    """List all currently-listed expiries for an underlying's option chain, nearest first."""
    df = load_master()
    mask = (
        (df["exch_seg"] == "NFO")
        & (df["instrumenttype"].isin(["OPTIDX", "OPTSTK"]))
        & (df["name"].str.upper() == underlying.upper())
    )
    expiries = df[mask].dropna(subset=["expiry"])["expiry"]
    expiries = expiries[expiries >= pd.Timestamp.now().normalize()]
    return [d.strftime("%d-%b-%Y") for d in sorted(expiries.unique())]
