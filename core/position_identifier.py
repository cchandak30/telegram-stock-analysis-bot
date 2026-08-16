"""
position_identifier.py — Identify 15-min chart trading positions
Uses EMA, RSI, MACD, SuperTrend, ATR, Volume confirmation.
"""

import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


# ── Signal dataclass ──────────────────────────────────────────────────────────
@dataclass
class TradeSignal:
    symbol:     str
    direction:  str          # "BUY" | "SELL" | "NEUTRAL"
    signal:     str          # brief label e.g. "EMA Crossover + RSI Confirm"
    entry:      float
    stop_loss:  float
    target_1:   float
    target_2:   float
    strength:   int          # score 0-100
    details:    dict


# ── Technical indicators ──────────────────────────────────────────────────────
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add all technical indicators to the OHLCV DataFrame."""
    df = df.copy()
    c = df["close"]
    h = df["high"]
    l = df["low"]

    # ── EMA ───────────────────────────────────────────────────────────────────
    df["ema9"]  = c.ewm(span=9,  adjust=False).mean()
    df["ema21"] = c.ewm(span=21, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"]= c.ewm(span=200,adjust=False).mean()

    # ── RSI ───────────────────────────────────────────────────────────────────
    delta = c.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # ── MACD ──────────────────────────────────────────────────────────────────
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    sma20  = c.rolling(20).mean()
    std20  = c.rolling(20).std()
    df["bb_upper"] = sma20 + 2 * std20
    df["bb_lower"] = sma20 - 2 * std20
    df["bb_mid"]   = sma20

    # ── ATR ───────────────────────────────────────────────────────────────────
    tr = pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(span=14, adjust=False).mean()

    # ── SuperTrend ────────────────────────────────────────────────────────────
    df = _supertrend(df, period=10, multiplier=3.0)

    # ── Volume MA ─────────────────────────────────────────────────────────────
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma20"].replace(0, np.nan)

    # ── Stochastic ────────────────────────────────────────────────────────────
    low14  = l.rolling(14).min()
    high14 = h.rolling(14).max()
    df["stoch_k"] = 100 * (c - low14) / (high14 - low14).replace(0, np.nan)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    return df


def _supertrend(df: pd.DataFrame, period=10, multiplier=3.0) -> pd.DataFrame:
    atr     = df["atr"]
    hl2     = (df["high"] + df["low"]) / 2
    upper   = hl2 + multiplier * atr
    lower   = hl2 - multiplier * atr

    st = pd.Series(index=df.index, dtype=float)
    direction = pd.Series(index=df.index, dtype=int)

    for i in range(period, len(df)):
        c_prev = df["close"].iloc[i - 1]
        c_curr = df["close"].iloc[i]

        # Final upper/lower bands
        fu = upper.iloc[i] if (upper.iloc[i] < upper.iloc[i-1] or c_prev > upper.iloc[i-1]) else upper.iloc[i-1]
        fl = lower.iloc[i] if (lower.iloc[i] > lower.iloc[i-1] or c_prev < lower.iloc[i-1]) else lower.iloc[i-1]

        if len(st.dropna()) == 0:
            st.iloc[i] = fu
            direction.iloc[i] = -1
        else:
            prev_st  = st.iloc[i-1] if not pd.isna(st.iloc[i-1]) else fu
            prev_dir = direction.iloc[i-1] if not pd.isna(direction.iloc[i-1]) else -1

            if prev_dir == -1 and c_curr <= prev_st:
                st.iloc[i]        = fu
                direction.iloc[i] = -1
            elif prev_dir == -1 and c_curr > prev_st:
                st.iloc[i]        = fl
                direction.iloc[i] = 1
            elif prev_dir == 1 and c_curr >= prev_st:
                st.iloc[i]        = fl
                direction.iloc[i] = 1
            else:
                st.iloc[i]        = fu
                direction.iloc[i] = -1

    df["supertrend"]     = st
    df["supertrend_dir"] = direction   # 1 = bullish, -1 = bearish
    return df


# ── Signal engine ─────────────────────────────────────────────────────────────
class PositionIdentifier:
    """
    Identify high-probability 15-min entry setups with SL and targets.

    Scoring system (0–100):
        EMA alignment    +25
        SuperTrend       +20
        MACD crossover   +20
        RSI zone         +15
        Volume confirm   +10
        BB breakout       +10
    """

    def __init__(self, rr_ratio: float = 2.0):
        """
        rr_ratio: Risk-Reward ratio for target setting (default 2.0 = 1:2)
        """
        self.rr = rr_ratio

    def identify(self, symbol: str, df: pd.DataFrame) -> TradeSignal:
        """
        Run the full signal engine on enriched OHLCV data.

        Args:
            symbol: display name e.g. "NIFTY" or "SBIN"
            df:     DataFrame with add_indicators() already applied

        Returns:
            TradeSignal with direction, entry, SL, targets, and strength score
        """
        if len(df) < 50:
            return self._neutral(symbol, df)

        last  = df.iloc[-1]
        prev  = df.iloc[-2]
        score = 0
        details = {}

        # ── 1. EMA alignment (25 pts) ─────────────────────────────────────────
        bullish_ema = last["ema9"] > last["ema21"] > last["ema50"]
        bearish_ema = last["ema9"] < last["ema21"] < last["ema50"]
        ema_cross_up   = prev["ema9"] <= prev["ema21"] and last["ema9"] > last["ema21"]
        ema_cross_down = prev["ema9"] >= prev["ema21"] and last["ema9"] < last["ema21"]

        if bullish_ema:
            score += 25
            details["ema"] = "Bullish alignment (9>21>50)"
        elif bearish_ema:
            score -= 25
            details["ema"] = "Bearish alignment (9<21<50)"
        if ema_cross_up:
            score += 10
            details["ema_cross"] = "9 EMA just crossed above 21"
        elif ema_cross_down:
            score -= 10
            details["ema_cross"] = "9 EMA just crossed below 21"

        # ── 2. SuperTrend (20 pts) ────────────────────────────────────────────
        st_dir = last.get("supertrend_dir", 0)
        prev_st_dir = prev.get("supertrend_dir", 0)
        if st_dir == 1:
            score += 20
            details["supertrend"] = "Bullish (price above SuperTrend)"
        elif st_dir == -1:
            score -= 20
            details["supertrend"] = "Bearish (price below SuperTrend)"
        if st_dir == 1 and prev_st_dir == -1:
            details["supertrend"] += " ← FRESH BUY SIGNAL"
        elif st_dir == -1 and prev_st_dir == 1:
            details["supertrend"] += " ← FRESH SELL SIGNAL"

        # ── 3. MACD (20 pts) ──────────────────────────────────────────────────
        macd_cross_up   = prev["macd"] <= prev["macd_signal"] and last["macd"] > last["macd_signal"]
        macd_cross_down = prev["macd"] >= prev["macd_signal"] and last["macd"] < last["macd_signal"]
        macd_bull = last["macd"] > last["macd_signal"] and last["macd"] > 0
        macd_bear = last["macd"] < last["macd_signal"] and last["macd"] < 0

        if macd_cross_up:
            score += 20; details["macd"] = "MACD crossed above signal ↑"
        elif macd_cross_down:
            score -= 20; details["macd"] = "MACD crossed below signal ↓"
        elif macd_bull:
            score += 10; details["macd"] = "MACD bullish (above signal & zero)"
        elif macd_bear:
            score -= 10; details["macd"] = "MACD bearish (below signal & zero)"

        # ── 4. RSI (15 pts) ───────────────────────────────────────────────────
        rsi = last["rsi"]
        if 55 <= rsi <= 70:
            score += 15; details["rsi"] = f"RSI bullish zone ({rsi:.1f})"
        elif 30 <= rsi <= 45:
            score -= 15; details["rsi"] = f"RSI bearish zone ({rsi:.1f})"
        elif rsi < 30:
            score += 5;  details["rsi"] = f"RSI oversold ({rsi:.1f}) — potential bounce"
        elif rsi > 70:
            score -= 5;  details["rsi"] = f"RSI overbought ({rsi:.1f}) — potential reversal"
        else:
            details["rsi"] = f"RSI neutral ({rsi:.1f})"

        # ── 5. Volume confirmation (10 pts) ───────────────────────────────────
        vol_ratio = last.get("vol_ratio", 1.0)
        if vol_ratio >= 1.5:
            if score > 0:
                score += 10; details["volume"] = f"High volume bullish confirm ({vol_ratio:.1f}x avg)"
            else:
                score -= 10; details["volume"] = f"High volume bearish confirm ({vol_ratio:.1f}x avg)"
        else:
            details["volume"] = f"Normal volume ({vol_ratio:.1f}x avg)"

        # ── 6. BB breakout (10 pts) ───────────────────────────────────────────
        if last["close"] > last["bb_upper"]:
            score += 8; details["bb"] = "BB upper breakout (momentum)"
        elif last["close"] < last["bb_lower"]:
            score -= 8; details["bb"] = "BB lower breakdown"
        elif last["close"] > last["bb_mid"]:
            score += 3; details["bb"] = "Price above BB midline"
        else:
            details["bb"] = "Price below BB midline"

        # ── Direction & levels ────────────────────────────────────────────────
        entry  = last["close"]
        atr    = last["atr"]

        if score >= 30:
            direction = "BUY"
            sl        = round(entry - 1.5 * atr, 2)
            target_1  = round(entry + self.rr * 1.0 * atr, 2)
            target_2  = round(entry + self.rr * 1.5 * atr, 2)
            label     = self._label(details, "BUY")
        elif score <= -30:
            direction = "SELL"
            sl        = round(entry + 1.5 * atr, 2)
            target_1  = round(entry - self.rr * 1.0 * atr, 2)
            target_2  = round(entry - self.rr * 1.5 * atr, 2)
            label     = self._label(details, "SELL")
        else:
            return self._neutral(symbol, df)

        strength = min(abs(score), 100)

        return TradeSignal(
            symbol=symbol, direction=direction, signal=label,
            entry=entry, stop_loss=sl, target_1=target_1, target_2=target_2,
            strength=strength, details=details,
        )

    def _neutral(self, symbol, df) -> TradeSignal:
        last = df.iloc[-1] if len(df) else pd.Series({"close": 0, "atr": 0})
        return TradeSignal(
            symbol=symbol, direction="NEUTRAL", signal="No clear setup",
            entry=last["close"], stop_loss=0, target_1=0, target_2=0,
            strength=0, details={"note": "Score not strong enough for a trade"},
        )

    def _label(self, details: dict, direction: str) -> str:
        parts = []
        if "ema_cross" in details: parts.append("EMA Cross")
        elif "ema" in details:     parts.append("EMA Aligned")
        if "supertrend" in details and ("FRESH" in details["supertrend"]):
            parts.append("SuperTrend Flip")
        if "macd" in details and "crossed" in details["macd"]: parts.append("MACD Cross")
        if not parts: parts.append("Multi-indicator")
        return f"{direction}: " + " + ".join(parts)


# ── Pretty print ──────────────────────────────────────────────────────────────
def print_signal(sig: TradeSignal):
    arrow = "🟢" if sig.direction == "BUY" else ("🔴" if sig.direction == "SELL" else "⚪")
    print(f"\n{'='*55}")
    print(f"  {arrow} {sig.symbol}  |  {sig.direction}  |  Strength: {sig.strength}/100")
    print(f"  Signal : {sig.signal}")
    print(f"{'─'*55}")
    print(f"  Entry   : {sig.entry}")
    print(f"  Stop-Loss: {sig.stop_loss}")
    print(f"  Target 1: {sig.target_1}")
    print(f"  Target 2: {sig.target_2}")
    print(f"{'─'*55}")
    for k, v in sig.details.items():
        print(f"  {k:12s}: {v}")
    print(f"{'='*55}\n")
