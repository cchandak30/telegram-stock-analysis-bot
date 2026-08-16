"""
patterns.py — Swing points, support/resistance zones, trend structure, and
rule-based chart-pattern detection for daily/swing-timeframe technical analysis.

Everything here is deterministic and rule-based, not a trained classifier.
Pattern detection is heuristic pattern-MATCHING against textbook shapes
(double top/bottom, head & shoulders, triangles, channels) — it flags
candidates that fit the geometric definition, not a certainty that the
pattern will resolve as textbooks say it should. Treat detections as
"worth looking at", not predictions.
"""

import numpy as np
import pandas as pd


# ── ADX / directional index (not in core.position_identifier) ────────────────
def add_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    h, l, c = df["high"], df["low"], df["close"]
    up = h.diff()
    dn = -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr_w = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr_w
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr_w
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1 / period, adjust=False).mean()
    df["plus_di"], df["minus_di"] = plus_di, minus_di
    return df


# ── Swing points ──────────────────────────────────────────────────────────────
def find_swings(df: pd.DataFrame, order: int = 5) -> pd.DataFrame:
    """
    A bar is a swing high if its high is >= every high within `order` bars on
    both sides (swing low: mirror on lows). Returns one row per swing, with
    adjacent equal-height duplicates within the window collapsed to the first.
    """
    h, l = df["high"], df["low"]
    is_high = pd.Series(True, index=df.index)
    is_low = pd.Series(True, index=df.index)
    for shift in range(1, order + 1):
        is_high &= (h >= h.shift(shift).fillna(-np.inf)) & (h >= h.shift(-shift).fillna(-np.inf))
        is_low &= (l <= l.shift(shift).fillna(np.inf)) & (l <= l.shift(-shift).fillna(np.inf))

    rows = []
    for i in range(len(df)):
        if is_high.iloc[i]:
            rows.append({"pos": i, "date": df["datetime"].iloc[i], "price": h.iloc[i], "kind": "high"})
        if is_low.iloc[i]:
            rows.append({"pos": i, "date": df["datetime"].iloc[i], "price": l.iloc[i], "kind": "low"})

    swings = pd.DataFrame(rows)
    if swings.empty:
        return swings

    # Collapse runs of adjacent same-kind swings (flat tops/bottoms) to one point.
    swings = swings.sort_values(["kind", "pos"]).reset_index(drop=True)
    keep = []
    for kind, g in swings.groupby("kind"):
        g = g.sort_values("pos").reset_index(drop=True)
        cluster_start = 0
        for i in range(1, len(g) + 1):
            if i == len(g) or g["pos"].iloc[i] - g["pos"].iloc[i - 1] > order:
                block = g.iloc[cluster_start:i]
                best = block.loc[block["price"].idxmax()] if kind == "high" else block.loc[block["price"].idxmin()]
                keep.append(best)
                cluster_start = i
    out = pd.DataFrame(keep).sort_values("pos").reset_index(drop=True)
    return out


# ── Support / resistance zones ───────────────────────────────────────────────
def cluster_levels(swings: pd.DataFrame, current_price: float, tolerance_pct: float = 0.8,
                   total_bars: int = 1) -> pd.DataFrame:
    """
    Group swing prices within `tolerance_pct` of each other into zones.
    A zone is "support" if the current price sits mostly above it, "resistance"
    if mostly below, based on how many of its touches came from each side.
    Strength = touch count, weighted slightly toward more recent touches.
    """
    if swings.empty:
        return pd.DataFrame()

    pts = swings.sort_values("price").reset_index(drop=True)
    zones = []
    used = [False] * len(pts)
    for i in range(len(pts)):
        if used[i]:
            continue
        base = pts["price"].iloc[i]
        tol = base * tolerance_pct / 100
        members = []
        for j in range(len(pts)):
            if used[j]:
                continue
            if abs(pts["price"].iloc[j] - base) <= tol:
                used[j] = True
                members.append(pts.iloc[j])
        block = pd.DataFrame(members)
        level = block["price"].mean()
        recency = 1 + block["pos"].max() / max(total_bars, 1)   # 1..2, more recent -> higher
        zones.append({
            "level": level,
            "touches": len(block),
            "strength": round(len(block) * recency, 2),
            "first_pos": int(block["pos"].min()),
            "last_pos": int(block["pos"].max()),
            "kind": "support" if level < current_price else "resistance",
            "dist_pct": round((level - current_price) / current_price * 100, 2),
        })
    return pd.DataFrame(zones).sort_values("strength", ascending=False).reset_index(drop=True)


def key_levels(zones: pd.DataFrame, n_each: int = 3) -> pd.DataFrame:
    """Top N support and top N resistance zones by strength, nearest-first within each side."""
    if zones.empty:
        return zones
    sup = zones[zones["kind"] == "support"].nlargest(n_each, "strength").sort_values("dist_pct", ascending=False)
    res = zones[zones["kind"] == "resistance"].nlargest(n_each, "strength").sort_values("dist_pct")
    return pd.concat([res.iloc[::-1], sup]).reset_index(drop=True)


# ── Trendlines ────────────────────────────────────────────────────────────────
def fit_trendline(swings: pd.DataFrame, kind: str, n_points: int = 4):
    """Least-squares line through the last n_points swings of `kind`. Returns (slope, intercept) or None."""
    pts = swings[swings["kind"] == kind].tail(n_points)
    if len(pts) < 2:
        return None
    slope, intercept = np.polyfit(pts["pos"], pts["price"], 1)
    return float(slope), float(intercept)


# ── Trend structure ───────────────────────────────────────────────────────────
def classify_trend(df: pd.DataFrame, swings: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    ema_up = last["ema9"] > last["ema21"] > last["ema50"] > last.get("ema200", -np.inf)
    ema_down = last["ema9"] < last["ema21"] < last["ema50"] < last.get("ema200", np.inf)

    highs = swings[swings["kind"] == "high"].tail(3)["price"].tolist()
    lows = swings[swings["kind"] == "low"].tail(3)["price"].tolist()
    hh_hl = len(highs) >= 2 and len(lows) >= 2 and highs[-1] > highs[-2] and lows[-1] > lows[-2]
    lh_ll = len(highs) >= 2 and len(lows) >= 2 and highs[-1] < highs[-2] and lows[-1] < lows[-2]

    if ema_up or hh_hl:
        regime = "Uptrend"
    elif ema_down or lh_ll:
        regime = "Downtrend"
    else:
        regime = "Sideways / Range-bound"

    adx = last.get("adx", np.nan)
    strength = "strong" if adx >= 25 else ("developing" if adx >= 15 else "weak/no trend")

    return {
        "regime": regime,
        "ema_alignment": "bullish (9>21>50>200)" if ema_up else ("bearish (9<21<50<200)" if ema_down else "mixed"),
        "structure": "higher highs & higher lows" if hh_hl else ("lower highs & lower lows" if lh_ll else "no clear swing structure"),
        "adx": round(float(adx), 1) if pd.notna(adx) else None,
        "trend_strength": strength,
    }


# ── Pattern detection ─────────────────────────────────────────────────────────
def detect_patterns(df: pd.DataFrame, swings: pd.DataFrame, tolerance_pct: float = 2.0,
                    n_recent_swings: int = 12) -> list:
    """
    Heuristic detection of common textbook patterns from the most recent swings.
    Filtered by SWING COUNT rather than a raw bar-count window — patterns are
    defined by their sequence of turning points, which can span very different
    numbers of bars depending on how quickly the market moved.
    Each result is a dict: type, points (list of {date, price, kind}), description,
    key_level (the neckline/breakout level to watch), bias (bullish/bearish).
    """
    found = []
    if swings.empty:
        return found

    recent = swings.tail(n_recent_swings).reset_index(drop=True)
    highs = recent[recent["kind"] == "high"].reset_index(drop=True)
    lows = recent[recent["kind"] == "low"].reset_index(drop=True)

    def close_pct(a, b):
        return abs(a - b) / ((a + b) / 2) * 100

    # -- Double top: search every CONSECUTIVE pair of highs (not just the last
    #    two overall) — a later, unrelated smaller swing high can otherwise
    #    knock the real second peak out of the "last two" slot.
    best_dt, best_db, best_hs, best_ihs = None, None, None, None
    for i in range(len(highs) - 1):
        h1, h2 = highs.iloc[i], highs.iloc[i + 1]
        if close_pct(h1["price"], h2["price"]) <= tolerance_pct:
            between = lows[(lows["pos"] > h1["pos"]) & (lows["pos"] < h2["pos"])]
            if not between.empty:
                valley = between.loc[between["price"].idxmin()]
                if best_dt is None or h2["pos"] > best_dt[1]["pos"]:
                    best_dt = (h1, h2, valley)
    if best_dt:
        h1, h2, valley = best_dt
        found.append({
            "type": "Double Top", "bias": "bearish",
            "points": [_pt(h1), _pt(valley), _pt(h2)],
            "key_level": round(float(valley["price"]), 2),
            "description": (
                f"Two peaks near {h1['price']:.2f} and {h2['price']:.2f} "
                f"({close_pct(h1['price'], h2['price']):.1f}% apart) with a trough at "
                f"{valley['price']:.2f} between them. A close below {valley['price']:.2f} "
                f"would be the classic confirmation; until then this is a candidate, not a "
                f"confirmed pattern."
            ),
        })

    # -- Double bottom: mirror, over consecutive pairs of lows.
    for i in range(len(lows) - 1):
        l1, l2 = lows.iloc[i], lows.iloc[i + 1]
        if close_pct(l1["price"], l2["price"]) <= tolerance_pct:
            between = highs[(highs["pos"] > l1["pos"]) & (highs["pos"] < l2["pos"])]
            if not between.empty:
                peak = between.loc[between["price"].idxmax()]
                if best_db is None or l2["pos"] > best_db[1]["pos"]:
                    best_db = (l1, l2, peak)
    if best_db:
        l1, l2, peak = best_db
        found.append({
            "type": "Double Bottom", "bias": "bullish",
            "points": [_pt(l1), _pt(peak), _pt(l2)],
            "key_level": round(float(peak["price"]), 2),
            "description": (
                f"Two troughs near {l1['price']:.2f} and {l2['price']:.2f} "
                f"({close_pct(l1['price'], l2['price']):.1f}% apart) with a peak at "
                f"{peak['price']:.2f} between them. A close above {peak['price']:.2f} "
                f"would be the classic confirmation; until then this is a candidate, not a "
                f"confirmed pattern."
            ),
        })

    # -- Head & Shoulders / inverse: consecutive TRIPLETS, middle one most
    #    extreme, the two outer ones roughly level with each other.
    for i in range(len(highs) - 2):
        s1, head, s2 = highs.iloc[i], highs.iloc[i + 1], highs.iloc[i + 2]
        if (head["price"] > s1["price"] and head["price"] > s2["price"]
                and close_pct(s1["price"], s2["price"]) <= tolerance_pct * 1.5):
            necks = lows[(lows["pos"] > s1["pos"]) & (lows["pos"] < s2["pos"])]
            if len(necks) >= 2 and (best_hs is None or s2["pos"] > best_hs[2]["pos"]):
                best_hs = (s1, head, s2, necks["price"].mean())
    if best_hs:
        s1, head, s2, neckline = best_hs
        found.append({
            "type": "Head and Shoulders", "bias": "bearish",
            "points": [_pt(s1), _pt(head), _pt(s2)],
            "key_level": round(float(neckline), 2),
            "description": (
                f"Left shoulder {s1['price']:.2f}, head {head['price']:.2f}, "
                f"right shoulder {s2['price']:.2f} (shoulders {close_pct(s1['price'], s2['price']):.1f}% "
                f"apart). Neckline approx {neckline:.2f} — a close below it is the textbook "
                f"confirmation; this has not yet happened unless noted separately."
            ),
        })

    for i in range(len(lows) - 2):
        s1, head, s2 = lows.iloc[i], lows.iloc[i + 1], lows.iloc[i + 2]
        if (head["price"] < s1["price"] and head["price"] < s2["price"]
                and close_pct(s1["price"], s2["price"]) <= tolerance_pct * 1.5):
            necks = highs[(highs["pos"] > s1["pos"]) & (highs["pos"] < s2["pos"])]
            if len(necks) >= 2 and (best_ihs is None or s2["pos"] > best_ihs[2]["pos"]):
                best_ihs = (s1, head, s2, necks["price"].mean())
    if best_ihs:
        s1, head, s2, neckline = best_ihs
        found.append({
            "type": "Inverse Head and Shoulders", "bias": "bullish",
            "points": [_pt(s1), _pt(head), _pt(s2)],
            "key_level": round(float(neckline), 2),
            "description": (
                f"Left shoulder {s1['price']:.2f}, head {head['price']:.2f}, "
                f"right shoulder {s2['price']:.2f} (shoulders {close_pct(s1['price'], s2['price']):.1f}% "
                f"apart). Neckline approx {neckline:.2f} — a close above it is the textbook "
                f"confirmation; this has not yet happened unless noted separately."
            ),
        })

    # -- Triangles / channels from trendline slopes through the last swings.
    hi_line = fit_trendline(recent, "high", n_points=4)
    lo_line = fit_trendline(recent, "low", n_points=4)
    if hi_line and lo_line:
        hi_slope, lo_slope = hi_line[0], lo_line[0]
        flat = lambda s: abs(s) < 1e-6 or abs(s) * len(df) < df["close"].iloc[-1] * 0.003
        if flat(hi_slope) and lo_slope > 0:
            found.append({"type": "Ascending Triangle", "bias": "bullish (breakout above resistance favoured)",
                         "points": [], "key_level": None,
                         "description": "Resistance from recent swing highs is roughly flat while swing "
                                        "lows are rising — a contracting range that classically resolves "
                                        "upward on a breakout, though either direction is possible."})
        elif flat(lo_slope) and hi_slope < 0:
            found.append({"type": "Descending Triangle", "bias": "bearish (breakdown below support favoured)",
                         "points": [], "key_level": None,
                         "description": "Support from recent swing lows is roughly flat while swing "
                                        "highs are falling — a contracting range that classically resolves "
                                        "downward on a breakdown, though either direction is possible."})
        elif hi_slope < 0 and lo_slope > 0:
            found.append({"type": "Symmetric Triangle", "bias": "neutral (breakout direction undetermined)",
                         "points": [], "key_level": None,
                         "description": "Swing highs falling and swing lows rising — a converging range. "
                                        "Direction of eventual breakout is not implied by the pattern itself."})
        elif abs(hi_slope - lo_slope) / (abs(hi_slope) + abs(lo_slope) + 1e-9) < 0.25 and abs(hi_slope) > 1e-6:
            direction = "ascending" if hi_slope > 0 else "descending"
            found.append({"type": f"{direction.title()} Channel", "bias": "bullish" if hi_slope > 0 else "bearish",
                         "points": [], "key_level": None,
                         "description": f"Swing highs and swing lows are both trending {direction} at a "
                                        f"similar slope — price has been respecting a parallel channel."})

    return found


def _pt(row):
    return {"date": str(row["date"]), "price": round(float(row["price"]), 2), "kind": row["kind"]}
