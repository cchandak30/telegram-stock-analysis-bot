"""
technical_analysis.py — Research tool: pull any stock via AngelOne SmartAPI,
compute trend/support-resistance/chart patterns, and have an LLM write up the
technical read. Produces one self-contained HTML report (chart + narrative).

Usage:
    python research/technical_analysis.py RELIANCE
    python research/technical_analysis.py TCS --interval 1d --days 400
    python research/technical_analysis.py INFY --swing-order 6 --no-ai

Works for any NSE-listed stock or NIFTY/BANKNIFTY (token resolution is dynamic,
not limited to a fixed list) via core.instruments.resolve_spot_token.

The LLM step is a write-up of numbers already computed here, not a source of
new signal — every level and pattern in the narrative comes from the
deterministic analysis above it, so the model has nothing to invent.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import json
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dotenv import load_dotenv

from core.auth import get_session
from core.market_data import MarketData
from core.instruments import resolve_spot_token
from core.position_identifier import add_indicators
from core.patterns import add_adx, find_swings, cluster_levels, key_levels, classify_trend, detect_patterns
from core.config import (
    INTERVAL_1MIN, INTERVAL_3MIN, INTERVAL_5MIN, INTERVAL_10MIN,
    INTERVAL_15MIN, INTERVAL_30MIN, INTERVAL_1HR, INTERVAL_1DAY,
)

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

INTERVALS = {
    "1m": INTERVAL_1MIN, "3m": INTERVAL_3MIN, "5m": INTERVAL_5MIN,
    "10m": INTERVAL_10MIN, "15m": INTERVAL_15MIN, "30m": INTERVAL_30MIN,
    "1h": INTERVAL_1HR, "1d": INTERVAL_1DAY,
}

REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "ta_reports")

SYSTEM_PROMPT = """You are a seasoned technical analyst with 15+ years reading price \
action, indicators, and chart patterns across equities and indices. Your voice is \
rational, analytical, and unemotional — you weigh evidence, note what confirms or \
contradicts a view, and you are explicit about uncertainty. Not promotional, not \
sensational, never overconfident.

DATA DISCIPLINE — this is the most important rule:
- Every specific number, level, percentage, or indicator reading you state MUST come \
  verbatim from the JSON data given to you. Never invent, estimate, round differently, \
  or "fill in" a number that isn't present.
- If something relevant isn't in the data (e.g. a comparison to another stock, a \
  reason behind a move), say plainly that the data doesn't cover it — do not guess or \
  reach for outside knowledge to fill the gap.
- Never state a pattern as "confirmed" unless the data explicitly says its \
  confirmation level has already been crossed.
- Use hedged, conditional language throughout ("suggests", "is consistent with", \
  "would support", "increases the likelihood of") rather than certainty language \
  ("will", "is going to happen", "guaranteed"). An experienced trader reasons in \
  probabilities and conditions, not certainties.

Structure your response in two parts:

PART 1 — Factual breakdown (concise, itemized):
1. Trend & Structure — regime, EMA alignment, ADX/trend strength, swing structure
2. Key Support & Resistance — the levels given, what a hold or break of each would mean
3. Momentum — RSI, MACD, volume state, and what they imply together
4. Chart Patterns — any detected patterns, their status (forming vs confirmed), \
   and the specific level that would confirm or invalidate each

PART 2 — label this section exactly "## AI Analyst's Read":
Your own synthesized judgment, distinct from the itemized breakdown above. Weigh the \
signals together — where do they agree (confluence) and where do they conflict \
(divergence)? Given everything in the data, what is the more probable near-term path, \
and what specific level or condition would change that view? Write this the way an \
experienced trader actually thinks out loud: rational, evidence-weighted, explicit \
about what would prove the read wrong.

Do not give a buy/sell instruction or an unconditional price target — describe the \
conditional setup (what confirms it, what invalidates it) and let the reader decide \
what to do with that. Be precise, not verbose.
"""


def fetch(symbol: str, interval_key: str, days: int, md: MarketData = None) -> pd.DataFrame:
    """`md` lets a caller (e.g. a long-running bot) reuse one authenticated
    session across many requests instead of logging in per request."""
    md = md or MarketData(get_session())
    exch, token = resolve_spot_token(symbol)
    ivl = INTERVALS[interval_key]
    df = md.get_candles(symbol_token=token, exchange=exch, interval=ivl, days_back=days)
    if df.empty:
        raise ValueError(f"No candle data returned for {symbol}.")
    return df


def analyze(symbol: str, interval: str = "1d", days: int = 300, swing_order: int = 5,
           want_ai: bool = True, md: MarketData = None) -> dict:
    """
    Run the full pipeline and return everything a caller might need:
    df, swings, zones_top, trend, patterns, summary, ai_report, fig.
    Shared by the CLI (below) and the Telegram bot so the logic lives in one place.
    """
    symbol = symbol.upper()
    df = fetch(symbol, interval, days, md=md)

    df = add_indicators(df)
    df = add_adx(df)
    df = df.dropna(subset=["ema50", "atr"]).reset_index(drop=True)
    if len(df) < 30:
        raise ValueError(f"Only {len(df)} usable candles for {symbol} — too little history to analyze.")

    swings = find_swings(df, order=swing_order)
    zones = cluster_levels(swings, df["close"].iloc[-1], tolerance_pct=0.8, total_bars=len(df))
    zones_top = key_levels(zones, n_each=3)
    trend = classify_trend(df, swings)
    patterns = detect_patterns(df, swings)
    summary = build_summary(symbol, df, trend, zones_top, patterns, interval)
    ai_report = call_groq(summary) if want_ai else None
    fig = render_chart(symbol, df, swings, zones_top, patterns)

    return {
        "symbol": symbol, "df": df, "swings": swings, "zones_top": zones_top,
        "trend": trend, "patterns": patterns, "summary": summary,
        "ai_report": ai_report, "fig": fig,
    }


def build_summary(symbol: str, df: pd.DataFrame, trend: dict, zones_top: pd.DataFrame,
                  patterns: list, interval_key: str) -> dict:
    last = df.iloc[-1]
    vol_state = (
        f"{last['vol_ratio']:.1f}x the 20-period average"
        if pd.notna(last.get("vol_ratio")) else "unavailable"
    )
    macd_state = "bullish (MACD above signal)" if last["macd"] > last["macd_signal"] else "bearish (MACD below signal)"

    levels = []
    for _, r in zones_top.iterrows():
        levels.append({
            "level": round(float(r["level"]), 2),
            "kind": r["kind"],
            "touches": int(r["touches"]),
            "distance_pct": r["dist_pct"],
        })

    return {
        "symbol": symbol,
        "interval": interval_key,
        "as_of": str(last["datetime"]),
        "last_close": round(float(last["close"]), 2),
        "trend": trend,
        "momentum": {
            "rsi_14": round(float(last["rsi"]), 1) if pd.notna(last["rsi"]) else None,
            "macd_state": macd_state,
            "volume_vs_20avg": vol_state,
            "atr_pct_of_price": round(float(last["atr"]) / float(last["close"]) * 100, 2),
        },
        "support_resistance": levels,
        "patterns": [{k: v for k, v in p.items() if k != "points"} for p in patterns],
    }


def call_groq(summary: dict) -> str:
    if not GROQ_API_KEY:
        return "(No GROQ_API_KEY configured — skipping AI write-up. Structured data is below.)"
    resp = requests.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(summary, indent=2, default=str)},
            ],
            "temperature": 0.2,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def render_chart(symbol: str, df: pd.DataFrame, swings: pd.DataFrame, zones_top: pd.DataFrame,
                 patterns: list) -> go.Figure:
    # Kaleido's PNG export path serializes the figure with orjson, which rejects
    # pandas Timestamp objects outright (TypeError, not a warning) even though
    # the interactive-HTML path tolerates them fine. Use plain python datetimes
    # for every x-axis value so both export paths work.
    # `.dt.to_pydatetime()`'s return type (ndarray vs Series) varies by pandas
    # version; force a plain list so positional indexing (x[0], x[-1]) is safe.
    x = list(df["datetime"].dt.to_pydatetime())

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03,
        subplot_titles=(f"{symbol} — price, trend, support/resistance", "Volume"),
    )
    fig.add_trace(go.Candlestick(
        x=x, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name=symbol, increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), row=1, col=1)

    for span, color in [("ema20", "#f5a623"), ("ema50", "#4a90d9"), ("ema200", "#7b61ff")]:
        if span in df.columns and df[span].notna().any():
            fig.add_trace(go.Scatter(x=x, y=df[span], mode="lines",
                                     name=span.upper(), line=dict(width=1.3, color=color)),
                         row=1, col=1)

    x0, x1 = x[0], x[-1]
    for _, z in zones_top.iterrows():
        color = "#26a69a" if z["kind"] == "support" else "#ef5350"
        fig.add_shape(type="line", x0=x0, x1=x1, y0=z["level"], y1=z["level"],
                      line=dict(color=color, width=1, dash="dash"), row=1, col=1)
        fig.add_annotation(x=x1, y=z["level"], text=f"{z['level']:.0f}", showarrow=False,
                          xanchor="left", font=dict(size=10, color=color), row=1, col=1)

    swing_hi = swings[swings["kind"] == "high"]
    swing_lo = swings[swings["kind"] == "low"]
    fig.add_trace(go.Scatter(x=pd.to_datetime(swing_hi["date"]).dt.to_pydatetime(),
                             y=swing_hi["price"], mode="markers",
                             marker=dict(symbol="triangle-down", size=7, color="#ef5350"),
                             name="Swing high"), row=1, col=1)
    fig.add_trace(go.Scatter(x=pd.to_datetime(swing_lo["date"]).dt.to_pydatetime(),
                             y=swing_lo["price"], mode="markers",
                             marker=dict(symbol="triangle-up", size=7, color="#26a69a"),
                             name="Swing low"), row=1, col=1)

    for p in patterns:
        if p.get("points"):
            pts = p["points"]
            fig.add_trace(go.Scatter(
                x=[pd.Timestamp(pt["date"]).to_pydatetime() for pt in pts],
                y=[pt["price"] for pt in pts],
                mode="lines+markers", line=dict(width=2, color="#9c27b0", dash="dot"),
                marker=dict(size=8), name=p["type"], showlegend=True,
            ), row=1, col=1)

    if df["volume"].sum() > 0:
        fig.add_trace(go.Bar(x=x, y=df["volume"], name="Volume",
                             marker_color="#90a4ae"), row=2, col=1)

    fig.update_layout(height=760, xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.08))
    return fig


def build_html(symbol: str, fig: go.Figure, ai_report: str, summary: dict) -> str:
    # Embed the Plotly library inline rather than loading it from a CDN — many
    # preview/sandbox viewers block outbound requests to external hosts, which
    # silently leaves the chart blank even though the HTML is otherwise valid.
    chart_html = fig.to_html(full_html=False, include_plotlyjs=True)
    ai_html = ai_report.replace("\n", "<br>")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>{symbol} Technical Analysis</title>
<style>
body {{ font-family: Arial, sans-serif; max-width: 1100px; margin: 0 auto; padding: 24px;
       background:#0f1115; color:#e6e6e6; }}
h1 {{ font-size: 22px; }} h2 {{ font-size: 16px; color:#9c27b0; margin-top: 28px; }}
.report {{ background:#181b21; border-radius:8px; padding:20px 24px; margin-top:16px;
          line-height:1.55; font-size:14.5px; }}
.disclaimer {{ font-size:12px; color:#888; margin-top:24px; border-top:1px solid #333; padding-top:12px; }}
.meta {{ color:#999; font-size:13px; }}
</style></head><body>
<h1>{symbol} — Technical Analysis</h1>
<div class="meta">As of {summary['as_of']} &middot; {summary['interval']} candles &middot;
last close {summary['last_close']}</div>
{chart_html}
<div class="report">{ai_html}</div>
<div class="disclaimer">
Generated by a rule-based technical scan (swing points, support/resistance clustering,
trend/momentum indicators, heuristic pattern matching) with an AI-written narrative
strictly grounded in that data. This is a description of chart structure, not investment
advice or a recommendation to buy or sell.
</div>
</body></html>"""


def main():
    ap = argparse.ArgumentParser(description="AI-assisted technical analysis for any NSE stock/index.")
    ap.add_argument("symbol")
    ap.add_argument("--interval", default="1d", choices=list(INTERVALS))
    ap.add_argument("--days", type=int, default=300)
    ap.add_argument("--swing-order", type=int, default=5)
    ap.add_argument("--no-ai", action="store_true")
    args = ap.parse_args()

    symbol = args.symbol.upper()
    print(f"Fetching {symbol} {args.interval} candles ({args.days}d)…")
    result = analyze(symbol, interval=args.interval, days=args.days,
                     swing_order=args.swing_order, want_ai=not args.no_ai)
    df, swings, zones_top = result["df"], result["swings"], result["zones_top"]
    trend, patterns, summary = result["trend"], result["patterns"], result["summary"]
    ai_report = result["ai_report"] or "(AI write-up skipped: --no-ai)"
    fig = result["fig"]
    print(f"  {len(df)} candles: {df['datetime'].min()} -> {df['datetime'].max()}")

    print(f"\nTrend: {trend}")
    print(f"\nSupport/Resistance ({len(zones_top)} zones):")
    print(zones_top[["level", "kind", "touches", "dist_pct"]].to_string(index=False) if not zones_top.empty else "  none")
    print(f"\nPatterns detected: {len(patterns)}")
    for p in patterns:
        print(f"  - {p['type']} ({p['bias']}): {p['description']}")

    print("\n" + "=" * 78)
    print("AI TECHNICAL READ")
    print("=" * 78)
    print(ai_report)

    html = build_html(symbol, fig, ai_report, summary)

    os.makedirs(REPORT_DIR, exist_ok=True)
    date_tag = pd.Timestamp(df["datetime"].iloc[-1]).strftime("%Y%m%d")
    out_path = os.path.join(REPORT_DIR, f"{symbol}_{args.interval}_{date_tag}.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nReport saved -> {out_path}")
    return out_path


if __name__ == "__main__":
    main()
