# Stock Technical Analysis — Telegram Bot

**Built by a Technical Product Manager** exploring AI-assisted market research
tooling — send a stock symbol to a Telegram bot, get back a chart and a
written technical read, computed from live market data rather than guessed by
a language model.

---

## 1. What this is

A Telegram bot that, for any NSE-listed stock or index (NIFTY, BANKNIFTY, or
any individual stock — not a fixed list), does the following on request:

1. Pulls live/historical OHLCV data via **AngelOne SmartAPI**
2. Computes trend structure, support/resistance zones, and momentum
   indicators (EMA, RSI, MACD, ATR, ADX) — deterministic Python, not an LLM
3. Detects textbook chart patterns (Double Top/Bottom, Head & Shoulders,
   Triangles, Channels) using rule-based geometry on swing points
4. Sends that **structured, already-computed data** to an LLM (Groq,
   free tier), which writes it up in two parts: an itemized factual
   breakdown, then a distinct synthesis section — reading the confluence and
   divergence across signals the way an experienced trader would reason
   out loud, rationally and conditionally, never inventing a number that
   isn't in the data
5. Replies with an annotated chart image and the written analysis

```
User: RELIANCE
Bot:  [chart image]
      RELIANCE — 1310.00 (Uptrend, ADX 19.9)

      PART 1 — Factual Breakdown
      1. Trend & Structure
      The current regime is an uptrend, with higher highs and higher lows...

      2. Key Support & Resistance
      Resistance at 1341, 1385... Support at 1301, 1290...
      ...

      ## AI Analyst's Read
      Given the uptrend and the confluence of [signal A] with [signal B],
      this suggests... though [signal C] introduces some caution. A close
      above 1385 would increase the probability of...
```

**This is not investment advice.** It describes chart structure — trend,
levels, pattern shapes — not a recommendation to buy or sell. Pattern
detection is rule-based geometry matching, not a validated predictor of how
often these patterns actually resolve the way textbooks describe.

---

## 2. Architecture

```mermaid
flowchart LR
    U["Telegram User"] -->|"sends a symbol, e.g. RELIANCE"| B["Bot process<br/>(python-telegram-bot,<br/>long-polling)"]
    B -->|"resolve token + fetch candles"| A["AngelOne SmartAPI"]
    A -->|"OHLCV data"| B
    B -->|"structured JSON summary<br/>(trend, levels, patterns)"| G["Groq LLM API"]
    G -->|"AI-written narrative"| B
    B -->|"chart image + text reply"| U
```

Inside the bot, one request runs this pipeline (no strategy logic lives in
the LLM step — it only narrates what's already computed):

```mermaid
flowchart TD
    F["Fetch OHLCV candles"] --> I["Compute indicators<br/>EMA / RSI / MACD / ATR / ADX"]
    I --> SW["Detect swing highs & lows"]
    SW --> R["Cluster into support /<br/>resistance zones"]
    SW --> T["Classify trend structure<br/>(higher-highs/higher-lows etc.)"]
    SW --> P["Detect chart patterns<br/>(Double Top/Bottom, H&S, Triangles)"]
    R --> J["Build structured JSON summary"]
    T --> J
    P --> J
    J --> LLM["Groq narrates ONLY this data<br/>— cannot invent levels"]
    J --> CH["Render annotated Plotly chart"]
    LLM --> OUT["Reply to user"]
    CH --> OUT
```

### Why these choices

| Decision | Why |
|---|---|
| **Telegram, not a web UI** | No public deployment surface for broker credentials to leak into. Users only ever talk to Telegram — the AngelOne session lives entirely server-side and no user needs, sees, or handles it. |
| **One shared AngelOne session, not per-user auth** | SmartAPI access is tied to one personal account. The simplest safe model is: the bot operator's account serves read-only market data to Telegram users, protected by a per-chat cooldown (25s) and a concurrency cap (2 simultaneous analyses) so a burst of requests can't get the operator's account rate-limited or flagged. |
| **Rule-based analysis, LLM only narrates/synthesizes** | Trend/levels/patterns are computed deterministically in Python. The LLM's system prompt requires every number in its output to come verbatim from that computed JSON — verified in practice by diffing the AI's response against the ground-truth summary field by field (support/resistance levels, RSI, ADX, MACD state, every pattern's key level) with zero mismatches in testing. The LLM adds a second, distinct "AI Analyst's Read" section — genuine synthesis (confluence/divergence across signals), not just a repeat of the list — but it's still constrained to the same given data, using hedged/conditional language rather than certainty, and it never gives a buy/sell instruction or unconditional price target. |
| **Groq for the LLM step** | OpenAI-compatible, fast (Llama models), and has a free tier — appropriate here since the model is constrained to reasoning over already-computed structured data rather than needing frontier-level capability. |
| **Plotly + kaleido for chart rendering** | Plotly gives a full-featured candlestick chart (EMAs, S/R lines, swing markers, pattern overlays) in a few lines; kaleido exports it to a static PNG since Telegram can't render interactive HTML. |
| **Long-polling, not a webhook** | No public HTTPS endpoint, no port to expose, no TLS cert to manage — the bot just makes outbound calls to Telegram's API. Trades a small amount of latency for zero networking setup. |

### Capabilities considered and deliberately left out (for now)

Two things came up as natural extensions — "have it read the chart image directly" and "pull recent news" — and both were tested empirically against this Groq account rather than assumed:

- **Vision (reading the chart image itself):** tested sending an image to three different models on this account. Every one either rejected image content outright (text-only) or returned "model not found" for the one vision-capable model ID that exists on Groq. **No working vision path on this account right now.** If added later, the chart image should be treated as a secondary, qualitative "gestalt" input at most — vision LLMs are known to misread exact numbers off charts, so the deterministic levels computed in Python should stay authoritative, never overridden by what a vision model thinks it sees.
- **Live news (last 7 days):** `groq/compound` advertises a built-in web-search tool. Tested it directly — a trivial reasoning query ("what is 2+2") succeeds, but any query that requires the search tool to actually fire returns a 413 error, consistently, across both `compound` and `compound-mini`. **Web search does not currently work on this account's tier.** More importantly: no LLM can know real news from the last 7 days from training data alone (that's always after any model's knowledge cutoff) — so this must never be added by just prompting harder, only by wiring in a real retrieval step (e.g. Google News RSS, or a dedicated news API). Prompting an LLM for "recent news" without real retrieval risks confidently fabricated headlines, which would be actively worse than no news feature at all in a trading context.

### If you want to move this to the cloud

Two real lessons from actually trying this on Oracle Cloud's free tier:

1. **The ARM "Always Free" shape (`VM.Standard.A1.Flex`) is popular enough
   that you'll likely hit "out of capacity" errors** repeatedly when trying to
   provision one. It's not a mistake on your end — retry across availability
   domains and times of day, or fall back to the AMD micro shape.
2. **The AMD Always Free shape (`VM.Standard.E2.1.Micro`, ~1GB RAM) is too
   tight for kaleido**, which bundles a headless Chromium to render charts —
   by far the heaviest thing in this stack. On a memory-constrained free-tier
   VM, the fix isn't a bigger VM; it's removing the Chromium dependency:
   **swap the chart-rendering step to `matplotlib`** (no browser engine
   needed, trivial memory footprint). This wasn't done in this repo yet —
   it's the single highest-leverage change if you're deploying to a small VM.

Other paths, roughly by effort:

- **A VM with real memory** (2GB+) — the current Plotly/kaleido code runs
  as-is. Any provider works; long-polling means no inbound ports needed.
- **Containerize it** — a `Dockerfile` (`FROM python:3.12-slim`, install
  requirements, `CMD ["python", "telegram_bot/bot.py"]`) makes this portable
  to Railway, Render, Fly.io, or any container host. Note kaleido's Chromium
  needs a few extra system libraries (`libnss3`, `libatk1.0-0`, etc.) inside
  a minimal container image — test this specifically before relying on it.
- **Scaling beyond one process** — the current rate-limiter is an in-memory
  dict + `asyncio.Semaphore`, which only works for a single process. Running
  multiple replicas would need that state moved to something shared (Redis),
  plus switching from long-polling to a webhook so Telegram can route to a
  load balancer instead of one process polling directly.
- **A phone, believe it or not** — Android's Termux (a real Linux userland
  app, install from F-Droid, not Play Store) can run Python/git/pip directly.
  Plenty of RAM on most phones, though kaleido's bundled Chromium binary may
  not be compatible with Termux's non-standard filesystem layout — matplotlib
  avoids that risk entirely there too. Android's battery optimization also
  needs to be disabled for the Termux app for anything long-running.

---

## 3. Output example

**Input:** `TCS`

**Chart reply:**

![Example technical analysis chart](docs/example_chart.png)

**Text reply (AI-written, grounded verbatim in the computed data — no invented numbers,
verified by diffing against the underlying JSON before shipping this prompt):**

> **PART 1 — Factual Breakdown**
>
> **1. Trend & Structure**: The current regime is an "Uptrend" with "mixed" EMA
> alignment, characterized by "higher highs & higher lows". The ADX is 19.9,
> indicating a "developing" trend strength.
>
> **2. Key Support & Resistance**: Resistance levels are at 3339.3, 2595.0, and
> 2383.2. Support levels are at 2300.1, 2231.0, and 1976.8. A hold above the
> support levels, particularly 2300.1, would suggest continued strength, while
> a break below could indicate weakness.
>
> **3. Momentum**: The RSI_14 is 52.8, which is neutral. The MACD state is
> "bearish" as it is below the signal line. Volume is 0.6x the 20-period
> average, indicating lower than average trading activity.
>
> **4. Chart Patterns**: A "Double Bottom" pattern is detected with a key
> level at 2614.0 — bullish but not confirmed until a close above 2614.0
> occurs. An "Ascending Channel" pattern is also present.
>
> **## AI Analyst's Read**
>
> Given the uptrend regime and the presence of higher highs and higher lows,
> the overall trend structure suggests a bullish bias. However, the mixed EMA
> alignment and developing trend strength, as indicated by the ADX of 19.9,
> introduce some uncertainty. The neutral RSI and bearish MACD state also
> suggest a need for caution. The lower-than-average volume could indicate a
> lack of conviction in the current trend.
>
> The detected Double Bottom (key level 2614.0) increases the likelihood of a
> bullish move if confirmed. The critical levels to watch are the support at
> 2300.1 and resistance at 2595.0 — a close above 2595.0, especially with a
> move above 2614.0, would increase the probability of further upside. A break
> below 2300.1 could signal a reversal, at least in the near term.
>
> Overall, while there are bullish signals, the setup is conditional and
> requires further confirmation — particularly volume and the MACD state
> turning bullish — to strengthen the case for a continued uptrend.

Note the second part is a genuine synthesis (weighing confluence and divergence
across signals), not a repeat of the itemized list — while still staying hedged
and conditional throughout, with no buy/sell instruction or price target.

---

## 4. Demo

*Video walkthrough — to be added.*

(No credentials, tokens, or `.env` contents are shown in this repo or in any
recording — see Setup below for what to fill in yourself.)

---

## 5. Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Fill in your own AngelOne credentials, Groq API key, and Telegram bot token
python telegram_bot/bot.py
```

- **AngelOne credentials:** SmartAPI app → API key; AngelOne app → Profile →
  Security → Enable TOTP → save the Base32 secret (not the QR code)
- **Groq API key (free tier):** console.groq.com
- **Telegram bot token:** see `telegram_bot/README.md` for the full
  @BotFather walkthrough

## Project structure

```
core/
  config.py               # env var loading
  auth.py                 # AngelOne login / TOTP session
  market_data.py           # OHLCV candles + live LTP
  instruments.py           # dynamic token resolution — any NSE stock, not a fixed list
  position_identifier.py   # EMA/RSI/MACD/ATR indicator calculations
  patterns.py               # swing points, support/resistance, trend structure, pattern detection
  nifty50.py                # NIFTY 50 constituent reference list
research/
  technical_analysis.py    # the analysis pipeline (fetch -> analyze -> chart -> AI narrative)
telegram_bot/
  bot.py                   # Telegram front-end
  README.md                 # @BotFather setup walkthrough
docs/
  example_chart.png         # sample output used above
```

## Limits worth knowing

1. **Single-user framework** — every request authenticates as the bot
   operator's AngelOne account. Keep `.env` private; it's gitignored on
   purpose and must never be committed.
2. SmartAPI's intraday history cap is 60 days per request (not relevant to
   this bot, which uses daily candles, but worth knowing if extending it).
3. Chart-pattern detection is heuristic shape-matching against textbook
   definitions — it has not been backtested for how reliably these patterns
   actually predict subsequent price action.
4. If serving this beyond personal/small-group use, check AngelOne SmartAPI's
   terms of service on redistributing data pulled via personal API access.
