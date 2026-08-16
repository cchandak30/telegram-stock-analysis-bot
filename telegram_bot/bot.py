"""
telegram_bot/bot.py — Telegram bot front-end for the technical analysis tool.

Design principles:
  * ONE shared AngelOne session for the whole bot process, not one per user —
    every request authenticates as the bot operator's account, so protecting
    that account's rate limit and TOS standing matters more here than in any
    single-user script in this project.
  * Per-chat cooldown + a global concurrency cap, so a burst of requests (a
    busy group, or someone spamming) can't hammer SmartAPI or get the
    operator's account flagged/throttled.
  * The AI step only narrates numbers this process already computed (see
    research/technical_analysis.py's system prompt) — the bot doesn't add any
    additional trust in the model's output.
  * No user ever sees or needs AngelOne credentials; they only talk to Telegram.

Run:
    python telegram_bot/bot.py
Requires TELEGRAM_BOT_TOKEN in .env (see telegram_bot/README.md for how to get one).
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research"))

import time
import asyncio
import logging
import tempfile

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

from core.auth import get_session
from core.market_data import MarketData
from core.nifty50 import NIFTY50
from technical_analysis import analyze

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# httpx logs the full request URL at INFO level, and Telegram's Bot API puts the
# token directly in the URL path — left at INFO, every API call would write the
# bot token in plaintext to whatever log sink this process' stdout ends up in.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("ta_bot")

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

# ── Rate limiting: protects the ONE shared broker account behind this bot ────
PER_CHAT_COOLDOWN_SECONDS = 25
MAX_CONCURRENT_ANALYSES = 2
_last_request: dict[int, float] = {}
_semaphore = asyncio.Semaphore(MAX_CONCURRENT_ANALYSES)

_session_lock = asyncio.Lock()
_md: MarketData = None


async def get_market_data() -> MarketData:
    """Lazily create the one shared session; re-auth transparently if it expired."""
    global _md
    async with _session_lock:
        if _md is None:
            _md = MarketData(get_session())
        return _md


def _reset_session():
    global _md
    _md = None


WELCOME = (
    "📊 *Technical Analysis Bot*\n\n"
    "Send me a stock symbol (e.g. `RELIANCE`, `TCS`, `NIFTY`) or use "
    "/ta SYMBOL and I'll pull the chart, work out trend, support/resistance, "
    "and any textbook chart patterns, then write up a technical read.\n\n"
    "Works for any NSE-listed stock or NIFTY/BANKNIFTY — not a fixed list.\n\n"
    "⚠️ This describes chart structure. It is not investment advice or a "
    "recommendation to buy or sell."
)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(WELCOME, parse_mode="Markdown")


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Usage:\n"
        "  /ta RELIANCE — full technical analysis\n"
        "  /ta TCS 1d 400 — interval and days back (default 1d, 300)\n"
        "  or just send a symbol as plain text\n\n"
        "Example symbols: NIFTY, BANKNIFTY, RELIANCE, TCS, INFY, or any "
        "NSE-listed stock."
    )


def _chunk(text: str, limit: int = 4000) -> list:
    """Telegram caps a single message at 4096 chars; split on paragraph breaks."""
    if len(text) <= limit:
        return [text]
    parts, buf = [], ""
    for para in text.split("\n"):
        if len(buf) + len(para) + 1 > limit:
            parts.append(buf)
            buf = para
        else:
            buf = f"{buf}\n{para}" if buf else para
    if buf:
        parts.append(buf)
    return parts


async def handle_symbol(update: Update, context: ContextTypes.DEFAULT_TYPE, symbol: str,
                        interval: str = "1d", days: int = 300):
    chat_id = update.effective_chat.id
    now = time.time()

    last = _last_request.get(chat_id, 0)
    if now - last < PER_CHAT_COOLDOWN_SECONDS:
        wait = int(PER_CHAT_COOLDOWN_SECONDS - (now - last))
        await update.message.reply_text(f"Please wait {wait}s before your next request.")
        return
    _last_request[chat_id] = now

    if _semaphore.locked() and _semaphore._value == 0:
        await update.message.reply_text("Busy with other requests right now — try again shortly.")

    async with _semaphore:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        status = await update.message.reply_text(f"Analyzing {symbol}…")

        try:
            md = await get_market_data()
            result = await asyncio.to_thread(
                analyze, symbol, interval=interval, days=days, want_ai=True, md=md,
            )
        except Exception as e:
            msg = str(e)
            if "Invalid Token" in msg or "AB1010" in msg:
                _reset_session()
                try:
                    md = await get_market_data()
                    result = await asyncio.to_thread(
                        analyze, symbol, interval=interval, days=days, want_ai=True, md=md,
                    )
                except Exception as e2:
                    await status.edit_text(f"Couldn't analyze {symbol}: {e2}")
                    return
            elif "No equity token found" in msg or "No candle data" in msg:
                await status.edit_text(
                    f"Couldn't find '{symbol}' as an NSE stock or index. "
                    f"Check the symbol (e.g. RELIANCE, TCS, NIFTY)."
                )
                return
            else:
                logger.exception(f"analyze() failed for {symbol}")
                await status.edit_text(f"Something went wrong analyzing {symbol}. Try again shortly.")
                return

        summary = result["summary"]
        trend = result["trend"]
        caption = (
            f"{result['symbol']} — {summary['last_close']} "
            f"({trend['regime']}, ADX {trend['adx']})"
        )

        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "chart.png")
            result["fig"].write_image(img_path, width=1200, height=750, scale=2)
            with open(img_path, "rb") as f:
                await context.bot.send_photo(chat_id=chat_id, photo=f, caption=caption)

        await status.delete()
        report = result["ai_report"] or "(AI write-up unavailable — GROQ_API_KEY not configured.)"
        for chunk in _chunk(report):
            await update.message.reply_text(chunk)


async def ta_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /ta SYMBOL [interval] [days]  e.g. /ta RELIANCE")
        return
    symbol = context.args[0].upper()
    interval = context.args[1] if len(context.args) > 1 else "1d"
    days = int(context.args[2]) if len(context.args) > 2 else 300
    await handle_symbol(update, context, symbol, interval, days)


async def plain_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip().upper()
    if not text or len(text) > 20 or not text.replace("&", "").replace("-", "").isalnum():
        await update.message.reply_text(
            "Send a stock symbol (e.g. RELIANCE, TCS, NIFTY) or use /ta SYMBOL."
        )
        return
    await handle_symbol(update, context, text)


def main():
    if not TOKEN:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN is not set. See telegram_bot/README.md to create a bot "
            "via @BotFather and add the token to .env."
        )

    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("ta", ta_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, plain_text))

    logger.info("Bot starting (polling)…")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
