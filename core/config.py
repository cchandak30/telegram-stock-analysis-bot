"""
config.py — AngelOne SmartAPI credentials and constants
Put your actual values in a .env file at the project root.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Credentials (load from .env) ──────────────────────────────────────────────
API_KEY       = os.getenv("ANGEL_API_KEY", "YOUR_API_KEY")
CLIENT_ID     = os.getenv("ANGEL_CLIENT_ID", "YOUR_CLIENT_ID")
CLIENT_PIN    = os.getenv("ANGEL_CLIENT_PIN", "YOUR_MPIN")       # 4-digit MPIN
TOTP_SECRET   = os.getenv("ANGEL_TOTP_SECRET", "YOUR_TOTP_SECRET")

# ── Exchange constants ────────────────────────────────────────────────────────
EXCHANGE_NSE  = "NSE"
EXCHANGE_NFO  = "NFO"      # NSE Futures & Options
EXCHANGE_BSE  = "BSE"

# ── Instrument tokens (NSE) ───────────────────────────────────────────────────
NIFTY_TOKEN   = "99926000"   # NIFTY 50 Index
BANKNIFTY_TOKEN = "99926009"

# ── Timeframe intervals (SmartAPI format) ─────────────────────────────────────
INTERVAL_1MIN  = "ONE_MINUTE"
INTERVAL_3MIN  = "THREE_MINUTE"
INTERVAL_5MIN  = "FIVE_MINUTE"
INTERVAL_10MIN = "TEN_MINUTE"
INTERVAL_15MIN = "FIFTEEN_MINUTE"
INTERVAL_30MIN = "THIRTY_MINUTE"
INTERVAL_1HR   = "ONE_HOUR"
INTERVAL_1DAY  = "ONE_DAY"

# ── Default lookback for backtesting ─────────────────────────────────────────
DEFAULT_LOOKBACK_DAYS = 90

# ── Option chain defaults ─────────────────────────────────────────────────────
DEFAULT_STRIKES_AROUND_ATM = 10   # ±10 strikes fetched around ATM
