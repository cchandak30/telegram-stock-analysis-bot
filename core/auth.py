"""
auth.py — AngelOne SmartAPI session management
Handles login, TOTP generation, token refresh.
"""

import pyotp
import logging
from SmartApi import SmartConnect
from core.config import API_KEY, CLIENT_ID, CLIENT_PIN, TOTP_SECRET

logger = logging.getLogger(__name__)


class AngelSession:
    """
    Manages a logged-in SmartAPI session.

    Usage:
        session = AngelSession()
        session.login()
        obj = session.smart_api   # the SmartConnect object
    """

    def __init__(self):
        self.smart_api: SmartConnect | None = None
        self.auth_token: str | None = None
        self.refresh_token: str | None = None
        self.feed_token: str | None = None
        self._profile: dict = {}

    # ── Login ─────────────────────────────────────────────────────────────────
    def login(self) -> "AngelSession":
        """Generate TOTP and log in. Returns self for chaining."""
        totp = pyotp.TOTP(TOTP_SECRET).now()
        self.smart_api = SmartConnect(api_key=API_KEY)

        try:
            data = self.smart_api.generateSession(CLIENT_ID, CLIENT_PIN, totp)
        except Exception as e:
            logger.error(f"Login failed: {e}")
            raise

        if not data.get("status"):
            raise RuntimeError(f"Login error: {data.get('message', 'Unknown error')}")

        self.auth_token   = data["data"]["jwtToken"]
        self.refresh_token = data["data"]["refreshToken"]
        self.feed_token   = self.smart_api.getfeedToken()
        self._profile     = data["data"]

        logger.info(f"✅ Logged in as {CLIENT_ID}")
        return self

    # ── Token refresh ─────────────────────────────────────────────────────────
    def refresh(self):
        """Refresh JWT token using refresh token."""
        if not self.refresh_token:
            raise RuntimeError("No refresh token — call login() first.")
        data = self.smart_api.generateToken(self.refresh_token)
        self.auth_token  = data["data"]["jwtToken"]
        self.feed_token  = data["data"]["feedToken"]
        logger.info("🔄 Token refreshed")

    # ── Logout ────────────────────────────────────────────────────────────────
    def logout(self):
        if self.smart_api:
            self.smart_api.terminateSession(CLIENT_ID)
            logger.info("👋 Logged out")

    # ── Profile ───────────────────────────────────────────────────────────────
    @property
    def profile(self) -> dict:
        return self._profile

    def __enter__(self):
        return self.login()

    def __exit__(self, *args):
        self.logout()


# ── Quick helper ──────────────────────────────────────────────────────────────
def get_session() -> AngelSession:
    """Convenience: create and login in one call."""
    return AngelSession().login()
