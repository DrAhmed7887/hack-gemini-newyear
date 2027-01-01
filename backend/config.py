"""Configuration, safe key loading, CORS defaults, and deprecated-model guards for Say It My Way.

100% Free-Tier Gemini v1beta defaults (`store=False`). Never logs or prints API keys.
"""

from __future__ import annotations

import base64
import os
import secrets
from dataclasses import dataclass

import keyring

API_VERSION = "v1beta"
STORE_POLICY = False

DEPRECATED_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "argon",
    "gemini-2.5",
    "gemini-2.0",
    "gemini-1.5",
    "gemini-3.8-live",
)

DEFAULT_CORS_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:8011",
    "http://localhost:8011",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)

KEYRING_SERVICE = "gemini-api"
KEYRING_USERNAME = "api-key"


def normalize_model_name(model_name: str) -> str:
    """Strip optional leading 'models/' prefix and validate against deprecated models."""
    cleaned = model_name.strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    if not cleaned:
        raise ValueError("Model name must not be empty.")
    lowered = cleaned.lower()
    for banned in DEPRECATED_MODEL_SUBSTRINGS:
        if banned in lowered:
            raise ValueError(
                f"Deprecated or disallowed Gemini model '{model_name}' rejected "
                f"(matches forbidden pattern '{banned}')."
            )
    return cleaned


def parse_cors_origins(raw: str | None) -> tuple[str, ...]:
    """Parse comma-separated CORS origins, rejecting wildcard '*' in favor of explicit origins."""
    if not raw or not raw.strip():
        return DEFAULT_CORS_ALLOWED_ORIGINS
    origins = tuple(item.strip() for item in raw.split(",") if item.strip() and item.strip() != "*")
    return origins or DEFAULT_CORS_ALLOWED_ORIGINS


def decode_keychain_secret(raw: str | None) -> str:
    """Decode a raw or `go-keyring-base64:`-encoded keychain secret without logging it."""
    if not raw:
        return ""
    stripped = raw.strip()
    if stripped.startswith("go-keyring-base64:"):
        encoded = stripped.split(":", 1)[1].strip()
        try:
            return base64.b64decode(encoded).decode("utf-8").strip()
        except Exception:
            return ""
    return stripped


def load_gemini_api_key() -> str:
    """Load GEMINI_API_KEY from env, or dev Keychain when ALLOW_DEV_KEYCHAIN=1."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    if os.environ.get("ALLOW_DEV_KEYCHAIN", "1").strip() != "1":
        return ""

    try:
        raw = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
    except Exception:
        return ""

    return decode_keychain_secret(raw)


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for Say It My Way."""

    gemini_api_key: str
    gemini_model: str = "gemini-helium"
    decision_model: str = "gemini-decision-2"
    live_model: str = "gemini-live-1"
    tts_model: str = "gemini-3.8-flash-lite-tts"
    confirmation_hmac_secret: str = ""
    confirmation_ttl_seconds: int = 300
    live_max_rpd: int = 18
    live_max_rpm: int = 5
    cors_allowed_origins: tuple[str, ...] = DEFAULT_CORS_ALLOWED_ORIGINS
    trust_proxy_headers: bool = False
    api_version: str = API_VERSION
    store_policy: bool = STORE_POLICY
    port: int = 8000

    def __post_init__(self) -> None:
        object.__setattr__(self, "gemini_model", normalize_model_name(self.gemini_model))
        object.__setattr__(self, "decision_model", normalize_model_name(self.decision_model))
        object.__setattr__(self, "live_model", normalize_model_name(self.live_model))
        object.__setattr__(self, "tts_model", normalize_model_name(self.tts_model))
        if not self.confirmation_hmac_secret:
            object.__setattr__(self, "confirmation_hmac_secret", secrets.token_hex(32))
        if self.confirmation_ttl_seconds <= 0:
            raise ValueError("confirmation_ttl_seconds must be positive.")
        if self.live_max_rpd < 0:
            raise ValueError("live_max_rpd must be non-negative.")
        if self.live_max_rpm <= 0:
            raise ValueError("live_max_rpm must be positive.")
        if self.api_version != "v1beta":
            raise ValueError("api_version must be pinned to 'v1beta'.")
        if self.store_policy is not False:
            raise ValueError("store_policy must be pinned to False.")

    @property
    def gemini_key_configured(self) -> bool:
        return bool(self.gemini_api_key)

    def __repr__(self) -> str:
        """Redact secrets in any accidental repr/logging output."""
        return (
            "Settings("
            f"gemini_key_configured={self.gemini_key_configured}, "
            f"gemini_model={self.gemini_model!r}, "
            f"decision_model={self.decision_model!r}, "
            f"live_model={self.live_model!r}, "
            f"tts_model={self.tts_model!r}, "
            f"api_version={self.api_version!r}, "
            f"store_policy={self.store_policy}, "
            f"live_max_rpd={self.live_max_rpd}, "
            f"live_max_rpm={self.live_max_rpm}"
            ")"
        )


def load_settings() -> Settings:
    """Build validated Settings from environment variables and optional dev Keychain."""
    api_key = load_gemini_api_key()
    hmac_secret = os.environ.get("CONFIRMATION_HMAC_SECRET", "").strip() or secrets.token_hex(32)
    return Settings(
        gemini_api_key=api_key,
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-helium"),
        decision_model=os.environ.get("GEMINI_DECISION_MODEL", "gemini-decision-2"),
        live_model=os.environ.get("GEMINI_LIVE_MODEL", "gemini-live-1"),
        tts_model=os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts"),
        confirmation_hmac_secret=hmac_secret,
        confirmation_ttl_seconds=int(os.environ.get("CONFIRMATION_TTL_SECONDS", "300")),
        live_max_rpd=int(os.environ.get("GEMINI_LIVE_MAX_RPD", "18")),
        live_max_rpm=int(os.environ.get("GEMINI_LIVE_MAX_RPM", "5")),
        cors_allowed_origins=parse_cors_origins(os.environ.get("CORS_ALLOWED_ORIGINS")),
        trust_proxy_headers=os.environ.get("TRUST_PROXY_HEADERS", "0").strip() == "1",
        port=int(os.environ.get("PORT", "8000")),
    )
