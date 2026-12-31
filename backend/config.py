"""Configuration and model constants for Say It My Way (100% Free-Tier Gemini stack)."""

from __future__ import annotations

import os
import secrets
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime settings with Free-Tier Gemini defaults and optional env overrides."""

    gemini_api_key: str
    use_mock: bool
    fusion_model: str
    decision_model: str
    live_model: str
    tts_model: str
    api_version: str
    token_secret: str
    token_ttl_seconds: int
    tts_voice: str


def _read_keychain_gemini_key() -> str:
    """Read GEMINI_API_KEY from macOS Keychain if explicitly allowed in local dev."""
    if sys.platform != "darwin":
        return ""
    if os.getenv("DISABLE_KEYCHAIN_GEMINI", "0") == "1":
        return ""
    try:
        out = subprocess.check_output(
            ["security", "find-generic-password", "-s", "GEMINI_API_KEY", "-w"],
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return ""


def get_settings() -> Settings:
    """Load settings from environment (with safe local Keychain fallback)."""
    force_mock = os.getenv("SAYITMYWAY_MOCK", "0") == "1"
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key and not force_mock:
        api_key = _read_keychain_gemini_key()

    use_mock = force_mock or not bool(api_key)

    return Settings(
        gemini_api_key=api_key,
        use_mock=use_mock,
        fusion_model=os.getenv("GEMINI_MODEL", "models/gemini-helium"),
        decision_model=os.getenv("GEMINI_DECISION_MODEL", "models/gemini-decision-2"),
        live_model=os.getenv("GEMINI_LIVE_MODEL", "models/gemini-live-1"),
        tts_model=os.getenv("GEMINI_TTS_MODEL", "models/gemini-3.8-flash-lite-tts"),
        api_version="v1beta",
        token_secret=os.getenv("CONFIRMATION_TOKEN_SECRET", "") or secrets.token_hex(32),
        token_ttl_seconds=int(os.getenv("CONFIRMATION_TOKEN_TTL_SECONDS", "600")),
        tts_voice=os.getenv("GEMINI_TTS_VOICE", "Kore"),
    )
