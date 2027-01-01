"""Tests for backend/config.py (keychain decoding, secret redaction, deprecated-model guards)."""

from __future__ import annotations

import base64
import pytest

from backend.config import (
    DEFAULT_CORS_ALLOWED_ORIGINS,
    Settings,
    decode_keychain_secret,
    load_gemini_api_key,
    load_settings,
    normalize_model_name,
    parse_cors_origins,
)


@pytest.mark.parametrize(
    "bad_model",
    [
        "gemini-4-argon",
        "models/gemini-4-argon",
        "argon",
        "gemini-2.5-flash",
        "models/gemini-2.5-pro",
        "gemini-2.0-flash",
        "gemini-1.5-pro",
        "gemini-3.8-live",
        "models/gemini-3.8-live-preview",
        "   ",
    ],
)
def test_deprecated_or_empty_models_rejected(bad_model: str) -> None:
    with pytest.raises(ValueError):
        normalize_model_name(bad_model)


def test_settings_rejects_deprecated_model_in_any_slot() -> None:
    with pytest.raises(ValueError):
        Settings(gemini_api_key="", gemini_model="gemini-4-argon")
    with pytest.raises(ValueError):
        Settings(gemini_api_key="", decision_model="gemini-2.5-flash")
    with pytest.raises(ValueError):
        Settings(gemini_api_key="", live_model="gemini-3.8-live")
    with pytest.raises(ValueError):
        Settings(gemini_api_key="", tts_model="gemini-1.5-flash")


def test_normalize_strips_models_prefix_and_accepts_valid_models() -> None:
    assert normalize_model_name("models/gemini-helium") == "gemini-helium"
    assert normalize_model_name("gemini-4-neon") == "gemini-4-neon"
    assert normalize_model_name("models/gemini-decision-2") == "gemini-decision-2"
    assert normalize_model_name("models/gemini-live-1") == "gemini-live-1"
    assert normalize_model_name("models/gemini-3.8-flash-lite-tts") == "gemini-3.8-flash-lite-tts"


def test_decode_keychain_secret_go_keyring_base64() -> None:
    encoded = base64.b64encode(b"FakeTestKey12345\n").decode("ascii")
    assert decode_keychain_secret(f"go-keyring-base64:{encoded}") == "FakeTestKey12345"
    assert decode_keychain_secret("plain-key-value ") == "plain-key-value"
    assert decode_keychain_secret(None) == ""
    assert decode_keychain_secret("go-keyring-base64:%%%invalid%%%") == ""


def test_load_gemini_api_key_respects_env_and_keychain_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-key-abc")
    assert load_gemini_api_key() == "env-key-abc"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ALLOW_DEV_KEYCHAIN", "0")
    assert load_gemini_api_key() == ""

    monkeypatch.setenv("ALLOW_DEV_KEYCHAIN", "1")
    encoded = base64.b64encode(b"keychain-key-xyz").decode("ascii")
    monkeypatch.setattr("backend.config.keyring.get_password", lambda s, u: f"go-keyring-base64:{encoded}")
    assert load_gemini_api_key() == "keychain-key-xyz"

    def _boom(service: str, user: str) -> str:
        raise RuntimeError("keychain locked")

    monkeypatch.setattr("backend.config.keyring.get_password", _boom)
    assert load_gemini_api_key() == ""


def test_settings_repr_redacts_secrets_and_validates_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-api-key")
    monkeypatch.setenv("CONFIRMATION_HMAC_SECRET", "super-secret-hmac")
    monkeypatch.setenv("GEMINI_LIVE_MAX_RPD", "18")
    settings = load_settings()
    rendered = repr(settings)
    assert "super-secret-api-key" not in rendered
    assert "super-secret-hmac" not in rendered
    assert "gemini_key_configured=True" in rendered
    assert settings.api_version == "v1beta"
    assert settings.store_policy is False

    with pytest.raises(ValueError):
        Settings(gemini_api_key="", api_version="v1")
    with pytest.raises(ValueError):
        Settings(gemini_api_key="", store_policy=True)
    with pytest.raises(ValueError):
        Settings(gemini_api_key="", confirmation_ttl_seconds=0)
    with pytest.raises(ValueError):
        Settings(gemini_api_key="", live_max_rpd=-1)
    with pytest.raises(ValueError):
        Settings(gemini_api_key="", live_max_rpm=0)


def test_parse_cors_origins_defaults_and_blocks_wildcard() -> None:
    assert parse_cors_origins(None) == DEFAULT_CORS_ALLOWED_ORIGINS
    assert parse_cors_origins("*") == DEFAULT_CORS_ALLOWED_ORIGINS
    assert parse_cors_origins("https://sayitmyway.example, *, http://localhost:5173") == (
        "https://sayitmyway.example",
        "http://localhost:5173",
    )

