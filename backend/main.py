"""Backward-compatible ASGI entrypoint re-exporting `backend.app:app`."""

from backend.app import app, create_app

__all__ = ["app", "create_app"]
