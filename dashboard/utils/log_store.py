"""Persistent admin action logs (JSON on disk)."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADMIN_LOGS_PATH = PROJECT_ROOT / "data" / "admin_logs.json"


def _read_all() -> dict:
    if not ADMIN_LOGS_PATH.exists():
        return {}
    try:
        with open(ADMIN_LOGS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _write_all(data: dict) -> None:
    ADMIN_LOGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ADMIN_LOGS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def save_log_entry(admin_username: str, action_data: dict) -> None:
    """Append one log entry under admin_username in data/admin_logs.json."""
    data = _read_all()
    key = str(admin_username)
    if key not in data or not isinstance(data[key], list):
        data[key] = []
    data[key].append(action_data)
    _write_all(data)


def load_logs_for_admin(admin_username: str) -> list:
    """Return log list for the given admin (empty if none)."""
    data = _read_all()
    entries = data.get(str(admin_username), [])
    return entries if isinstance(entries, list) else []


def load_all_logs() -> dict:
    """Return the full admin logs dictionary."""
    return _read_all()
