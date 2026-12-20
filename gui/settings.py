"""Remembers folders and analysis inputs between runs of the app, in a JSON file in the user's home folder"""

import json
from pathlib import Path
from typing import Any

FILE = Path.home() / ".wisp_data_analysis" / "settings.json"
_settings = None


def _load():
    global _settings
    if _settings is None:
        try:
            _settings = json.loads(FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _settings = {}
    return _settings


def get(key, default=None) -> Any:
    return _load().get(key, default)


def put(key, value):
    _load()[key] = value
    try:
        FILE.parent.mkdir(parents=True, exist_ok=True)
        FILE.write_text(json.dumps(_settings, indent=1, default=str), encoding="utf-8")
    except OSError as e:
        print(f"[SETTINGS] couldn't save: {e}")
