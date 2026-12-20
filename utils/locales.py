"""Texts of the web pages, one JSON file per language in locales/.

To add a language, copy locales/en.json to e.g. locales/fr.json and translate the values.
The pages list every file they find; no code has to change.
"""

from __future__ import annotations

import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "locales"


def read_asset(url_path: str) -> tuple[bytes, str] | None:
    """Body and content type of the two files the pages need, or None for other paths."""
    if url_path == "/i18n.js":
        return (FOLDER / "i18n.js").read_bytes(), "text/javascript; charset=utf-8"

    if url_path == "/locales":
        # Read on every request, so that edited texts show up after a page reload.
        texts = {
            file.stem: json.loads(file.read_text(encoding="utf-8"))
            for file in sorted(FOLDER.glob("*.json"))
        }
        return json.dumps(texts, ensure_ascii=False).encode(), "application/json"

    return None
