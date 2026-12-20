import json
import re
from pathlib import Path

from utils.locales import FOLDER, read_asset

ROOT = Path(__file__).resolve().parents[1]


def _flatten(node: dict, prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in node.items():
        if isinstance(value, dict):
            flat |= _flatten(value, f"{prefix}{key}.")
        else:
            flat[prefix + key] = value

    return flat


def _texts() -> dict[str, dict[str, str]]:
    asset = read_asset("/locales")
    assert asset is not None
    return {code: _flatten(texts) for code, texts in json.loads(asset[0]).items()}


def test_languages_have_the_same_texts_and_placeholders():
    texts = _texts()
    assert {"en", "ja"} <= set(texts)
    for code, flat in texts.items():
        assert set(flat) == set(texts["en"]), code
        for key, text in flat.items():
            fields = re.findall(r"{(\w+)}", text)
            assert sorted(fields) == sorted(re.findall(r"{(\w+)}", texts["en"][key])), (code, key)


def test_pages_use_known_texts_only():
    known = _texts()["en"]
    for page, section in (("serve/chat.html", "chat"), ("eval/dashboard.html", "dashboard")):
        html = (ROOT / page).read_text(encoding="utf-8")
        used = set(re.findall(r'data-i18n(?:-label)?="([^"]+)"', html))
        used |= set(re.findall(r'\bt\("(\w+\.\w+)"[,)]', html))
        used |= {f"{section}.{key}" for key in re.findall(r'\bT\("(\w+)"[,)]', html)}
        assert len(used) > 10 and used <= set(known), (page, used - set(known))
        assert not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", html), f"untranslated text in {page}"


def test_only_known_files_are_served():
    assert read_asset("/i18n.js") == (
        (FOLDER / "i18n.js").read_bytes(),
        "text/javascript; charset=utf-8",
    )
    assert read_asset("/locales/../.env") is None
