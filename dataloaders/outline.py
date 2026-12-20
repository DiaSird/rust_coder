"""Describe the design of existing Rust code: its files, public items and their doc comments.

The text is taken from the code itself, so a training answer can start with a design that a
human wrote (as doc comments) and that always matches the code below it.
"""

from __future__ import annotations

import re

from tree_sitter import Node, Parser

from dataloaders.skeleton import RUST, _doc_before, _name, _walk

MAX_ITEMS = 40  # per file
MAX_SIGNATURE = 160
MAX_SENTENCE = 160
_KINDS = {
    "struct_item": "struct",
    "enum_item": "enum",
    "trait_item": "trait",
    "type_item": "type",
    "macro_definition": "macro",
}


def outline(files: dict[str, str]) -> list[str]:
    """Markdown list of the files and the public items in them."""
    lines: list[str] = []
    for path, text in files.items():
        if not path.endswith(".rs"):
            continue

        summary = file_summary(path, text)
        lines.append(f"- `{path}`" + (f": {summary}" if summary else ""))
        if not path.startswith("tests/"):
            lines += [f"  - {item}" for item in _public_items(text)]

    return lines


def file_summary(path: str, text: str) -> str:
    """First sentence of the module documentation."""
    if path == "Cargo.toml":
        return "package settings."
    if path.startswith("tests/"):
        return "integration tests."

    docs = re.findall(r"^//!(.*)$", text, re.M)
    return first_sentence(line.strip() for line in docs)


def first_sentence(lines) -> str:
    """First sentence of a doc comment, without headings."""
    words: list[str] = []
    for line in lines:
        if line.startswith(("#", "```", "[!", "<")):
            if words:
                break

            continue
        if not line and words:
            break

        words.append(line)

    text = " ".join(" ".join(words).split())
    sentence = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return sentence if len(sentence) <= MAX_SENTENCE else sentence[:MAX_SENTENCE].rstrip() + "..."


def _public_items(text: str) -> list[str]:
    data = text.encode()
    items: list[str] = []
    for node, in_test in _walk(Parser(RUST).parse(data).root_node):
        if in_test:
            continue

        title = _title(node, data)
        if title is None:
            continue

        doc = first_sentence(_doc_before(node))
        items.append(f"`{title}`" + (f": {doc}" if doc else ""))

    return items[:MAX_ITEMS]


def _title(node: Node, data: bytes) -> str | None:
    """How an item is shown in the design, or None when it is not part of the public API."""
    if node.type == "impl_item":
        return f"impl {_name(node)}" if node.child_by_field_name("trait") else None

    source = data[node.start_byte : node.end_byte].decode("utf-8", "replace")
    if node.type == "macro_definition":
        return f"macro {_name(node)}!"
    if not source.startswith("pub ") and not source.startswith("pub\n"):
        return None
    if node.type in _KINDS:
        return f"pub {_KINDS[node.type]} {_name(node)}"
    if node.type != "function_item":
        return None

    body = node.child_by_field_name("body")
    if body is None:
        return None

    signature = data[node.start_byte : body.start_byte].decode("utf-8", "replace")
    signature = " ".join(signature.split())
    if len(signature) > MAX_SIGNATURE:
        return f"pub fn {_name(node)}"

    owner = node.parent.parent if node.parent is not None else None
    if owner is not None and owner.type == "impl_item":
        kind = owner.child_by_field_name("type")
        if kind is not None and kind.text is not None:
            type_name = kind.text.decode().split("<")[0]
            return signature.replace(f"fn {_name(node)}", f"fn {type_name}::{_name(node)}", 1)

    return signature
