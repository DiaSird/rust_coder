"""Fixes as small edits instead of whole files.

A fix answer names the file and replaces a few lines in it::

    === edit src/lib.rs ===
    <<<<<<< SEARCH
        let n: u32 = text.len();
    =======
        let n = text.len() as u32;
    >>>>>>> REPLACE
    === end ===

Several SEARCH/REPLACE blocks may follow each other in one edit. A whole new file can still be
written with the usual `=== path ===` markers (agent/answer.py). Rewriting whole files made fixes
of long crates run out of tokens (docs/round2_report.md).
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

_EDIT = re.compile(r"^=== edit (.+?) ===[ \t]*\n(.*?)^=== end ===[ \t]*$", re.M | re.S)
_BLOCK = re.compile(
    r"^<<<<<<< SEARCH[ \t]*\n(.*?)^=======[ \t]*\n(.*?)^>>>>>>> REPLACE[ \t]*$", re.M | re.S
)
CONTEXT = 2  # unchanged lines kept around a change, more when the text is not unique


@dataclass(frozen=True)
class Edit:
    path: str
    search: str
    replace: str


def parse_edits(text: str) -> list[Edit]:
    edits = []
    for edit in _EDIT.finditer(text):
        path = edit.group(1).strip("` ")
        for block in _BLOCK.finditer(edit.group(2)):
            edits.append(Edit(path, block.group(1), block.group(2)))

    return edits


def _find(text: str, search: str) -> tuple[int, int] | None:
    """Character span of search in text: exact, else line by line ignoring indentation."""
    if search and text.count(search) == 1:
        start = text.index(search)
        if start == 0 or text[start - 1] == "\n":  # whole lines, so the indentation fits
            return start, start + len(search)

    lines = text.splitlines(keepends=True)
    wanted = [line.strip() for line in search.splitlines()]
    while wanted and not wanted[-1]:
        wanted.pop()
    if not wanted:
        return None

    hits = [
        i
        for i in range(len(lines) - len(wanted) + 1)
        if [line.strip() for line in lines[i : i + len(wanted)]] == wanted
    ]
    if len(hits) != 1:
        return None

    start = sum(len(line) for line in lines[: hits[0]])
    return start, start + sum(len(line) for line in lines[hits[0] : hits[0] + len(wanted)])


def apply_edits(files: dict[str, str], edits: list[Edit]) -> tuple[dict[str, str], list[str]]:
    """Files with the edits applied, and a message for every edit that did not apply."""
    files = dict(files)
    problems = []
    for edit in edits:
        text = files.get(edit.path)
        if text is None:
            problems.append(f"{edit.path}: no such file")
            continue

        span = _find(text, edit.search)
        if span is None:
            first = edit.search.strip().splitlines()[:1] or [""]
            problems.append(f"{edit.path}: SEARCH text not found once: {first[0][:80]}")
            continue

        files[edit.path] = text[: span[0]] + edit.replace + text[span[1] :]

    return files, problems


def make_edits(old: dict[str, str], new: dict[str, str]) -> str:
    """The edits that turn old into new: unchanged files are left out, new files are written
    whole, and each changed region keeps enough context to be found exactly once."""
    from agent.answer import join_files

    parts = []
    for path, text in new.items():
        if path not in old:
            parts.append(join_files({path: text}))
        elif old[path] != text:
            blocks = _blocks(old[path], text)
            parts.append(f"=== edit {path} ===\n{''.join(blocks)}=== end ===\n")

    return "\n".join(parts)


def _blocks(old: str, new: str) -> list[str]:
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    blocks = []
    for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(CONTEXT):
        i1, i2, j1, j2 = group[0][1], group[-1][2], group[0][3], group[-1][4]
        # Widen the context until the SEARCH text is unique in the old file.
        while "".join(a).count("".join(a[i1:i2])) != 1 and (i1 > 0 or i2 < len(a)):
            i1, j1 = max(i1 - 1, 0), max(j1 - 1, 0) if i1 > 0 else j1
            i2, j2 = min(i2 + 1, len(a)), min(j2 + 1, len(b)) if i2 < len(a) else j2

        search, replace = "".join(a[i1:i2]), "".join(b[j1:j2])
        blocks.append(f"<<<<<<< SEARCH\n{_nl(search)}=======\n{_nl(replace)}>>>>>>> REPLACE\n")

    return blocks


def _nl(text: str) -> str:
    return text if not text or text.endswith("\n") else text + "\n"


def apply_fix(files: dict[str, str], answer: str) -> tuple[dict[str, str], list[str]]:
    """A fix answer: whole new files and edits of existing ones."""
    from agent.answer import split_files

    files, problems = apply_edits(files | split_files(answer), parse_edits(answer))
    if not problems and not parse_edits(answer) and not split_files(answer):
        problems = ["the answer contains no edits"]

    return files, problems
