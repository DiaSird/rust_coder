"""The answer format of the model, used for training, evaluation and the agent.

The model first states its design, then announces and writes one file after another::

    ## Design
    - `src/lib.rs`: Small math helpers.
      - `pub fn add(a: i32, b: i32) -> i32`: Adds two numbers.

    ## Implementation
    Implementing `src/lib.rs`: Small math helpers.
    === src/lib.rs ===
    ...
    === end ===

A fix after a compiler error uses the same format, with only the changed files.
"""

from __future__ import annotations

import re

END = "end"
_PLACEHOLDER = re.compile(r"\b(?:todo|unimplemented)!\s*[(\[{]")
_MARKER = re.compile(r"^=== (.+?) ===[ \t]*$", re.M)

CODER_PROMPT = (
    "Write a Rust library crate for the requirements below. First state the design: the "
    "files, types and functions. Then implement it file by file (Cargo.toml and every source "
    "file), with doc comments and tests. Say what you implement before each file. Implement "
    "every function completely; do not leave placeholders such as `todo!()`. {libraries}\n"
    "Write each file between a `=== path ===` line and a `=== end ===` line.\n\n"
    "Requirements:\n{spec}"
)
STD_ONLY = "Use only the standard library (no dependencies)."

FIX_PROMPT = (
    "`{command}` failed:\n\n```text\n{output}\n```\n\n"
    "Explain the cause in one or two sentences and fix it with edits (agent/edits.py): for each "
    "file write `=== edit <path> ===`, then for each change `<<<<<<< SEARCH`, the exact lines to "
    "replace (only a few, unique in the file), `=======`, the new lines and `>>>>>>> REPLACE`, "
    "and end the file with `=== end ===`. Write a whole file only when it is new."
)
EDIT_PROMPT = (
    "Change `{path}` as follows: {request}\n\n```rust\n{text}\n```\n\n"
    "Answer with edits: `=== edit {path} ===`, then for each change `<<<<<<< SEARCH`, the exact "
    "lines to replace (only a few, unique in the file), `=======`, the new lines and "
    "`>>>>>>> REPLACE`, and `=== end ===`."
)

# The instruction of the earlier prompt, which asked for whole files (round 1 and 2 data).
OLD_FIX_INSTRUCTION = (
    "Explain the cause in one or two sentences and fix it. Write only the files you change, "
    "complete, each between a `=== path ===` line and a `=== end ===` line."
)


def join_files(files: dict[str, str]) -> str:
    """Files -> text with a marker line before and after each file."""
    return "\n".join(
        f"=== {path} ===\n{text.rstrip()}\n=== {END} ===\n" for path, text in files.items()
    )


def split_files(text: str) -> dict[str, str]:
    """The files in an answer. Text outside the markers is ignored."""
    markers = list(_MARKER.finditer(text))
    files: dict[str, str] = {}
    for index, marker in enumerate(markers):
        path = marker.group(1).strip("` ")
        if path == END or path.startswith("edit "):  # edits: agent/edits.py
            continue

        stop = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        files[path] = _without_fence(text[marker.end() + 1 : stop]).rstrip("\n") + "\n"

    return files


def _without_fence(text: str) -> str:
    """Remove a Markdown code fence that the model put around a whole file."""
    match = re.fullmatch(r"\s*```\w*\n(.*?)\n```\s*", text, re.S)
    return match.group(1) if match else text


def has_placeholder(files: dict[str, str]) -> bool:
    return any(_PLACEHOLDER.search(text) for path, text in files.items() if path.endswith(".rs"))


def is_safe_path(path: str) -> bool:
    """Only plain relative paths: an answer must not write outside the crate."""
    parts = path.replace("\\", "/").split("/")
    return bool(re.fullmatch(r"[\w./-]+", path)) and not path.startswith("/") and ".." not in parts


def write_answer(files: dict[str, str]) -> str:
    """The ideal answer for a finished crate: its design, then all files."""
    from dataloaders.outline import file_summary, outline

    design = outline(files)
    parts = ["## Design", *design, "", "## Implementation"]
    for path, text in files.items():
        summary = file_summary(path, text)
        parts.append(f"Implementing `{path}`" + (f": {summary}" if summary else "."))
        parts.append(join_files({path: text}))

    return "\n".join(parts)
