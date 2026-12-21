"""Training pairs for fixing: human-written code with one small injected mistake.

Each file of data/skeleton/skeleton.jsonl passes its tests. We change one thing in it (drop a
`use`, a `mut`, a `?`, a `&`, a cast, or misspell a name), keep the change only when the real
compiler or the tests fail, and train the model to answer that output with the SEARCH/REPLACE
edit that restores the human code (agent/edits.py). The code and the error messages are real;
only the one-sentence explanation is a template.

Held-out practice tasks and files that share code with the held-out crates are left out.

    python -m dataloaders.fix_data --out data/fixes/fixes.jsonl --per_file 2
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

from agent.answer import CODER_PROMPT, FIX_PROMPT, STD_ONLY, join_files  # noqa: E402
from agent.edits import make_edits  # noqa: E402
from agent.run import MAX_OUTPUT, check_in_sandbox  # noqa: E402

MANIFEST = '[package]\nname = "module"\nversion = "0.1.0"\nedition = "2021"\n'


@dataclass(frozen=True)
class Mistake:
    name: str
    pattern: re.Pattern[str]
    replace: Callable[[re.Match[str]], str]
    explain: str  # {good}: the original text, {bad}: the text with the mistake


def _drop(group: int) -> Callable[[re.Match[str]], str]:
    def replace(match: re.Match[str]) -> str:
        whole = match.group(0)
        start, end = match.start(group) - match.start(0), match.end(group) - match.start(0)
        return whole[:start] + whole[end:]

    return replace


def _misspell(match: re.Match[str]) -> str:
    name = match.group(1)
    return match.group(0).replace(name, name[:-1], 1)


MISTAKES = [
    Mistake(
        "missing use",
        re.compile(r"^use (?:std|core)::[^;]+;\n", re.M),
        lambda m: "",
        "The import `{good}` is missing, so the names it brings into scope are not found.",
    ),
    Mistake(
        "missing mut",
        re.compile(r"\blet (mut )\w+"),
        _drop(1),
        "`{bad}` is changed later, so it must be declared `{good}`.",
    ),
    Mistake(
        "missing ?",
        re.compile(r"\w\)(\?)[;.]"),
        _drop(1),
        "The error in `{bad}` must be passed on with `?`: `{good}`.",
    ),
    Mistake(
        "missing borrow",
        re.compile(r"\((&)(?:mut )?[a-z_]\w*[,)]"),
        _drop(1),
        "The argument in `{bad}` must be passed by reference: `{good}`.",
    ),
    Mistake(
        "missing cast",
        re.compile(r"\w( as (?:usize|u32|u64|i32|i64|u8|f64))\b"),
        _drop(1),
        "`{bad}` has the wrong type; it needs the cast: `{good}`.",
    ),
    Mistake(
        "misspelled name",
        re.compile(r"\blet (?:mut )?([a-z_]\w{3,})\b"),
        _misspell,
        "`{bad}` misspells the name `{good}` that the code uses later.",
    ),
]


def code_part(source: str) -> int:
    """Index of the test module: mistakes go into the code before it."""
    found = re.search(r"^#\[cfg\(test\)\]", source, re.M)
    return found.start() if found else len(source)


def inject(source: str, rng: random.Random) -> tuple[str, Mistake, str, str] | None:
    """The source with one mistake, the mistake, and the changed text before and after."""
    end = code_part(source)
    # First the kind of mistake, then the place: every kind is about equally common.
    options = {
        mistake.name: (mistake, matches)
        for mistake in MISTAKES
        if (matches := list(mistake.pattern.finditer(source, 0, end)))
    }
    if not options:
        return None

    mistake, matches = options[rng.choice(sorted(options))]
    match = rng.choice(matches)
    bad = mistake.replace(match)
    changed = source[: match.start()] + bad + source[match.end() :]
    return changed, mistake, match.group(0).strip(), bad.strip()


def pair(spec: str, source: str, rng: random.Random) -> dict[str, str] | None:
    injected = inject(source, rng)
    if injected is None:
        return None

    broken, mistake, original, mistaken = injected
    good = {"Cargo.toml": MANIFEST, "src/lib.rs": source}
    bad = {"Cargo.toml": MANIFEST, "src/lib.rs": broken}
    check = check_in_sandbox(bad)
    if check.ok:
        return None  # the change did not break anything

    request = FIX_PROMPT.format(command=check.command, output=check.output[:MAX_OUTPUT])
    context = [
        {"role": "assistant", "content": join_files(bad)},
        {"role": "user", "content": request},
    ]
    explanation = mistake.explain.format(good=original, bad=mistaken)
    response = explanation + "\n\n" + make_edits(bad, good)
    return {
        "instruction": CODER_PROMPT.format(spec=spec, libraries=STD_ONLY),
        "context": json.dumps(context, ensure_ascii=False),
        "response": response,
        "mistake": mistake.name,
    }


def main(argv: list[str] | None = None) -> int:
    from agent.practice import HOLDOUT, TASKS
    from sandbox import parallel_map

    ap = argparse.ArgumentParser(description="Fix examples from injected mistakes.")
    ap.add_argument("--source", type=Path, default=ROOT / "data/skeleton/skeleton.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data/fixes/fixes.jsonl")
    ap.add_argument("--per_file", type=int, default=2)
    ap.add_argument("--max_chars", type=int, default=6000, help="longer files do not fit")
    args = ap.parse_args(argv)

    held_out = set(json.loads(HOLDOUT.read_text()))
    known = {row["name"] for row in map(json.loads, TASKS.open(encoding="utf-8"))}
    rows = [json.loads(line) for line in args.source.open(encoding="utf-8")]
    # Only files that became practice tasks: those passed the checks against held-out crates.
    rows = [
        row
        for row in rows
        if row["hexsha"] in known
        and row["hexsha"] not in held_out
        and len(row["solution"]) <= args.max_chars
    ]
    jobs = [
        (row["spec"], row["solution"], random.Random(f"{row['hexsha']}-{n}"))
        for row in rows
        for n in range(args.per_file)
    ]
    pairs = parallel_map(lambda job: pair(*job), jobs)
    kept = [p for p in pairs if p is not None]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as out:
        for row in kept:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts: dict[str, int] = {}
    for row in kept:
        counts[row["mistake"]] = counts.get(row["mistake"], 0) + 1

    print(f"{len(kept)} fix pairs from {len(jobs)} injected mistakes: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
