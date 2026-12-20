"""Code-quality gate for a whole Cargo project, run inside the isolated sandbox.

The checks are:
- ``cargo fmt --check``
- ``cargo clippy`` with pedantic lints, ``unwrap_used`` / ``expect_used``,
  ``missing_docs`` and ``unsafe_code``
- ``cargo test``
- ``cargo mutants``, which measures how many injected bugs the tests catch

Only offline projects work: either no dependencies, or dependencies already
vendored into the project. The sandbox has no network.

Usage:
    python eval/quality.py path/to/crate [--no-mutants] [--json]
"""

from __future__ import annotations

import argparse
import json
import re
import io
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sandbox import StepResult, get_backend

# Every step runs in the job directory with a private, writable CARGO_HOME.
_ENV = "export CARGO_HOME=$PWD/.cargo-home CARGO_NET_OFFLINE=true CARGO_TERM_COLOR=never;"

CLIPPY_FLAGS = (
    "-W clippy::pedantic -W clippy::unwrap_used -W clippy::expect_used "
    "-W missing_docs -W unsafe_code"
)

# Output is truncated to the last few KB, so each step prints a compact summary
# computed inside the container instead of the full compiler output.
FMT_CMD = _ENV + "cargo fmt --check >/dev/null 2>&1; echo fmt_rc=$?"
CLIPPY_CMD = (
    _ENV
    + f"cargo clippy --all-targets --quiet -- {CLIPPY_FLAGS} > .clippy.log 2>&1; rc=$?; "
    + "echo clippy_rc=$rc; "
    + "echo warnings=$(grep -c '^warning' .clippy.log); "
    + "echo errors=$(grep -c '^error' .clippy.log); "
    + "echo missing_docs=$(grep -c 'missing documentation' .clippy.log); "
    + "echo unsafe=$(grep -c 'usage of an .unsafe' .clippy.log); "
    + "grep -oE 'index.html#[a-z_0-9]+' .clippy.log | sed 's/index.html#/lint=/'; "
    + "grep -m 20 -E '^(error|warning)' .clippy.log | sed 's/^/msg=/'; "
    + "exit 0"
)
TEST_CMD = (
    _ENV
    + "cargo test --quiet > .test.log 2>&1; echo test_rc=$?; "
    + "grep -E '^test result:' .test.log | sed 's/^/result=/'; "
    + "grep -m 20 -E '^(error|---- |thread )' .test.log | sed 's/^/msg=/'"
)
MUTANTS_CMD = (
    _ENV
    + "cargo mutants --no-shuffle -j 1 --timeout 20 --output /tmp/mut > .mut.log 2>&1; "
    + "echo mutants_rc=$?; tail -n 3 .mut.log | sed 's/^/summary=/'"
)

_TEST_RESULT = re.compile(r"(\d+) passed; (\d+) failed")
_MUTANT_COUNTS = re.compile(r"(\d+) (missed|caught|unviable|timeouts?)")


@dataclass
class QualityReport:
    """Result of all checks; ``score`` is in [0, 1]."""

    build_ok: bool = False
    fmt_ok: bool = False
    tests_ok: bool = False
    tests_passed: int = 0
    tests_failed: int = 0
    clippy_warnings: int = 0
    missing_docs: int = 0
    unsafe_blocks: int = 0
    lints: dict[str, int] = field(default_factory=dict)
    mutants_caught: int = 0
    mutants_missed: int = 0
    mutants_timeout: int = 0
    mutants_unviable: int = 0
    messages: list[str] = field(default_factory=list)
    score: float = 0.0

    @property
    def mutation_score(self) -> float | None:
        """Share of viable mutants the tests caught (None when not measured)."""
        total = self.mutants_caught + self.mutants_missed
        return self.mutants_caught / total if total else None


def _kv(output: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for line in output.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.isidentifier():
            pairs.append((key, value.strip()))

    return pairs


def _int(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 0


def parse_fmt(out: str, rep: QualityReport) -> None:
    rep.fmt_ok = dict(_kv(out)).get("fmt_rc") == "0"


def parse_clippy(out: str, rep: QualityReport) -> None:
    lints: Counter[str] = Counter()
    for key, value in _kv(out):
        if key == "clippy_rc":
            rep.build_ok = value == "0"
        elif key == "warnings":
            rep.clippy_warnings = _int(value)
        elif key == "missing_docs":
            rep.missing_docs = _int(value)
        elif key == "unsafe":
            rep.unsafe_blocks = _int(value)
        elif key == "lint":
            lints[value] += 1
        elif key == "msg":
            rep.messages.append(value)

    rep.lints = dict(lints.most_common())


def parse_test(out: str, rep: QualityReport) -> None:
    for key, value in _kv(out):
        if key == "test_rc":
            rep.tests_ok = value == "0"
        elif key == "result":
            m = _TEST_RESULT.search(value)
            if m:
                rep.tests_passed += int(m.group(1))
                rep.tests_failed += int(m.group(2))
        elif key == "msg":
            rep.messages.append(value)

    if rep.tests_passed == 0:
        rep.tests_ok = False  # a project without tests does not pass the gate


def parse_mutants(out: str, rep: QualityReport) -> None:
    for key, value in _kv(out):
        if key != "summary":
            continue

        for n, kind in _MUTANT_COUNTS.findall(value):
            if kind == "missed":
                rep.mutants_missed = int(n)
            elif kind == "caught":
                rep.mutants_caught = int(n)
            elif kind == "unviable":
                rep.mutants_unviable = int(n)
            else:
                rep.mutants_timeout = int(n)


def score(rep: QualityReport) -> float:
    """Hard gates (build, tests) first, then weighted quality signals.

    Weights: tests 0.4, lint-free 0.2, docs 0.1, fmt 0.1, mutation score 0.2.
    Without a mutation run, its weight is spread over the others.
    """
    if not (rep.build_ok and rep.tests_ok):
        return 0.0
    if rep.unsafe_blocks:
        return 0.1

    other = rep.clippy_warnings - rep.missing_docs
    parts = {
        "tests": (0.4, 1.0),
        "lint": (0.2, 1.0 / (1.0 + max(other, 0))),
        "docs": (0.1, 1.0 / (1.0 + rep.missing_docs)),
        "fmt": (0.1, 1.0 if rep.fmt_ok else 0.0),
    }
    ms = rep.mutation_score

    if ms is not None:
        parts["mutants"] = (0.2, ms)

    total_w = sum(w for w, _ in parts.values())
    return round(sum(w * v for w, v in parts.values()) / total_w, 4)


Steps = Callable[[list[StepResult]], Iterator[list[str] | None]]


def _steps(mutants: bool) -> Steps:
    def steps(results: list[StepResult]) -> Iterator[list[str] | None]:
        yield ["sh", "-c", FMT_CMD]
        yield ["sh", "-c", CLIPPY_CMD]
        if "clippy_rc=0" not in results[-1].output:
            return

        yield ["sh", "-c", TEST_CMD]
        if mutants and "test_rc=0" in results[-1].output:
            yield ["sh", "-c", MUTANTS_CMD]

    return steps


def assess(files: dict[str, str], *, mutants: bool = True, timeout: int = 600) -> QualityReport:
    """Run all checks on a project given as {relative path: file text}."""
    results = get_backend().run_job(files, _steps(mutants), timeout=timeout)
    rep = QualityReport()
    parsers = [parse_fmt, parse_clippy, parse_test, parse_mutants]

    for parser, res in zip(parsers, results):
        if res.timed_out:
            rep.messages.append(f"{parser.__name__.removeprefix('parse_')}: timeout")

        parser(res.output, rep)

    rep.score = score(rep)
    return rep


SKIP_DIRS = {"target", ".git", "mutants.out", "mutants.out.old"}


def load_project(root: Path) -> dict[str, str]:
    """Collect text files of a Cargo project (sources, manifests, tests)."""
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if not path.is_file() or SKIP_DIRS.intersection(rel.parts):
            continue
        if path.suffix in {".rs", ".toml", ".lock", ".md"} or path.name == "Cargo.lock":
            files[rel.as_posix()] = path.read_text(encoding="utf-8", errors="replace")

    if "Cargo.toml" not in files:
        raise SystemExit(f"{root} has no Cargo.toml")

    return files


def main(argv: list[str] | None = None) -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("project", type=Path)
    ap.add_argument("--no-mutants", action="store_true")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per step")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = assess(load_project(args.project), mutants=not args.no_mutants, timeout=args.timeout)

    if args.json:
        print(json.dumps(asdict(rep) | {"mutation_score": rep.mutation_score}, ensure_ascii=False))
    else:
        ms = rep.mutation_score
        print(f"score {rep.score:.3f}")
        print(f"build {rep.build_ok}  tests {rep.tests_passed} passed / {rep.tests_failed} failed")
        print(f"fmt {rep.fmt_ok}  warnings {rep.clippy_warnings} (missing_docs {rep.missing_docs})")
        print(f"mutation score {'-' if ms is None else f'{ms:.2f}'}")

        for name, n in list(rep.lints.items())[:10]:
            print(f"  {n:4d} {name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
