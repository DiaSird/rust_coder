"""Run the agent: instruction -> design -> implementation -> compile and test -> fix.

    python -m agent.run "A crate that parses semantic versions" --out my_crate

It talks to an OpenAI-compatible server (serve/chat.py, vLLM, llama.cpp). Everything the
model writes is compiled and tested in the sandbox without network access, never on the host.
The finished crate is written to --out, which must not exist yet.

Solutions that pass are also appended to runs/agent/solved.jsonl, the source for training the
model on its own verified answers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "eval"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from agent.edits import apply_fix  # noqa: E402
from agent.answer import (  # noqa: E402
    CODER_PROMPT,
    FIX_PROMPT,
    STD_ONLY,
    has_placeholder,
    is_safe_path,
    split_files,
)

Message = dict[str, str]
SOLVED = ROOT / "runs" / "agent" / "solved.jsonl"
MAX_OUTPUT = 3000  # characters of compiler output shown to the model


class Model(Protocol):
    def __call__(self, messages: list[Message], temperature: float) -> str: ...


@dataclass
class Check:
    """Result of one verification step."""

    command: str
    ok: bool
    output: str = ""


class Checker(Protocol):
    def __call__(self, files: dict[str, str]) -> Check: ...


@dataclass
class Attempt:
    files: dict[str, str] = field(default_factory=dict)
    ok: bool = False
    fixes: int = 0
    answer: str = ""  # the last answer of the model


class ServerModel:
    """Client of an OpenAI-compatible chat server. Prints the answer while it arrives."""

    def __init__(self, url: str, name: str, max_tokens: int) -> None:
        self.url, self.name, self.max_tokens = url.rstrip("/"), name, max_tokens

    def __call__(self, messages: list[Message], temperature: float) -> str:
        body = {
            "model": self.name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        request = urllib.request.Request(
            f"{self.url}/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        pieces: list[str] = []
        with urllib.request.urlopen(request, timeout=900) as response:
            for piece in _read_events(response):
                print(piece, end="", flush=True)
                pieces.append(piece)

        print(flush=True)
        return "".join(pieces)


def _read_events(lines: Iterator[bytes]) -> Iterator[str]:
    for line in lines:
        data = line.decode("utf-8").strip().removeprefix("data: ")
        if not data or data == "[DONE]":
            continue

        event = json.loads(data)
        if "error" in event:
            raise RuntimeError(event["error"]["message"])

        choices = event.get("choices")
        text = choices[0]["delta"].get("content") if choices else None
        if text:
            yield text


# --------------------------------------------------------------------------- verification


def check_in_sandbox(files: dict[str, str]) -> Check:
    """Compile with clippy, then run the tests. Stops at the first failure."""
    from sandbox import StepResult, get_backend

    # A private, writable CARGO_HOME: the rest of the container is read-only.
    env = "export CARGO_HOME=$PWD/.cargo-home CARGO_NET_OFFLINE=true CARGO_TERM_COLOR=never; "
    commands = ["cargo clippy --all-targets -q", "cargo test -q -- --test-threads=2"]

    def steps(results: list[StepResult]) -> Iterator[list[str] | None]:
        for command in commands:
            yield ["sh", "-c", env + command + " >log 2>&1; rc=$?; head -c 6000 log; exit $rc"]
            if not results[-1].ok:
                return

    results = get_backend().run_job(files, steps, timeout=240)
    return Check(commands[len(results) - 1], results[-1].ok, results[-1].output)


def check_files(files: dict[str, str], run: Checker) -> Check:
    """Cheap checks on the answer itself, then the compiler and the tests."""
    unsafe = [path for path in files if not is_safe_path(path)]
    if unsafe:
        return Check("check file names", False, f"not allowed: {', '.join(unsafe)}")
    if "Cargo.toml" not in files or not any(path.startswith("src/") for path in files):
        return Check("check files", False, "Cargo.toml or the source files are missing")
    if has_placeholder(files):
        return Check("check for placeholders", False, "todo!() or unimplemented!() is left")
    if not any("#[test]" in text for text in files.values()):
        return Check("check for tests", False, "the crate has no tests")

    return run(files)


# --------------------------------------------------------------------------- the loop


def solve(
    instruction: str,
    model: Model,
    checker: Checker,
    max_fixes: int = 4,
    temperature: float = 0.0,
    say: Callable[[str], None] = print,
) -> Attempt:
    """One candidate: write the crate, then fix it until it passes or the fixes run out."""
    prompt = CODER_PROMPT.format(spec=instruction, libraries=STD_ONLY)
    first: Message = {"role": "user", "content": prompt}
    messages = [first]
    attempt = Attempt()

    while True:
        attempt.answer = model(messages, temperature)
        problems: list[str] = []
        if attempt.fixes == 0:
            attempt.files = split_files(attempt.answer)
        else:
            attempt.files, problems = apply_fix(attempt.files, attempt.answer)

        say("\n[check] compiling and testing in the sandbox...")
        check = with_problems(check_files(attempt.files, checker), problems)
        if check.ok:
            say("[check] passed")
            attempt.ok = True
            return attempt

        say(f"[check] failed: {check.command}\n{check.output[:800]}")
        if attempt.fixes == max_fixes:
            return attempt

        attempt.fixes += 1
        say(f"\n[fix {attempt.fixes}/{max_fixes}]")
        # Only the current files and the newest error, so that the context stays short.
        messages = [
            first,
            {"role": "assistant", "content": _current_files(attempt.files)},
            {
                "role": "user",
                "content": FIX_PROMPT.format(
                    command=check.command, output=check.output[:MAX_OUTPUT]
                ),
            },
        ]


def with_problems(check: Check, problems: list[str]) -> Check:
    """Edits that could not be applied are reported to the model with the compiler output."""
    if not problems:
        return check

    note = "These edits were not applied:\n" + "\n".join(problems)
    return Check(check.command, False, f"{note}\n\n{check.output}")


def _current_files(files: dict[str, str]) -> str:
    from agent.answer import join_files

    return join_files(files) if files else "(no files)"


def best_attempt(attempts: list[Attempt]) -> Attempt | None:
    """The passing candidate with the best quality score (eval/quality.py)."""
    passed = [attempt for attempt in attempts if attempt.ok]
    if len(passed) < 2:
        return passed[0] if passed else None

    from quality import assess, score

    return max(passed, key=lambda attempt: score(assess(attempt.files, mutants=False)))


def save(instruction: str, attempt: Attempt, out: Path) -> None:
    for path, text in attempt.files.items():
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")

    SOLVED.parent.mkdir(parents=True, exist_ok=True)
    row = {"instruction": instruction, "files": attempt.files, "fixes": attempt.fixes}
    with SOLVED.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:  # Windows consoles may default to cp932
            reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Write, test and fix a Rust crate.")
    ap.add_argument("instruction")
    ap.add_argument("--out", type=Path, required=True, help="new folder for the finished crate")
    ap.add_argument("--url", default="http://127.0.0.1:8766/v1")
    ap.add_argument("--model", default="latest")
    ap.add_argument("--candidates", type=int, default=1, help="solutions to choose from")
    ap.add_argument("--max_fixes", type=int, default=4)
    ap.add_argument("--max_tokens", type=int, default=4096)
    a = ap.parse_args(argv)
    if a.out.exists():
        ap.error(f"{a.out} already exists")

    model = ServerModel(a.url, a.model, a.max_tokens)
    attempts: list[Attempt] = []
    start = time.time()
    for number in range(a.candidates):
        print(f"[candidate {number + 1}/{a.candidates}]", flush=True)
        # The first one takes the most likely answer, the others explore.
        temperature = 0.0 if number == 0 else 0.7
        attempts.append(solve(a.instruction, model, check_in_sandbox, a.max_fixes, temperature))

    best = best_attempt(attempts)
    minutes = (time.time() - start) / 60
    if best is None:
        print(f"\nNo candidate passed ({minutes:.1f} min).")
        return 1

    save(a.instruction, best, a.out)
    print(f"\nDone in {minutes:.1f} min with {best.fixes} fixes -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
