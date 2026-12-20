"""Evaluate the model on tasks with hidden tests (eval/tasks/*.txt).

Each task states the public API exactly. The model never sees the tests, so passing means that
the crate does what was asked for, which the model's own tests cannot show.

The tasks, tests and reference solutions were written by Claude Opus 5.5. They are used for
evaluation only and must never become training data. The reference solutions were scored as
first written, which gives a measured value to compare the model with:
    python eval/task_eval.py reference

Generation (GPU) and scoring (sandbox) are separate steps:
    python eval/task_eval.py generate --model round1 --ckpt <file.ckpt> --load_in_4bit
    python eval/task_eval.py score --model round1
Results: runs/task_eval/<model>.{completions,results}.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from agent.answer import CODER_PROMPT, STD_ONLY, is_safe_path, split_files  # noqa: E402

TASKS = ROOT / "eval" / "tasks"
OUT = ROOT / "runs" / "task_eval"
_ENV = "export CARGO_HOME=$PWD/.cargo-home CARGO_NET_OFFLINE=true CARGO_TERM_COLOR=never; "
_PASSED = re.compile(r"^test result: \w+\. (\d+) passed", re.M)


@dataclass(frozen=True)
class Task:
    name: str
    spec: str
    hidden: str
    reference: str

    @property
    def n_tests(self) -> int:
        return self.hidden.count("#[test]")

    @property
    def prompt(self) -> str:
        return CODER_PROMPT.format(spec=self.spec, libraries=STD_ONLY)


@dataclass
class Result:
    name: str
    sample: int = 0
    compiles: bool = False
    fits_api: bool = False  # the hidden tests compile against the crate
    passed: int = 0
    n_tests: int = 0
    own_tests: int = 0
    clippy: bool = False
    log: str = ""

    @property
    def ok(self) -> bool:
        return self.passed == self.n_tests > 0


def load_tasks() -> list[Task]:
    tasks = []
    for path in sorted(TASKS.glob("*.txt")):
        parts = split_files(path.read_text(encoding="utf-8"))
        tasks.append(Task(path.stem, parts["spec.md"], parts["hidden.rs"], parts["reference.rs"]))

    return tasks


def paths(model: str) -> tuple[Path, Path]:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model.strip("/"))
    return OUT / f"{name}.completions.jsonl", OUT / f"{name}.results.jsonl"


# --------------------------------------------------------------------------- scoring


def check(task: Task, files: dict[str, str], sample: int = 0) -> Result:
    """Compile the crate, then run the hidden tests against it."""
    from sandbox import StepResult, get_backend

    result = Result(task.name, sample, n_tests=task.n_tests)
    result.own_tests = sum(text.count("#[test]") for text in files.values())
    if "Cargo.toml" not in files or not all(is_safe_path(path) for path in files):
        result.log = "no usable crate in the answer"
        return result

    job = files | {"tests/hidden_eval.rs": task.hidden}
    commands = [
        "cargo check --lib -q",
        "cargo clippy --lib -q -- -D warnings",
        "cargo test -q --test hidden_eval --no-run",
        # Each test runs on its own, so that one abort or endless loop fails only that test.
        "for t in $(cargo test -q --test hidden_eval -- --list 2>/dev/null | sed -n "
        "'s/: test$//p'); do timeout -s KILL 20 cargo test -q --test hidden_eval -- --exact $t; done",
    ]

    def steps(results: list[StepResult]) -> Iterator[list[str] | None]:
        for command in commands:
            yield ["sh", "-c", f"{_ENV}({command}) >log 2>&1; rc=$?; head -c 6000 log; exit $rc"]
            if not results[-1].ok and "clippy" not in command:
                return

    done = get_backend().run_job(job, steps, timeout=200)
    result.compiles = done[0].ok
    result.clippy = len(done) > 1 and done[1].ok
    result.fits_api = len(done) > 2 and done[2].ok
    if len(done) > 3:
        result.passed = sum(int(n) for n in _PASSED.findall(done[3].output))

    if not result.ok:
        result.log = done[-1].output[-3000:]

    return result


def summarize(label: str, results: list[Result]) -> dict[str, object]:
    n = len(results) or 1
    return {
        "model": label,
        "n": len(results),
        "solved": sum(r.ok for r in results) / n,
        "tests_passed": sum(r.passed / r.n_tests for r in results) / n,
        "compiles": sum(r.compiles for r in results) / n,
        "fits_api": sum(r.fits_api for r in results) / n,
        "clippy_clean": sum(r.clippy for r in results) / n,
    }


def _report(label: str, results: list[Result], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for result in results:
            print(f"{result.name:14} {result.passed}/{result.n_tests} compiles={result.compiles}")
            out.write(json.dumps(asdict(result) | {"ok": result.ok}, ensure_ascii=False) + "\n")

    print(json.dumps(summarize(label, results)))


def reference(args: argparse.Namespace) -> None:
    from sandbox import parallel_map

    def one(task: Task) -> Result:
        manifest = f'[package]\nname = "{task.name}"\nversion = "0.1.0"\nedition = "2021"\n'
        return check(task, {"Cargo.toml": manifest, "src/lib.rs": task.reference})

    _report("reference", parallel_map(one, load_tasks()), paths("reference")[1])


def score(args: argparse.Namespace) -> None:
    from sandbox import parallel_map

    tasks = {task.name: task for task in load_tasks()}
    completions, results = paths(args.model)
    rows = [json.loads(line) for line in completions.open(encoding="utf-8")]
    checked = parallel_map(
        lambda row: check(tasks[row["name"]], split_files(row["answer"]), row["sample"]), rows
    )
    _report(args.model, checked, results)


# --------------------------------------------------------------------------- generation


def generate(args: argparse.Namespace) -> None:
    from agent_eval import Generator

    out_path, _ = paths(args.model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out_path.exists():
        done = {json.loads(line)["name"] for line in out_path.open(encoding="utf-8")}

    todo = [task for task in load_tasks() if task.name not in done]
    if not todo:
        return

    generator = Generator(args.model, args.ckpt, args.load_in_4bit, args.max_new_tokens)
    for start in range(0, len(todo), args.batch_size):
        batch = todo[start : start + args.batch_size]
        with out_path.open("a", encoding="utf-8", newline="\n") as out:
            for task, answer in zip(batch, generator([task.prompt for task in batch])):
                row = {"name": task.name, "sample": 0, "answer": answer}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(task.name, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tasks with hidden tests.")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("reference").set_defaults(run=reference)

    p = sub.add_parser("score")
    p.add_argument("--model", required=True)
    p.set_defaults(run=score)

    p = sub.add_parser("generate")
    p.add_argument("--model", required=True, help="model, or a name for the --ckpt results")
    p.add_argument("--ckpt", type=Path, help="training checkpoint (LoRA) to evaluate")
    p.add_argument("--load_in_4bit", action="store_true")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=4096)
    p.set_defaults(run=generate)

    args = ap.parse_args(argv)
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
