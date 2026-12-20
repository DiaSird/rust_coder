"""Generate answers with and without the trained LoRA weights, loading the model only once.

    python eval/compare.py --ckpt <file.ckpt> --name round1          (GPU)

The answers go where the separate evaluations expect them, under the names <name> and "base":
    python eval/task_eval.py  score --model round1
    python eval/agent_eval.py score --model round1
    python eval/eval_multiple.py score --completions runs/multiple/round1.completions.jsonl
Problems that already have an answer are skipped, so an interrupted run can continue and "base"
is generated only once.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "eval"):
    sys.path.insert(0, str(folder))

import agent_eval  # noqa: E402
import task_eval  # noqa: E402
from agent.answer import CODER_PROMPT, STD_ONLY  # noqa: E402
from agent_eval import Generator  # noqa: E402
from eval_multiple import load_problems, truncate  # noqa: E402
from hf_types import complete  # noqa: E402

Row = dict[str, object]
Answer = Callable[[list[str]], list[str]]


def run(path: Path, prompts: dict[str, str], batch: int, answer: Answer, row: Callable) -> None:
    """Answer the prompts that are not in the file yet. Similar lengths share a batch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if path.exists():
        done = {json.loads(line)["name"] for line in path.open(encoding="utf-8")}

    todo = sorted((n for n in prompts if n not in done), key=lambda n: len(prompts[n]))
    start = time.time()
    for at in range(0, len(todo), batch):
        names = todo[at : at + batch]
        answers = answer([prompts[name] for name in names])
        with path.open("a", encoding="utf-8", newline="\n") as out:
            for name, text in zip(names, answers):
                out.write(json.dumps(row(name, text), ensure_ascii=False) + "\n")

        minutes = (time.time() - start) / 60
        print(f"{path.name}: {at + len(names)}/{len(todo)} in {minutes:.1f} min", flush=True)


def stages(generator: Generator, name: str, batch: int, crates: int) -> list[Callable[[], None]]:
    """The three benchmarks of one model, in the order they are run."""
    tasks = {task.name: task.prompt for task in task_eval.load_tasks()}

    def hidden_tests() -> None:
        run(
            task_eval.paths(name)[0],
            tasks,
            batch,
            generator,
            lambda task, text: {"name": task, "sample": 0, "answer": text},
        )

    problems = {p["name"]: p for p in load_problems("humaneval", None)}

    def continue_code(prompts: list[str]) -> list[str]:
        stops = sorted({token for p in problems.values() for token in p["stop_tokens"]})
        return complete(
            generator.model,
            generator.tok,
            prompts,
            512,
            stop_strings=stops,
            tokenizer=generator.tok,
        )

    def problem_row(problem: str, text: str) -> Row:
        p = problems[problem]
        stops = p["stop_tokens"]
        kept = {key: p[key] for key in ("name", "prompt", "tests", "stop_tokens")}
        return kept | {"completions": [truncate(text, stops)], "model": name, "temperature": 0.0}

    def humaneval() -> None:
        run(
            ROOT / "runs" / "multiple" / f"{name}.completions.jsonl",
            {n: p["prompt"] for n, p in problems.items()},
            batch * 2,  # short answers
            continue_code,
            problem_row,
        )

    specs = {
        crate["name"]: CODER_PROMPT.format(spec=crate["spec"], libraries=STD_ONLY)
        for crate in agent_eval._crates(crates)
    }

    def unseen_crates() -> None:
        run(
            agent_eval.paths(name)[0],
            specs,
            batch,
            generator,
            lambda crate, text: {"name": crate, "crate": text},
        )

    return [hidden_tests, humaneval, unseen_crates]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Answers before and after training.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--name", required=True, help="name of the trained model in the results")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--crates", type=int, default=10, help="number of unseen crates")
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    args = ap.parse_args(argv)

    from peft import PeftModel

    generator = Generator(args.name, args.ckpt, True, args.max_new_tokens)
    peft = cast(PeftModel, generator.model)
    trained = stages(generator, args.name, args.batch_size, args.crates)
    base = stages(generator, "base", args.batch_size, args.crates)
    # Both models per benchmark, so that a cut-short run still gives a fair comparison.
    for after, before in zip(trained, base):
        after()
        with peft.disable_adapter():
            before()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
