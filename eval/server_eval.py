"""Evaluate a model served by llama.cpp (serve/llamacpp.md) on three sets, greedy, one answer.

- tasks: the 12 tasks with hidden tests (eval/tasks, written by Claude, evaluation only);
- holdout: 40 practice tasks from human-written files with their original tests, never used
  for training (data/practice/holdout.json);
- humaneval: MultiPL-E HumanEval Rust, continued as plain text without the chat template.

    python eval/server_eval.py --url http://127.0.0.1:8080 --name round1-q8
    python eval/server_eval.py --name round2-fix4 --fixes 4 --sets tasks holdout

With --fixes N, a failing answer is sent back with its compiler and test output up to N
times, as the agent does. The result shows both the first answer and the fixed one.
Results: runs/server_eval/<name>.json and the answers next to it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "eval"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from agent.answer import split_files  # noqa: E402
from agent.practice import HOLDOUT, TASKS, PracticeTask, check_answer, fix_messages  # noqa: E402
from agent.edits import apply_fix  # noqa: E402
from agent.run import Checker, check_files, check_in_sandbox, with_problems  # noqa: E402
from serve.llama_client import LlamaServer  # noqa: E402

OUT = ROOT / "runs" / "server_eval"


@dataclass
class Solution:
    first: dict[str, str]  # files of the first answer
    final: dict[str, str]  # files after the fixes
    fixes: int  # fix requests sent


def solve(
    server: LlamaServer, prompt: str, max_fixes: int, checker: Checker = check_in_sandbox
) -> Solution:
    """Answer, then fix like the agent (agent/run.py): the model sees only its own compiler
    and test output, never the hidden or original tests that score the result."""
    first = split_files(server.chat([{"role": "user", "content": prompt}]))
    files, fixes, problems = dict(first), 0, []
    while fixes < max_fixes:
        check = with_problems(check_files(files, checker), problems)
        if check.ok:
            break

        fixes += 1
        files, problems = apply_fix(files, server.chat(fix_messages(prompt, files, check)))

    return Solution(first, files, fixes)


def solve_all(server: LlamaServer, prompts: list[str], max_fixes: int) -> list[Solution]:
    with ThreadPoolExecutor(server.parallel) as pool:
        return list(pool.map(lambda prompt: solve(server, prompt, max_fixes), prompts))


def hidden_tests(server: LlamaServer, max_fixes: int) -> tuple[dict[str, object], list[dict]]:
    import task_eval
    from sandbox import parallel_map

    tasks = task_eval.load_tasks()
    solutions = solve_all(server, [task.prompt for task in tasks], max_fixes)
    pairs = list(zip(tasks, solutions))
    final = parallel_map(lambda pair: task_eval.check(pair[0], pair[1].final), pairs)
    first = parallel_map(lambda pair: task_eval.check(pair[0], pair[1].first), pairs)
    rows = [
        {
            "name": t.name,
            "ok": r.ok,
            "first_ok": f.ok,
            "compiles": r.compiles,
            "first_compiles": f.compiles,
            "passed": r.passed,
            "fixes": sol.fixes,
            "files": sol.final,
            "log": r.log,
        }
        for t, sol, r, f in zip(tasks, solutions, final, first)
    ]
    summary = task_eval.summarize("tasks", final) | {
        "first_solved": sum(f.ok for f in first) / len(first),
        "first_compiles": sum(f.compiles for f in first) / len(first),
    }
    return summary, rows


def holdout(server: LlamaServer, max_fixes: int) -> tuple[dict[str, object], list[dict]]:
    from sandbox import parallel_map

    names = set(json.loads(HOLDOUT.read_text()))
    tasks = [
        PracticeTask(**row)
        for row in map(json.loads, TASKS.open(encoding="utf-8"))
        if row["name"] in names
    ]
    solutions = solve_all(server, [task.prompt for task in tasks], max_fixes)
    pairs = list(zip(tasks, solutions))
    final = parallel_map(lambda pair: check_answer(pair[0], pair[1].final), pairs)
    first = parallel_map(lambda pair: check_answer(pair[0], pair[1].first), pairs)
    rows = [
        {
            "name": t.name,
            "ok": c.ok,
            "first_ok": f.ok,
            "fixes": sol.fixes,
            "files": sol.final,
            "error": c.output[:1500],
        }
        for t, sol, c, f in zip(tasks, solutions, final, first)
    ]
    n = max(len(rows), 1)
    summary = {
        "n": len(rows),
        "solved": sum(c.ok for c in final) / n,
        "first_solved": sum(f.ok for f in first) / n,
    }
    return summary, rows


def humaneval(server: LlamaServer, parallel: int) -> tuple[dict[str, object], list[dict]]:
    from eval_multiple import load_problems, truncate
    from rust_verifier import verify_program
    from sandbox import parallel_map

    problems = load_problems("humaneval", None)

    def complete(problem: dict) -> str:
        body = {
            "prompt": problem["prompt"],
            "max_tokens": 512,
            "temperature": 0.0,
            "stop": list(problem["stop_tokens"]),
        }
        request = urllib.request.Request(
            f"{server.url}/v1/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            text = json.loads(response.read())["choices"][0]["text"]

        return truncate(text, problem["stop_tokens"])

    with ThreadPoolExecutor(parallel) as pool:
        answers = list(pool.map(complete, problems))

    statuses = parallel_map(
        lambda pair: verify_program(pair[0]["prompt"] + pair[1] + pair[0]["tests"])[0],
        list(zip(problems, answers)),
    )
    rows = [
        {"name": p["name"], "completion": a, "status": s}
        for p, a, s in zip(problems, answers, statuses)
    ]
    ok = sum(status == "OK" for status in statuses)
    return {"n": len(rows), "pass@1": ok / len(rows)}, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a model served by llama.cpp.")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--name", required=True)
    ap.add_argument("--parallel", type=int, default=6, help="slots of the server")
    ap.add_argument("--sets", nargs="*", default=["tasks", "holdout", "humaneval"])
    ap.add_argument(
        "--fixes", type=int, default=0, help="fix rounds after the first answer (agent: 4)"
    )
    args = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"model": args.name}
    sets = {
        "tasks": lambda server: hidden_tests(server, args.fixes),
        "holdout": lambda server: holdout(server, args.fixes),
        "humaneval": lambda server: humaneval(server, args.parallel),
    }
    for name, run in sets.items():
        if name not in args.sets:
            continue

        server = LlamaServer(args.url, 4096, parallel=args.parallel)
        start = time.time()
        result, rows = run(server)
        summary[name] = result | {"minutes": round((time.time() - start) / 60, 1)}
        with (OUT / f"{args.name}.{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(json.dumps({name: summary[name]}), flush=True)

    path = OUT / f"{args.name}.json"
    if path.exists():  # keep the sets that were not run this time
        summary = json.loads(path.read_text(encoding="utf-8")) | summary

    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
