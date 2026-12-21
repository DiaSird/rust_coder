"""Evaluate a model served by llama.cpp (serve/llamacpp.md) on three sets, greedy, one answer.

- tasks: the 12 tasks with hidden tests (eval/tasks, written by Claude, evaluation only);
- holdout: 40 practice tasks from human-written files with their original tests, never used
  for training (data/practice/holdout.json);
- humaneval: MultiPL-E HumanEval Rust, continued as plain text without the chat template.

    python eval/server_eval.py --url http://127.0.0.1:8080 --name round1-q8
Results: runs/server_eval/<name>.json and the answers next to it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "eval"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from agent.answer import split_files  # noqa: E402
from agent.practice import HOLDOUT, TASKS, PracticeTask, check_answer  # noqa: E402
from serve.llama_client import LlamaServer  # noqa: E402

OUT = ROOT / "runs" / "server_eval"


def hidden_tests(server: LlamaServer) -> tuple[dict[str, object], list[dict[str, object]]]:
    import task_eval
    from sandbox import parallel_map

    tasks = task_eval.load_tasks()
    answers = server([task.prompt for task in tasks])
    results = parallel_map(
        lambda pair: task_eval.check(pair[0], split_files(pair[1])), list(zip(tasks, answers))
    )
    rows = [
        {"name": t.name, "answer": a, "ok": r.ok, "compiles": r.compiles, "passed": r.passed}
        for t, a, r in zip(tasks, answers, results)
    ]
    return task_eval.summarize("tasks", results), rows


def holdout(server: LlamaServer) -> tuple[dict[str, object], list[dict[str, object]]]:
    from sandbox import parallel_map

    names = set(json.loads(HOLDOUT.read_text()))
    tasks = [
        PracticeTask(**row)
        for row in map(json.loads, TASKS.open(encoding="utf-8"))
        if row["name"] in names
    ]
    answers = server([task.prompt for task in tasks])
    checks = parallel_map(
        lambda pair: check_answer(pair[0], split_files(pair[1])), list(zip(tasks, answers))
    )
    rows = [
        {"name": t.name, "answer": a, "ok": c.ok, "error": c.output[:1500]}
        for t, a, c in zip(tasks, answers, checks)
    ]
    return {"n": len(rows), "solved": sum(c.ok for c in checks) / max(len(rows), 1)}, rows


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
    args = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"model": args.name}
    sets = {
        "tasks": lambda server: hidden_tests(server),
        "holdout": lambda server: holdout(server),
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
