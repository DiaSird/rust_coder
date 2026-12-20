"""
Evaluation with MultiPL-E (the Rust version of HumanEval / MBPP)

Generation (GPU, network) and scoring (sandbox without network) are separate steps.

  # 1) Generate (GPU; needs torch / transformers / datasets)
  python eval/eval_multiple.py generate --model Qwen/Qwen3.5-4B --load_in_4bit --dataset humaneval \
      --n 1 --temperature 0 --out runs/qwen35/humaneval.completions.jsonl

  # 2) Score (needs only the standard library and Docker)
  python eval/eval_multiple.py score --completions runs/qwen35/humaneval.completions.jsonl

  # 1 and 2 together
  python eval/eval_multiple.py run --model M --dataset humaneval --out runs/m/humaneval.completions.jsonl

How MultiPL-E works:
  The model continues the prompt (doc comment + function signature); no chat template is used.
  The answer is cut at the first stop token ("\\n}"). Prompt + answer + tests (which close the
  function with "}" and assert in fn main) form one program. It passes when it compiles and exits with 0.
  pass@k is the unbiased estimate from n answers (Chen et al. 2021). Usual setting: n=20, temperature=0.2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from math import comb
from pathlib import Path

from hf_types import complete, load_base, load_checkpoint

HF_DATASET = "nuprl/MultiPL-E"
CONFIGS = {"humaneval": "humaneval-rs", "mbpp": "mbpp-rs"}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def truncate(completion: str, stop_tokens) -> str:
    """Cut the text before the first stop token."""
    cut = len(completion)
    for s in stop_tokens:
        i = completion.find(s)
        if i != -1:
            cut = min(cut, i)

    return completion[:cut]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of pass@k when c of n answers pass."""
    if n - c < k:
        return 1.0

    return 1.0 - comb(n - c, k) / comb(n, k)


def read_jsonl(path):
    if not os.path.exists(path):
        return []

    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Generation (GPU)
# ---------------------------------------------------------------------------
def load_problems(dataset: str, limit: int | None):
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, CONFIGS[dataset], split="test")
    probs = [dict(r) for r in ds]
    return probs[:limit] if limit else probs


def generate(args):
    import torch
    from transformers import AutoTokenizer

    probs = load_problems(args.dataset, args.limit)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = {r["name"] for r in read_jsonl(args.out)}
    todo = [p for p in probs if p["name"] not in done]
    print(f"{len(done)} generated / {len(todo)} to go", flush=True)

    if not todo:
        return

    name = args.model
    if args.ckpt:
        generator, name = load_checkpoint(args.ckpt, args.load_in_4bit)
    else:
        generator = load_base(name, args.load_in_4bit, args.trust_remote_code)

    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=args.trust_remote_code)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    greedy = args.temperature <= 0

    if greedy and args.n == 1:  # several problems in one batch
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            stops = sorted({token for p in batch for token in p["stop_tokens"]})
            prompts = [p["prompt"] for p in batch]
            texts = complete(
                generator, tok, prompts, args.max_new_tokens, stop_strings=stops, tokenizer=tok
            )
            for p, text in zip(batch, texts):
                _write(args, p, [truncate(text, p["stop_tokens"])])

            print(f"[gen {start + len(batch)}/{len(todo)}]", flush=True)

        return

    for i, p in enumerate(todo):
        ids = tok(p["prompt"], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        comps = []
        while len(comps) < args.n:
            bs = min(args.batch_size, args.n - len(comps))
            kw = (
                dict(do_sample=False)
                if greedy
                else dict(do_sample=True, temperature=args.temperature, top_p=0.95)
            )
            with torch.no_grad():
                out = generator.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    num_return_sequences=bs,
                    max_new_tokens=args.max_new_tokens,
                    stop_strings=list(p["stop_tokens"]),
                    tokenizer=tok,
                    pad_token_id=pad,
                    use_cache=True,
                    **kw,
                )

            for o in out:
                text = tok.decode(o[ids.shape[1] :], skip_special_tokens=True)
                comps.append(truncate(text, p["stop_tokens"]))

            if greedy:  # all greedy answers are equal, one is enough
                comps = comps * args.n

        _write(args, p, comps[: args.n])
        print(f"[gen {i+1}/{len(todo)}] {p['name']}", flush=True)


def _write(args, problem, completions):
    append_jsonl(
        args.out,
        {
            "name": problem["name"],
            "prompt": problem["prompt"],
            "tests": problem["tests"],
            "stop_tokens": problem["stop_tokens"],
            "completions": completions,
            "model": args.model,
            "temperature": args.temperature,
        },
    )


# ---------------------------------------------------------------------------
# Scoring (sandbox)
# ---------------------------------------------------------------------------
def score(args):
    from rust_verifier import verify_program
    from sandbox import parallel_map

    rows = read_jsonl(args.completions)
    if not rows:
        sys.exit(f"no generated answers: {args.completions}")

    out_path = args.results or args.completions.replace(".completions.jsonl", "") + ".results.jsonl"
    done = {r["name"]: r for r in read_jsonl(out_path)}

    jobs = [
        (r["name"], j, r["prompt"] + c + r["tests"])
        for r in rows
        if r["name"] not in done
        for j, c in enumerate(r["completions"])
    ]
    print(f"scoring {len(jobs)} answers ({len(done)} problems already scored)", flush=True)

    def one(job):
        name, j, program = job
        status, log = verify_program(program, timeout=args.timeout)
        return name, j, status, log

    # Write after every problem, so that an interrupted run can continue
    by_name = {r["name"]: r for r in rows}
    for r in rows:
        if r["name"] in done:
            continue

        mine = [jb for jb in jobs if jb[0] == r["name"]]
        res = parallel_map(one, mine)
        row = {
            "name": r["name"],
            "statuses": [s for _, _, s, _ in res],
            "logs": [l[-1000:] for _, _, s, l in res],
        }
        append_jsonl(out_path, row)
        done[r["name"]] = row
        print(
            f"[score {len(done)}/{len(rows)}] {r['name']}: {row['statuses'].count('OK')}/{len(res)}",
            flush=True,
        )

    summarize([done[n] for n in by_name], args.completions)


def summarize(results, label):
    n_min = min(len(r["statuses"]) for r in results)
    ks = [k for k in (1, 10, 100) if k <= n_min]
    print(f"\n== {label}  ({len(results)} problems, n={n_min}) ==")

    for k in ks:
        v = sum(pass_at_k(len(r["statuses"]), r["statuses"].count("OK"), k) for r in results) / len(
            results
        )
        print(f"pass@{k} = {v:.4f}")

    counts = {}
    for r in results:
        for s in r["statuses"]:
            counts[s] = counts.get(s, 0) + 1

    print("details: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def gen_args(p):
        p.add_argument("--model", required=True)
        p.add_argument("--dataset", choices=list(CONFIGS), default="humaneval")
        p.add_argument("--n", type=int, default=1, help="answers per problem")
        p.add_argument("--temperature", type=float, default=0.0, help="0 is greedy")
        p.add_argument(
            "--batch_size",
            type=int,
            default=8,
            help="answers per generate call (depends on the VRAM)",
        )
        p.add_argument("--ckpt", type=Path, help="training checkpoint (LoRA) to evaluate")
        p.add_argument("--load_in_4bit", action="store_true", help="load in bitsandbytes NF4")
        p.add_argument(
            "--trust_remote_code",
            action="store_true",
            help="allow code shipped with the model (only inside the container)",
        )
        p.add_argument("--max_new_tokens", type=int, default=512)
        p.add_argument(
            "--limit", type=int, default=None, help="only the first N problems (for a test)"
        )
        p.add_argument("--out", required=True, help="*.completions.jsonl")

    def score_args(p):
        p.add_argument(
            "--results", default=None, help="default: <name of completions>.results.jsonl"
        )
        p.add_argument(
            "--timeout", type=int, default=30, help="seconds for compiling and for running"
        )

    g = sub.add_parser("generate")
    gen_args(g)
    s = sub.add_parser("score")
    s.add_argument("--completions", required=True)
    score_args(s)
    r = sub.add_parser("run")
    gen_args(r)
    score_args(r)
    a = ap.parse_args()

    if a.cmd in ("generate", "run"):
        generate(a)

    if a.cmd in ("score", "run"):
        if a.cmd == "run":
            a.completions = a.out

        score(a)


if __name__ == "__main__":
    main()
