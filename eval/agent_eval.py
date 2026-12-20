"""Evaluate the model on held-out crates (data/crates/eval.jsonl): requirements -> full crate.

An answer passes when it has tests, no ``todo!()`` is left and ``cargo test`` succeeds. These
are the model's own tests, so the summary also shows how well the function signatures match
those of the original crate (Jaccard).

Generation (GPU) and scoring (sandbox) are separate steps:
    python eval/agent_eval.py generate --model Qwen/Qwen3.5-4B --load_in_4bit
    python eval/agent_eval.py generate --model round1 --ckpt <file.ckpt> --load_in_4bit
    python eval/agent_eval.py score --model Qwen/Qwen3.5-4B
Results: runs/agent_eval/coder.<model>.{completions,results}.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from agent.answer import CODER_PROMPT, STD_ONLY, has_placeholder, split_files  # noqa: E402
from hf_types import complete, load_base, load_checkpoint  # noqa: E402

OUT = ROOT / "runs" / "agent_eval"
_ENV = "export CARGO_HOME=$PWD/.cargo-home CARGO_NET_OFFLINE=true CARGO_TERM_COLOR=never;"
_THINK = re.compile(r"^.*?</think>\s*", re.S)


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model.strip("/"))


def paths(model: str) -> tuple[Path, Path]:
    base = f"coder.{_slug(model)}"  # not Path.with_suffix: "Qwen3.5-4B" contains a dot
    return OUT / f"{base}.completions.jsonl", OUT / f"{base}.results.jsonl"


def clean(text: str) -> str:
    """Drop a thinking block."""
    return _THINK.sub("", text).strip()


# --------------------------------------------------------------------------- signatures


def signatures(files: dict[str, str]) -> set[str]:
    """Non-test fn signatures (name + params + return type, whitespace-normalised)."""
    from tree_sitter import Parser

    from dataloaders.skeleton import RUST, _walk

    sigs: set[str] = set()
    for path, text in files.items():
        if not path.endswith(".rs") or path.startswith("tests/"):
            continue

        data = text.encode()
        root = Parser(RUST).parse(data).root_node
        for node, in_test in _walk(root):
            if in_test or node.type != "function_item":
                continue

            name, body = node.child_by_field_name("name"), node.child_by_field_name("body")
            if name is None or body is None:
                continue

            sig = data[name.start_byte : body.start_byte].decode("utf-8", "replace")
            sigs.add(re.sub(r"\s+", " ", sig).strip())

    return sigs


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


# --------------------------------------------------------------------------- generation


class Generator:
    def __init__(self, model: str, ckpt: Path | None, load_in_4bit: bool, max_new_tokens: int):
        from transformers import AutoTokenizer

        if ckpt is None:
            self.model = load_base(model, load_in_4bit)
        else:
            self.model, model = load_checkpoint(ckpt, load_in_4bit)

        self.tok = AutoTokenizer.from_pretrained(model)
        self.max_new_tokens = max_new_tokens

    def __call__(self, prompts: list[str]) -> list[str]:
        texts = [
            self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for prompt in prompts
        ]
        return [clean(x) for x in complete(self.model, self.tok, texts, self.max_new_tokens)]


def _crates(limit: int | None) -> list[dict]:
    """Held-out crates, minus those with a file in the CPT corpus (eval_in_cpt.json)."""
    rows = [json.loads(x) for x in (ROOT / "data/crates/eval.jsonl").open(encoding="utf-8")]
    seen = ROOT / "data/crates/eval_in_cpt.json"
    if seen.exists():
        skip = set(json.loads(seen.read_text(encoding="utf-8")))
        rows = [r for r in rows if r["name"] not in skip]

    return rows[:limit]


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()

    return {json.loads(x)["name"] for x in path.open(encoding="utf-8")}


def generate(args: argparse.Namespace) -> None:
    comp_path, _ = paths(args.model)
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done(comp_path)
    todo = [c for c in _crates(args.limit) if c["name"] not in done]
    print(f"{len(done)} done / {len(todo)} to generate", flush=True)

    if not todo:
        return

    gen = Generator(args.model, args.ckpt, args.load_in_4bit, args.max_new_tokens)
    for start in range(0, len(todo), args.batch_size):
        batch = todo[start : start + args.batch_size]
        prompts = [CODER_PROMPT.format(spec=c["spec"], libraries=STD_ONLY) for c in batch]
        for c, answer in zip(batch, gen(prompts)):
            _append(comp_path, {"name": c["name"], "crate": answer})
            print(c["name"], flush=True)


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- scoring


def _cargo(files: dict[str, str], cmd: str, timeout: int = 180) -> tuple[bool, str]:
    from sandbox import StepResult, get_backend

    def steps(results: list[StepResult]) -> Iterator[list[str] | None]:
        yield ["sh", "-c", _ENV + cmd + " >log 2>&1; rc=$?; tail -30 log; exit $rc"]

    r = get_backend().run_job(files, steps, timeout=timeout)[0]
    return r.ok, r.output


def score_one(crate: dict, comp: dict) -> dict:
    files = split_files(comp["crate"])
    row: dict = {
        "name": crate["name"],
        "todo_left": has_placeholder(files),
        "n_tests": sum(text.count("#[test]") for text in files.values()),
        "sig_match": jaccard(signatures(files), signatures(crate["skeleton"])),
        "compiles": False,
        "ok": False,
        "log": "",
    }
    if "Cargo.toml" not in files:
        return row

    row["compiles"], row["log"] = _cargo(files, "cargo check --tests -q")
    if row["compiles"] and row["n_tests"] > 0 and not row["todo_left"]:
        row["ok"], row["log"] = _cargo(files, "cargo test -q -- --test-threads=2")

    return row


def score(args: argparse.Namespace) -> None:
    from sandbox import parallel_map

    comp_path, res_path = paths(args.model)
    crates = {c["name"]: c for c in _crates(None)}
    comps = [json.loads(x) for x in comp_path.open(encoding="utf-8")]
    rows = parallel_map(lambda c: score_one(crates[c["name"]], c), comps)

    with res_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows) or 1
    summary = {
        "model": args.model,
        "n": len(rows),
        "pass_rate": sum(r["ok"] for r in rows) / n,
        "compile_rate": sum(r["compiles"] for r in rows) / n,
        "sig_match": sum(r["sig_match"] for r in rows) / n,
    }
    print(json.dumps(summary))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Whole-crate evaluation on held-out crates.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "score"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, help="model, or a name for the --ckpt results")

        if name == "generate":
            p.add_argument("--ckpt", type=Path, help="training checkpoint (LoRA) to evaluate")
            p.add_argument("--load_in_4bit", action="store_true")
            p.add_argument("--max_new_tokens", type=int, default=4096)
            p.add_argument("--batch_size", type=int, default=4)
            p.add_argument("--limit", type=int, default=None)

    args = ap.parse_args(argv)
    (generate if args.cmd == "generate" else score)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
