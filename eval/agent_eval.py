"""Evaluate the designer / implementer roles on held-out crates (data/crates/eval.jsonl).

Roles:
- designer: spec -> skeleton crate. Scored on ``cargo check --tests`` passing, having
  tests, and signature match with the original crate (Jaccard over non-test fn signatures).
- implementer: the original skeleton -> filled crate. Scored on ``cargo test`` passing
  with no ``todo!()`` left.
- pipeline: designer output fed to the implementer (the agent's from-scratch path).
  Scored like the implementer, on the designer's own tests.

Generation (GPU) and scoring (sandbox) are separate steps:
    python eval/agent_eval.py generate --role designer --model Qwen/Qwen3.5-4B --load_in_4bit
    python eval/agent_eval.py generate --role implementer --model outputs/export/sft
    python eval/agent_eval.py generate --role pipeline --model Qwen/Qwen3.5-4B \
        --implementer_model outputs/export/sft --load_in_4bit
    python eval/agent_eval.py score --role designer --model Qwen/Qwen3.5-4B
Results: runs/agent_eval/<role>.<model>.{completions,results}.jsonl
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

from dataloaders.crates import (  # noqa: E402
    DESIGNER_PROMPT,
    IMPLEMENTER_PROMPT,
    join_files,
    split_files,
)
from hf_types import as_generating  # noqa: E402

OUT = ROOT / "runs" / "agent_eval"
_ENV = "export CARGO_HOME=$PWD/.cargo-home CARGO_NET_OFFLINE=true CARGO_TERM_COLOR=never;"
_THINK = re.compile(r"^.*?</think>\s*", re.S)


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model.strip("/"))


def paths(role: str, model: str) -> tuple[Path, Path]:
    base = f"{role}.{_slug(model)}"  # not Path.with_suffix: "Qwen3.5-4B" contains a dot
    return OUT / f"{base}.completions.jsonl", OUT / f"{base}.results.jsonl"


def clean(text: str) -> str:
    """Drop a thinking block and code fences around the multi-file answer."""
    text = _THINK.sub("", text)
    return re.sub(r"^```[a-z]*\n|\n```\s*$", "", text.strip(), flags=re.M)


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
    def __init__(self, model: str, load_in_4bit: bool, max_new_tokens: int):
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        quant = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            if load_in_4bit
            else None
        )
        model_ = AutoModelForCausalLM.from_pretrained(
            model,
            dtype=torch.bfloat16,
            quantization_config=quant,
            use_kernels=False,  # hub kernels break with this triton build
            device_map="cuda",
        )
        model_.eval()
        self.model = as_generating(model_)
        self.max_new_tokens = max_new_tokens

    def __call__(self, prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

        with self.torch.no_grad():
            out = self.model.generate(
                ids,
                attention_mask=self.torch.ones_like(ids),
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=pad,
            )

        return clean(self.tok.decode(out[0][ids.shape[1] :], skip_special_tokens=True))

    def close(self) -> None:
        del self.model
        self.torch.cuda.empty_cache()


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
    comp_path, _ = paths(args.role, args.model)
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done(comp_path)
    todo = [c for c in _crates(args.limit) if c["name"] not in done]
    print(f"{len(done)} done / {len(todo)} to generate", flush=True)

    if not todo:
        return

    gen = Generator(args.model, args.load_in_4bit, args.max_new_tokens)
    designs: dict[str, str] = {}
    for c in todo:
        if args.role == "implementer":
            out = {
                "implementation": gen(IMPLEMENTER_PROMPT.format(skeleton=join_files(c["skeleton"])))
            }
        else:
            out = {"design": gen(DESIGNER_PROMPT.format(spec=c["spec"]))}

        if args.role == "pipeline":
            designs[c["name"]] = out["design"]
        else:
            _append(comp_path, {"name": c["name"], **out})

        print(f"[{args.role}] {c['name']}", flush=True)

    if args.role == "pipeline":  # second model: implement every design
        gen.close()
        impl = Generator(
            args.implementer_model or args.model, args.load_in_4bit, args.max_new_tokens
        )
        for name, design in designs.items():
            text = impl(IMPLEMENTER_PROMPT.format(skeleton=design))
            _append(comp_path, {"name": name, "design": design, "implementation": text})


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


def score_one(role: str, crate: dict, comp: dict) -> dict:
    row: dict = {"name": crate["name"]}
    if role == "designer":
        files = split_files(comp["design"])
        row["has_cargo_toml"] = "Cargo.toml" in files
        row["n_tests"] = sum(t.count("#[test]") for t in files.values())
        row["sig_match"] = jaccard(signatures(files), signatures(crate["skeleton"]))
        row["compiles"], row["log"] = (
            _cargo(files, "cargo check --tests -q") if row["has_cargo_toml"] else (False, "")
        )
        row["ok"] = row["compiles"] and row["n_tests"] > 0

        return row

    base = crate["skeleton"] if role == "implementer" else split_files(comp["design"])
    files = base | split_files(comp["implementation"])
    src = "".join(t for p, t in files.items() if p.startswith("src/"))
    row["todo_left"] = "todo!()" in src
    row["n_tests"] = sum(t.count("#[test]") for t in files.values())

    if "Cargo.toml" not in files or row["todo_left"] or row["n_tests"] == 0:
        row["ok"], row["log"] = False, ""
        return row

    row["ok"], row["log"] = _cargo(files, "cargo test -q -- --test-threads=2")
    return row


def score(args: argparse.Namespace) -> None:
    from sandbox import parallel_map

    comp_path, res_path = paths(args.role, args.model)
    crates = {c["name"]: c for c in _crates(None)}
    comps = [json.loads(x) for x in comp_path.open(encoding="utf-8")]
    rows = parallel_map(lambda c: score_one(args.role, crates[c["name"]], c), comps)

    with res_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows) or 1
    summary = {"role": args.role, "model": args.model, "n": len(rows)}
    summary["pass_rate"] = sum(r["ok"] for r in rows) / n

    if args.role == "designer":
        summary["compile_rate"] = sum(r["compiles"] for r in rows) / n
        summary["sig_match"] = sum(r["sig_match"] for r in rows) / n

    print(json.dumps(summary))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Designer / implementer evaluation on held-out crates."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "score"):
        p = sub.add_parser(name)
        p.add_argument("--role", choices=["designer", "implementer", "pipeline"], required=True)
        p.add_argument("--model", required=True)

        if name == "generate":
            p.add_argument("--implementer_model", default=None)
            p.add_argument("--load_in_4bit", action="store_true")
            p.add_argument("--max_new_tokens", type=int, default=4096)
            p.add_argument("--limit", type=int, default=None)

    args = ap.parse_args(argv)
    (generate if args.cmd == "generate" else score)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
