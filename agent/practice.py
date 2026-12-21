"""Let the model solve practice tasks and keep its answers that pass, as training data.

The tasks come from human-written Rust files with unit tests (data/skeleton/skeleton.jsonl):
the model gets the requirements and the declarations, and its answer must pass the original
tests. A failed answer is sent back once with the compiler output. Two kinds of training
pairs result, both in the form the agent uses (agent/run.py):

- requirements -> answer, when the first answer passes;
- requirements, wrong files and error -> fix, when the fix passes.

Evaluation material never becomes a task: files that share code with the held-out crates are
left out, and eval/tasks and HumanEval are separate sources.

    python -m agent.practice build                                  (host)
    python -m agent.practice solve --ckpt <file.ckpt> --hours 3     (GPU container)
    python -m agent.practice to_sft --out data/round2/train.jsonl   (host)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "eval"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from agent.answer import (  # noqa: E402
    CODER_PROMPT,
    FIX_PROMPT,
    STD_ONLY,
    join_files,
    split_files,
)
from agent.edits import apply_fix  # noqa: E402
from agent.run import MAX_OUTPUT, Check, Message, check_files, check_in_sandbox  # noqa: E402

TASKS = ROOT / "data" / "practice" / "tasks.jsonl"
SOLVED = ROOT / "data" / "practice" / "answers.jsonl"
# Tasks kept for evaluation (eval/server_eval.py): never solved for training.
HOLDOUT = ROOT / "data" / "practice" / "holdout.json"
HIDDEN = "original_tests"  # name of the module with the original tests


@dataclass(frozen=True)
class PracticeTask:
    name: str
    prompt: str
    tests: str  # the original test module, renamed to HIDDEN
    size: int  # characters of the original solution without its tests


# --------------------------------------------------------------------------- build


def split_tests(solution: str) -> tuple[str, str] | None:
    """(code without the test module, test module). None unless there is exactly one."""
    from tree_sitter import Parser

    from dataloaders.skeleton import RUST, _is_test_module

    data = solution.encode()
    root = Parser(RUST).parse(data).root_node
    modules = [n for n in root.named_children if n.type == "mod_item" and _is_test_module(n)]
    if len(modules) != 1:
        return None

    module = modules[0]
    name = module.child_by_field_name("name")
    if name is None or name.text is None:
        return None

    code = (data[: module.start_byte] + data[module.end_byte :]).decode()
    code = re.sub(r"#\[cfg\(test\)\]\s*\Z", "", code.rstrip())
    tests = (
        data[module.start_byte : name.start_byte]
        + HIDDEN.encode()
        + data[name.end_byte : module.end_byte]
    ).decode()
    return code, f"#[cfg(test)]\n{tests}\n"


def declarations(code: str, tests: str) -> str:
    """The items the tests may use: function bodies removed, private helpers left out."""
    from tree_sitter import Node, Parser

    from dataloaders.skeleton import RUST

    data = code.encode()
    root = Parser(RUST).parse(data).root_node
    cuts: list[tuple[int, int, bytes]] = []

    def is_used(node: Node) -> bool:
        if any(child.type == "visibility_modifier" for child in node.children):
            return True

        name = node.child_by_field_name("name")
        text = name.text.decode() if name is not None and name.text is not None else ""
        return bool(text) and re.search(rf"\b{re.escape(text)}\b", tests) is not None

    def with_attributes(node: Node) -> int:
        """Start of the item including its comments and attributes."""
        start = node
        while (
            start.prev_named_sibling is not None
            and start.prev_named_sibling.type in {"line_comment", "attribute_item"}
            and not (start.prev_named_sibling.text or b"").startswith(b"//!")
        ):
            start = start.prev_named_sibling

        return start.start_byte

    def visit(node: Node, required: bool) -> None:
        for child in node.named_children:
            if child.type == "function_item":
                body = child.child_by_field_name("body")
                if not required and not is_used(child):
                    cuts.append((with_attributes(child), child.end_byte, b""))
                elif body is not None:
                    cuts.append((body.start_byte, body.end_byte, b";"))
            elif child.type in {"impl_item", "trait_item"}:
                inner = child.child_by_field_name("body")
                if inner is not None:
                    is_trait = child.type == "trait_item"
                    visit(inner, is_trait or child.child_by_field_name("trait") is not None)
            elif child.type == "mod_item":
                inner = child.child_by_field_name("body")
                if inner is not None:
                    visit(inner, False)

    visit(root, False)
    out, last = bytearray(), 0
    for start, end, text in sorted(cuts):
        if start < last:
            continue

        out += data[last:start].rstrip() if text == b";" else data[last:start]
        out += text
        last = end

    out += data[last:]
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", out.decode()).strip()


def make_task(row: dict[str, str]) -> PracticeTask | None:
    parts = split_tests(row["solution"])
    if parts is None:
        return None

    code, tests = parts
    api = declarations(code, tests)
    spec = (
        f"{row['spec']}\n\nCrate name: `module`. Put everything into `src/lib.rs`. "
        f"The tests use the items below, shown without their bodies. Write them in full with these exact signatures:\n\n```rust\n{api}\n```"
    )
    prompt = CODER_PROMPT.format(spec=spec, libraries=STD_ONLY)
    return PracticeTask(row["hexsha"], prompt, tests, len(code))


def _functions(text: str) -> set[str]:
    """Longer code lines, to find files that share code."""
    return {line.strip() for line in text.splitlines() if len(line.strip()) >= 40}


def build(args: argparse.Namespace) -> None:
    held_out: set[str] = set()
    for line in (ROOT / "data/crates/eval.jsonl").open(encoding="utf-8"):
        for path, text in json.loads(line)["solution"].items():
            if path.endswith(".rs"):
                held_out |= _functions(text)

    rows = [json.loads(line) for line in args.source.open(encoding="utf-8")]
    tasks: list[PracticeTask] = []
    shared = 0
    for row in rows:
        lines = _functions(row["solution"])
        if len(lines & held_out) > 0.2 * max(len(lines), 1):
            shared += 1
            continue

        task = make_task(row)
        if task is not None and task.size <= args.max_size:
            tasks.append(task)

    # The original solution must pass, or the task cannot be solved.
    from sandbox import parallel_map

    originals = {row["hexsha"]: row["solution"] for row in rows}

    def is_solvable(task: PracticeTask) -> bool:
        parts = split_tests(originals[task.name])
        return parts is not None and check_answer(task, _crate(parts[0] + OWN_TEST)).ok

    kept = [t for t, ok in zip(tasks, parallel_map(is_solvable, tasks)) if ok]
    TASKS.parent.mkdir(parents=True, exist_ok=True)
    with TASKS.open("w", encoding="utf-8", newline="\n") as out:
        for task in kept:
            out.write(json.dumps(task.__dict__, ensure_ascii=False) + "\n")

    print(f"{len(kept)} tasks of {len(rows)} files ({shared} share code with held-out crates)")


OWN_TEST = "\n#[cfg(test)]\nmod own { #[test] fn works() {} }\n"


def _crate(code: str) -> dict[str, str]:
    manifest = '[package]\nname = "module"\nversion = "0.1.0"\nedition = "2021"\n'
    return {"Cargo.toml": manifest, "src/lib.rs": code}


# --------------------------------------------------------------------------- solve


def holdout() -> set[str]:
    return set(json.loads(HOLDOUT.read_text())) if HOLDOUT.exists() else set()


def check_answer(task: PracticeTask, files: dict[str, str]) -> Check:
    """The model's own tests and the original tests must pass."""

    def run(files: dict[str, str]) -> Check:
        source = files.get("src/lib.rs")
        if source is None:
            return Check("check files", False, "src/lib.rs is missing")

        return check_in_sandbox(files | {"src/lib.rs": f"{source}\n{task.tests}"})

    return check_files(files, run)


def fix_messages(prompt: str, files: dict[str, str], check: Check) -> list[Message]:
    """The same conversation as in agent/run.py."""
    request = FIX_PROMPT.format(command=check.command, output=check.output[:MAX_OUTPUT])
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": join_files(files) or "(no files)"},
        {"role": "user", "content": request},
    ]


def _server_answers(args: argparse.Namespace) -> Callable[[list[list[Message]]], list[str]]:
    """Answers from a llama.cpp server (serve/llamacpp.md); much faster than transformers."""
    from serve.llama_client import LlamaServer

    server = LlamaServer(args.url, args.max_new_tokens, parallel=args.batch_size)
    return lambda conversations: server.chat_all(conversations, args.temperature)


def _local_answers(
    ckpt: Path, max_new_tokens: int, args: argparse.Namespace
) -> Callable[[list[list[Message]]], list[str]]:
    """Answers from the checkpoint loaded with transformers (4-bit) on this GPU."""
    from agent_eval import Generator, clean
    from hf_types import complete

    generator = Generator("practice", ckpt, True, max_new_tokens)

    def answer(conversations: list[list[Message]]) -> list[str]:
        prompts = [
            generator.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for messages in conversations
        ]
        texts = complete(
            generator.model,
            generator.tok,
            [str(prompt) for prompt in prompts],
            max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=0.95,
        )
        return [clean(text) for text in texts]

    return answer


def solve(args: argparse.Namespace) -> None:
    from sandbox import parallel_map

    tasks = [PracticeTask(**json.loads(line)) for line in TASKS.open(encoding="utf-8")]
    done: set[str] = set()
    if SOLVED.exists():
        done = {json.loads(line)["name"] for line in SOLVED.open(encoding="utf-8")}

    tasks = [task for task in tasks if task.name not in done | holdout()]
    # Smallest first: short answers are the ones the model finishes, and a batch waits for
    # its longest answer.
    tasks.sort(key=lambda task: task.size)
    batches = [tasks[i : i + args.batch_size] for i in range(0, len(tasks), args.batch_size)]

    answer = (
        _server_answers(args) if args.url else _local_answers(args.ckpt, args.max_new_tokens, args)
    )

    start = time.time()
    solved = fixed = seen = 0
    for batch in batches:
        if time.time() - start > args.hours * 3600:
            break

        first = answer([[{"role": "user", "content": task.prompt}] for task in batch])
        files = [split_files(text) for text in first]
        checks = parallel_map(lambda pair: check_answer(*pair), zip(batch, files))
        rows: list[dict[str, object]] = [
            {"name": task.name, "answer": text, "ok": check.ok, "error": check.output[:1000]}
            for task, text, check in zip(batch, first, checks)
        ]

        failed = [i for i, check in enumerate(checks) if not check.ok and files[i]]
        if failed:
            talks = [fix_messages(batch[i].prompt, files[i], checks[i]) for i in failed]
            fixes = answer(talks)
            merged = [apply_fix(files[i], text)[0] for i, text in zip(failed, fixes)]
            results = parallel_map(
                lambda pair: check_answer(*pair), zip([batch[i] for i in failed], merged)
            )
            for i, talk, text, check in zip(failed, talks, fixes, results):
                rows[i] |= {"fix_context": talk[1:], "fix": text, "fix_ok": check.ok}
                fixed += check.ok

        with SOLVED.open("a", encoding="utf-8", newline="\n") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")

        seen += len(batch)
        solved += sum(check.ok for check in checks)
        minutes = (time.time() - start) / 60
        print(f"{seen} tasks: {solved} solved, {fixed} fixed, {minutes:.1f} min", flush=True)


# --------------------------------------------------------------------------- training data


def to_sft(args: argparse.Namespace) -> None:
    """Passing answers plus a share of the human-written pairs of round 1."""
    prompts = {}
    for line in TASKS.open(encoding="utf-8"):
        task = json.loads(line)
        prompts[task["name"]] = task["prompt"]

    pairs: list[dict[str, str]] = []
    kept_out = holdout()
    for line in SOLVED.open(encoding="utf-8"):
        row = json.loads(line)
        if row["name"] in kept_out:
            continue

        prompt = prompts[row["name"]]
        if row["ok"]:
            pairs.append({"instruction": prompt, "context": "", "response": row["answer"]})
        elif row.get("fix_ok"):
            pairs.append({"instruction": prompt} | as_edit_fix(row["fix_context"], row["fix"]))

    own = len(pairs)
    human = [json.loads(line) for path in args.human for line in path.open(encoding="utf-8")]
    # Short answers only: round 1 learned to write too much (docs/round1_report.md).
    human = [row for row in human if len(row["response"]) <= args.max_human_chars]
    random.Random(0).shuffle(human)
    pairs += [row | {"context": ""} for row in human[: args.n_human]]
    for path in args.extra:  # e.g. fix and edit pairs (dataloaders/fix_data.py)
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            pairs.append({key: row[key] for key in ("instruction", "context", "response")})

    random.Random(1).shuffle(pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as out:
        for pair in pairs:
            out.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(
        f"{own} own answers, {args.n_human} human-written pairs, {len(pairs)} in all -> {args.out}"
    )


def as_edit_fix(context: list[Message], fix: str) -> dict[str, str]:
    """A fix from the time of whole-file fixes, rewritten as edits (agent/edits.py)."""
    from agent.answer import FIX_PROMPT, OLD_FIX_INSTRUCTION, split_files
    from agent.edits import make_edits

    before = split_files(context[0]["content"])
    after = before | split_files(fix)
    explanation = fix[: fix.find("===")].strip() if "===" in fix else ""
    new_instruction = FIX_PROMPT[FIX_PROMPT.index("Explain") :]
    request = context[1]["content"].replace(OLD_FIX_INSTRUCTION, new_instruction)
    context = [context[0], {"role": "user", "content": request}]
    response = (explanation + "\n\n" if explanation else "") + make_edits(before, after)
    return {"context": json.dumps(context, ensure_ascii=False), "response": response}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Practice tasks and training on passing answers.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build")
    p.add_argument("--source", type=Path, default=ROOT / "data/skeleton/skeleton.jsonl")
    p.add_argument("--max_size", type=int, default=5000, help="characters of the solution")
    p.set_defaults(run=build)

    p = sub.add_parser("solve")
    p.add_argument("--ckpt", type=Path, help="checkpoint to load with transformers")
    p.add_argument("--url", help="llama.cpp server instead, e.g. http://127.0.0.1:8080")
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=1500)
    p.add_argument("--temperature", type=float, default=0.6)
    p.set_defaults(run=solve)

    p = sub.add_parser("to_sft")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n_human", type=int, default=0)
    p.add_argument("--max_human_chars", type=int, default=6000)
    p.add_argument("--extra", type=Path, nargs="*", default=[], help="more pair files")
    p.add_argument(
        "--human",
        type=Path,
        nargs="*",
        default=[ROOT / "data/skeleton/coder.jsonl", ROOT / "data/crates/coder.jsonl"],
    )
    p.set_defaults(run=to_sft)

    args = ap.parse_args(argv)
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
