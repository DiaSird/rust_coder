"""The fix loop of eval/server_eval.py, with a scripted model and checker."""

from __future__ import annotations

from typing import cast

from agent.run import Check
from eval.server_eval import solve
from serve.llama_client import LlamaServer

BAD = "=== Cargo.toml ===\n[package]\n=== end ===\n=== src/lib.rs ===\nbad\n#[test]\nfn t() {}\n=== end ===\n"
GOOD = "=== src/lib.rs ===\n#[test]\nfn ok() {}\n=== end ===\n"


class Scripted:
    parallel = 1

    def __init__(self, answers: list[str]) -> None:
        self.answers, self.seen = answers, []

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        self.seen.append(messages)
        return self.answers.pop(0)


def compiles_good(files: dict[str, str]) -> Check:
    ok = "bad" not in files["src/lib.rs"]
    return Check("cargo test", ok, "" if ok else "error[E0425]: cannot find value `bad`")


def test_a_failed_answer_is_fixed_with_the_compiler_output():
    model = Scripted([BAD, GOOD])
    solution = solve(cast(LlamaServer, model), "task", 4, compiles_good)
    assert solution.fixes == 1
    assert "bad" in solution.first["src/lib.rs"] and "ok()" in solution.final["src/lib.rs"]
    assert "Cargo.toml" in solution.final  # files the fix did not repeat are kept
    assert "E0425" in model.seen[1][-1]["content"]


def test_no_fixes_when_disabled():
    model = Scripted([BAD])
    assert solve(cast(LlamaServer, model), "task", 0, compiles_good).fixes == 0
