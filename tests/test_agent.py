import json

import pytest

from agent import run
from agent.answer import is_safe_path, join_files, split_files, write_answer
from agent.run import Check, check_in_sandbox, solve
from tests.test_crates import LIB, TOML

CRATE = {"Cargo.toml": TOML, "src/lib.rs": LIB}


def test_answer_roundtrip():
    answer = write_answer(CRATE)
    assert split_files(answer) == CRATE
    assert answer.index("## Design") < answer.index("## Implementation")
    assert "- `src/lib.rs`: Small math helpers." in answer
    assert "  - `pub fn add(a: i32, b: i32) -> i32`: Adds two numbers." in answer
    assert "Implementing `src/lib.rs`: Small math helpers." in answer
    assert "adds" not in answer[: answer.index("## Implementation")]  # tests are not design


def test_split_files_ignores_prose_and_fences():
    text = "Fixing it.\n=== src/lib.rs ===\n```rust\nfn a() {}\n```\n=== end ===\nThat was it."
    assert split_files(text) == {"src/lib.rs": "fn a() {}\n"}
    assert split_files("=== a.rs ===\nfn a() {}") == {"a.rs": "fn a() {}\n"}  # cut off


@pytest.mark.parametrize("path", ["../x.rs", "/etc/passwd", "C:/x.rs", "src/../../x", "a\\..\\b"])
def test_unsafe_paths_are_rejected(path):
    assert not is_safe_path(path)
    assert is_safe_path("src/sub_dir/mod-a.rs")


def test_solve_feeds_the_error_back():
    broken = CRATE | {"src/lib.rs": LIB.replace("a + b", "a +")}
    answers = iter(["## Design\n" + join_files(broken), join_files({"src/lib.rs": LIB})])
    seen = []

    def model(messages, temperature):
        seen.append(messages)
        return next(answers)

    def checker(files):
        ok = files == CRATE
        return Check("cargo test", ok, "" if ok else "error: expected expression")

    result = solve("add numbers", model, checker, say=lambda text: None)
    assert result.ok and result.fixes == 1 and result.files == CRATE
    assert "add numbers" in seen[0][0]["content"]
    assert "expected expression" in seen[1][-1]["content"] and "a +" in seen[1][1]["content"]


def test_solve_gives_up():
    def model(messages, temperature):
        return "I cannot do that."

    result = solve("x", model, lambda files: Check("", True), max_fixes=2, say=lambda text: None)
    assert not result.ok and result.fixes == 2


def test_save_writes_crate_and_training_source(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "SOLVED", tmp_path / "solved.jsonl")
    run.save("add", run.Attempt(files=CRATE, ok=True), tmp_path / "out")
    assert (tmp_path / "out/src/lib.rs").read_text(encoding="utf-8") == LIB
    assert json.loads((tmp_path / "solved.jsonl").read_text(encoding="utf-8"))["files"] == CRATE


@pytest.mark.docker
def test_check_in_sandbox():
    assert check_in_sandbox(CRATE).ok
    wrong = check_in_sandbox(CRATE | {"src/lib.rs": LIB.replace("a + b", "a - b")})
    assert not wrong.ok and wrong.command.startswith("cargo test") and "adds" in wrong.output
