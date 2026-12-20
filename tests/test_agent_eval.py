import pytest

from agent.answer import join_files
from dataloaders.crates import build_crate, full_crate
from eval.agent_eval import clean, score_one, signatures
from tests.test_crates import LIB, TOML, _crate


def _example(tmp_path):
    files = {"Cargo.toml": TOML, "src/lib.rs": LIB, "README.md": "Mathy adds numbers. " * 5}
    ex = build_crate(_crate(tmp_path, files), "mathy", "0.1.0")
    assert ex is not None

    return {"name": ex.name, "skeleton": ex.skeleton, "solution": ex.solution}


def test_clean_and_signatures():
    assert clean("<think>x</think>\n=== a ===\nb\n") == "=== a ===\nb"
    assert signatures({"src/lib.rs": LIB}) == {"add(a: i32, b: i32) -> i32"}


@pytest.mark.docker
def test_score_gold_answers(tmp_path):
    crate = _example(tmp_path)
    row = score_one(crate, {"crate": join_files(full_crate(crate))})
    assert row["ok"] and row["compiles"] and row["sig_match"] == 1.0

    unfinished = score_one(crate, {"crate": join_files(crate["skeleton"])})
    assert unfinished["compiles"] and unfinished["todo_left"] and not unfinished["ok"]
    assert not score_one(crate, {"crate": ""})["ok"]
