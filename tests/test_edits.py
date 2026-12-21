"""SEARCH/REPLACE fixes (agent/edits.py)."""

from __future__ import annotations

from agent.edits import apply_edits, make_edits, parse_edits

OLD = """use std::fmt;

pub fn len(text: &str) -> u32 {
    let n: u32 = text.len();
    n
}

pub fn twice(x: u32) -> u32 {
    x * 2
}
"""
NEW = OLD.replace("let n: u32 = text.len();", "let n = text.len() as u32;")


def test_made_edits_apply_back_to_the_new_file():
    text = make_edits({"src/lib.rs": OLD, "Cargo.toml": "x\n"}, {"src/lib.rs": NEW})
    assert "Cargo.toml" not in text and "x * 2" not in text  # only the changed region
    files, problems = apply_edits({"src/lib.rs": OLD}, parse_edits(text))
    assert problems == [] and files["src/lib.rs"] == NEW


def test_context_grows_until_the_search_text_is_unique():
    old = "fn a() {\n    x();\n}\n\nfn b() {\n    x();\n}\n"
    new = old.replace("fn b() {\n    x();", "fn b() {\n    y();")
    files, problems = apply_edits(
        {"f.rs": old}, parse_edits(make_edits({"f.rs": old}, {"f.rs": new}))
    )
    assert problems == [] and files["f.rs"] == new


def test_indentation_differences_are_tolerated():
    answer = (
        "=== edit src/lib.rs ===\n<<<<<<< SEARCH\nlet n: u32 = text.len();\n=======\n"
        "    let n = text.len() as u32;\n>>>>>>> REPLACE\n=== end ===\n"
    )
    files, problems = apply_edits({"src/lib.rs": OLD}, parse_edits(answer))
    assert problems == [] and files["src/lib.rs"] == NEW


def test_missing_text_is_reported_not_guessed():
    answer = "=== edit src/lib.rs ===\n<<<<<<< SEARCH\nnot there\n=======\ny\n>>>>>>> REPLACE\n=== end ===\n"
    files, problems = apply_edits({"src/lib.rs": OLD}, parse_edits(answer))
    assert files["src/lib.rs"] == OLD and "not found" in problems[0]


def test_new_files_are_written_whole():
    text = make_edits({}, {"tests/t.rs": "#[test]\nfn t() {}\n"})
    assert text.startswith("=== tests/t.rs ===")
