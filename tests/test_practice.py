"""Practice tasks: what the model sees, and the conversation used for training on fixes."""

from __future__ import annotations

import json

from agent.practice import fix_messages, make_task, split_tests
from agent.run import Check
from dataloaders.dataset import IGNORE, sft_example

SOURCE = """//! Small helpers.

/// Doubles a number.
pub fn double(x: i32) -> i32 {
    add(x, x)
}

fn add(a: i32, b: i32) -> i32 {
    a + b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubles() {
        assert_eq!(double(2), 4);
    }
}
"""


def test_split_tests_separates_and_renames_the_test_module():
    parts = split_tests(SOURCE)
    assert parts is not None
    code, tests = parts
    assert "cfg(test)" not in code and "assert_eq" not in code
    assert tests.startswith("#[cfg(test)]\nmod original_tests {") and "double(2), 4" in tests


def test_the_prompt_shows_declarations_but_no_bodies_or_tests():
    task = make_task({"hexsha": "x", "spec": "Small helpers.", "solution": SOURCE})
    assert task is not None
    assert "pub fn double(x: i32) -> i32;" in task.prompt
    assert "fn add(" not in task.prompt  # a private helper that the tests do not use
    assert "add(x, x)" not in task.prompt and "assert_eq" not in task.prompt


class WordTokenizer:
    """One token per word, with the roles as visible words."""

    eos_token = " <end>"

    def __init__(self) -> None:
        self.words: list[str] = []

    def apply_chat_template(self, messages: list[dict[str, str]], **_: object) -> str:
        return " ".join(f"<{m['role']}> {m['content']}" for m in messages) + " <assistant>"

    def __call__(self, text: str, **_: object) -> dict[str, list[int]]:
        start = len(self.words)
        self.words += text.split()
        return {"input_ids": list(range(start, len(self.words)))}


def test_a_fix_is_trained_with_the_error_in_the_masked_prompt():
    messages = fix_messages("task", {"src/lib.rs": "bad\n"}, Check("cargo test", False, "E0308"))
    tokenizer = WordTokenizer()
    pair = {"instruction": "task", "context": json.dumps(messages[1:]), "response": "good code"}
    example = sft_example(pair, tokenizer, "instruction", "response", 4096)

    trained = [tokenizer.words[i] for i in example["labels"] if i != IGNORE]
    assert trained == ["good", "code", "<end>"]
    masked = [tokenizer.words[i] for i, y in zip(example["input_ids"], example["labels"]) if y < 0]
    assert "E0308" in masked and masked.count("<user>") == 2


def test_a_whole_file_fix_becomes_an_edit():
    from agent.answer import OLD_FIX_INSTRUCTION
    from agent.edits import apply_edits, parse_edits
    from agent.practice import as_edit_fix

    old = "pub fn f() -> u32 {\n    1u8\n}\n\nfn g() {}\n"
    context = [
        {"role": "assistant", "content": f"=== src/lib.rs ===\n{old}=== end ===\n"},
        {"role": "user", "content": "`cargo test` failed: E0308\n\n" + OLD_FIX_INSTRUCTION},
    ]
    fix = "The type is wrong.\n=== src/lib.rs ===\n" + old.replace("1u8", "1") + "=== end ===\n"
    pair = as_edit_fix(context, fix)
    request = json.loads(pair["context"])[1]["content"]
    assert OLD_FIX_INSTRUCTION not in request and "<<<<<<< SEARCH" in request
    assert pair["response"].startswith("The type is wrong.") and "fn g()" not in pair["response"]
    files, problems = apply_edits({"src/lib.rs": old}, parse_edits(pair["response"]))
    assert problems == [] and "    1\n" in files["src/lib.rs"]
