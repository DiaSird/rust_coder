"""Injected mistakes for fix training (dataloaders/fix_data.py)."""

from __future__ import annotations

import random

from agent.edits import apply_edits, make_edits, parse_edits
from dataloaders.fix_data import inject

SOURCE = """use std::collections::HashMap;

pub fn count(words: &[&str]) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for word in words {
        *counts.entry(word.to_string()).or_insert(0) += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts() {
        let mut seen = count(&["a", "a"]);
        assert_eq!(seen.remove("a"), Some(2));
    }
}
"""


def test_mistakes_change_only_the_code_before_the_tests():
    for seed in range(20):
        injected = inject(SOURCE, random.Random(seed))
        assert injected is not None
        broken = injected[0]
        assert broken != SOURCE
        assert broken[broken.index("#[cfg(test)]") :] == SOURCE[SOURCE.index("#[cfg(test)]") :]


def test_the_edit_restores_the_human_code():
    injected = inject(SOURCE, random.Random(3))
    assert injected is not None
    broken = injected[0]
    edits = make_edits({"src/lib.rs": broken}, {"src/lib.rs": SOURCE})
    files, problems = apply_edits({"src/lib.rs": broken}, parse_edits(edits))
    assert problems == [] and files["src/lib.rs"] == SOURCE
