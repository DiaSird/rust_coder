"""Tests for eval/quality.py: parsers (no Docker) and an end-to-end sandbox run."""

from __future__ import annotations

import pytest

import quality
from quality import QualityReport

CARGO_TOML = """[package]
name = "demo"
version = "0.1.0"
edition = "2021"

[dependencies]
"""

GOOD_LIB = """//! Small arithmetic helpers.

/// Returns the sum of two numbers, or `None` on overflow.
#[must_use]
pub fn checked_add(a: u32, b: u32) -> Option<u32> {
    a.checked_add(b)
}

/// Returns `true` when `n` is even.
#[must_use]
pub fn is_even(n: u32) -> bool {
    n.is_multiple_of(2)
}

#[cfg(test)]
mod tests {
    use super::{checked_add, is_even};

    #[test]
    fn adds() {
        assert_eq!(checked_add(2, 3), Some(5));
        assert_eq!(checked_add(u32::MAX, 1), None);
    }

    #[test]
    fn even() {
        assert!(is_even(4));
        assert!(!is_even(5));
    }
}
"""

# Same behaviour, but undocumented, unwrap-heavy and badly formatted.
BAD_LIB = """pub fn checked_add(a: u32, b: u32) -> Option<u32> { Some(a.checked_add(b).unwrap()) }
pub fn is_even(n: u32) -> bool { n % 2 == 0 }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adds() { assert_eq!(checked_add(2, 3), Some(5)); }
}
"""


def test_parsers_fill_report():
    rep = QualityReport()
    quality.parse_fmt("fmt_rc=1\n", rep)
    quality.parse_clippy(
        "clippy_rc=0\nwarnings=3\nerrors=0\nmissing_docs=2\nunsafe=0\n"
        "lint=unwrap_used\nlint=unwrap_used\nmsg=warning: x\n",
        rep,
    )
    quality.parse_test("test_rc=0\nresult=test result: ok. 4 passed; 0 failed; 0 ignored\n", rep)
    quality.parse_mutants(
        "mutants_rc=2\nsummary=10 mutants tested in 5s: 2 missed, 7 caught, 1 unviable\n", rep
    )
    assert not rep.fmt_ok and rep.build_ok and rep.tests_ok
    assert (rep.clippy_warnings, rep.missing_docs, rep.lints) == (3, 2, {"unwrap_used": 2})
    assert (rep.tests_passed, rep.mutants_caught, rep.mutants_missed) == (4, 7, 2)
    assert rep.mutation_score == pytest.approx(7 / 9)


def test_score_gates():
    assert quality.score(QualityReport(build_ok=True, tests_ok=False)) == 0.0
    perfect = QualityReport(build_ok=True, tests_ok=True, fmt_ok=True, tests_passed=1)
    assert quality.score(perfect) == 1.0
    noisy = QualityReport(build_ok=True, tests_ok=True, tests_passed=1, clippy_warnings=4)
    assert 0.0 < quality.score(noisy) < quality.score(perfect)
    unsafe = QualityReport(build_ok=True, tests_ok=True, tests_passed=1, unsafe_blocks=1)
    assert quality.score(unsafe) == 0.1


@pytest.mark.docker
def test_good_project_beats_bad_project():
    good = quality.assess({"Cargo.toml": CARGO_TOML, "src/lib.rs": GOOD_LIB}, timeout=300)
    bad = quality.assess(
        {"Cargo.toml": CARGO_TOML, "src/lib.rs": BAD_LIB}, mutants=False, timeout=300
    )
    assert good.build_ok and good.tests_ok and good.fmt_ok, good.messages
    assert good.clippy_warnings == 0, good.lints
    assert good.mutation_score is not None and good.mutation_score > 0.5
    assert bad.build_ok and bad.tests_ok
    assert not bad.fmt_ok
    assert bad.missing_docs >= 2 and "unwrap_used" in bad.lints
    assert good.score > bad.score
