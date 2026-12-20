"""
Tests of the verifier and the evaluation

  pytest tests                    # Docker sandbox (needs the rust-coder-sandbox image)
  RV_BACKEND=local pytest tests   # the host's rustc (skips the isolation tests)
"""

import os
import shutil
import subprocess
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))

import sandbox  # noqa: E402
from eval_multiple import pass_at_k, truncate  # noqa: E402
from rust_verifier import extract_code, trl_reward, verify, verify_program  # noqa: E402

DOCKER = os.environ.get("RV_BACKEND", "docker") == "docker"


def _docker_ready():
    if not shutil.which("docker"):
        return False

    r = subprocess.run(["docker", "image", "inspect", sandbox.IMAGE], capture_output=True)
    return r.returncode == 0


needs_backend = pytest.mark.skipif(
    (DOCKER and not _docker_ready()) or (not DOCKER and not shutil.which("rustc")),
    reason="no sandbox (Docker image or rustc)",
)
docker_only = pytest.mark.skipif(
    not (DOCKER and _docker_ready()), reason="only for the Docker sandbox"
)


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------
def test_extract_code_picks_longest_block():
    text = "Text\n```rust\nfn a() {}\n```\nmore\n```rust\nfn longer() -> i32 { 1 }\n```"
    assert extract_code(text) == "fn longer() -> i32 { 1 }\n"


def test_extract_code_plain_and_none():
    assert extract_code("fn f() {}") == "fn f() {}"
    assert extract_code("no code") is None


def test_truncate_stop_tokens():
    assert truncate("    x + 1\n}\n\nfn other() {}", ["\n}"]) == "    x + 1"
    assert truncate("no stop", ["\n}"]) == "no stop"
    assert truncate("a\nfn b\n}", ["\n}", "\nfn"]) == "a"


def test_pass_at_k():
    assert pass_at_k(1, 1, 1) == 1.0
    assert pass_at_k(1, 0, 1) == 0.0
    assert pass_at_k(20, 5, 1) == pytest.approx(0.25)
    assert pass_at_k(20, 0, 10) == 0.0
    assert pass_at_k(20, 15, 10) == 1.0


# ---------------------------------------------------------------------------
# Rewards (lib + #[cfg(test)])
# ---------------------------------------------------------------------------
GCD = "pub fn gcd(a: u64, b: u64) -> u64 { if b == 0 { a } else { gcd(b, a % b) } }"
GCD_TESTS = (
    "#[cfg(test)] mod tests { use super::*; #[test] fn t() { assert_eq!(gcd(12, 18), 6); } }"
)


@needs_backend
def test_reward_full_pass():
    assert verify(GCD, GCD_TESTS) == (1.0, "")


@needs_backend
def test_reward_compile_error():
    r, log = verify('pub fn gcd(a: u64) -> u64 { a + "x" }', GCD_TESTS)
    assert r == 0.0 and "error" in log


@needs_backend
def test_reward_check_only_with_clippy_warning():
    # needless_return is a clippy warning -> 0.2, the tests fail
    code = "pub fn gcd(a: u64, _b: u64) -> u64 { return a; }"
    r, _ = verify(code, GCD_TESTS)
    assert r == 0.2


@needs_backend
def test_reward_clippy_clean_but_tests_fail():
    r, _ = verify("pub fn gcd(a: u64, _b: u64) -> u64 { a }", GCD_TESTS)
    assert r == 0.3


@needs_backend
def test_reward_private_fn_not_penalized():
    # A dead_code warning for a private function costs nothing
    assert verify("fn helper() -> u8 { 1 }")[0] == 0.3


@needs_backend
def test_trl_reward_parallel():
    comps = [
        f"```rust\n{GCD}\n```",
        "broken output",
        [{"role": "assistant", "content": f"```rust\n{GCD}\n```"}],
    ]
    assert trl_reward(None, comps, [GCD_TESTS] * 3) == [1.0, 0.0, 1.0]


# ---------------------------------------------------------------------------
# MultiPL-E form (programs with main)
# ---------------------------------------------------------------------------
PROMPT = "fn add(a: i32, b: i32) -> i32 {\n"
TESTS = "}\n\nfn main() {\n    let candidate = add;\n    assert_eq!(candidate(2, 3), 5);\n}\n"


@needs_backend
def test_program_ok():
    assert verify_program(PROMPT + "    a + b" + TESTS)[0] == "OK"


@needs_backend
def test_program_compile_error():
    assert verify_program(PROMPT + "    a + " + TESTS)[0] == "CompileError"


@needs_backend
def test_program_assert_fails():
    status, log = verify_program(PROMPT + "    a - b" + TESTS)
    assert status == "RuntimeError" and "assertion" in log


@needs_backend
def test_program_infinite_loop_is_killed():
    t = time.time()
    status, _ = verify_program(PROMPT + "    loop {}" + TESTS, timeout=3)
    assert status == "Timeout"
    assert time.time() - t < 30


# ---------------------------------------------------------------------------
# Isolation (Docker only)
# ---------------------------------------------------------------------------
def _run_main(body: str):
    return verify_program("fn main() {\n" + body + "\n}\n", timeout=10)


@docker_only
def test_isolation_no_network():
    status, log = _run_main(
        'let r = std::net::TcpStream::connect("1.1.1.1:80");'
        'assert!(r.is_err(), "network reachable");'
    )
    assert status == "OK", log


@docker_only
def test_isolation_readonly_rootfs():
    status, log = _run_main(
        'for p in ["/etc/pwned", "/usr/local/cargo/bin/pwned", "/home/runner/pwned"] {'
        '    assert!(std::fs::write(p, b"x").is_err(), "{p} writable");'
        "}"
    )
    assert status == "OK", log


@docker_only
def test_isolation_runs_as_non_root():
    status, log = _run_main(
        'let o = std::process::Command::new("id").arg("-u").output().unwrap();'
        'assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), "10001");'
    )
    assert status == "OK", log


@docker_only
def test_isolation_leftover_processes_are_killed():
    # Leaves a sleep in the background; the cleanup after the job must remove it
    status, _ = _run_main('std::process::Command::new("sleep").arg("300").spawn().unwrap();')
    assert status == "OK"
    # Count the processes of runner (uid 10001) in all containers, except the shell and its timeout
    script = (
        'n=0; for d in /proc/[0-9]*; do [ "$(stat -c %u $d)" = 10001 ] && '
        '[ "${d#/proc/}" != "$$" ] && [ "${d#/proc/}" != "$PPID" ] && n=$((n+1)); done; echo $n'
    )
    backend = sandbox.get_backend()
    assert isinstance(backend, sandbox.DockerBackend)

    for c in backend._all:
        r = c.exec(["sh", "-c", script], timeout=10)
        assert r.output.strip() == "0", r.output
