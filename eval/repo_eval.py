"""
Evaluation on real repositories: remove function bodies, let the model write them, run the repository's cargo test

  # 1) Prepare: copy, fetch the dependencies, run the baseline cargo test without network
  python eval/repo_eval.py prepare                 # every repository in evalrepos.json
  python eval/repo_eval.py prepare --repo my_repo  # only one

The original repositories are only read (`git archive HEAD` extracts the tracked files), never changed.
The copy is in the Docker volume rc-repo-<name>, build output in rc-target-<name>.

Only `cargo vendor` uses the network (it downloads dependencies and runs no build.rs).
Builds and tests run with --network none / --cap-drop ALL as a non-root user.

Results: runs/repo_eval/<name>/baseline.json  (per crate: pass or fail, names of the passing tests)
         runs/repo_eval/<name>/baseline.<crate>.log
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import io
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMAGE = os.environ.get("RV_IMAGE", "rust-coder-sandbox")
UID = "10001"


def load_config():
    with open(os.path.join(ROOT, "evalrepos.json"), encoding="utf-8") as f:
        return json.load(f)


def out_dir(name):
    d = os.path.join(ROOT, "runs", "repo_eval", name)
    os.makedirs(d, exist_ok=True)
    return d


def sh(argv, **kw):
    return subprocess.run(
        argv, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw
    )


def docker(
    args, *, network=False, stdin=None, timeout=None, user=UID, cpus="12", memory="10g", caps=()
):
    """Run a command in a throw-away container."""
    cmd = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--init",
        "--cap-drop",
        "ALL",
        *[x for c in caps for x in ("--cap-add", c)],
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "4096",
        "--memory",
        memory,
        "--memory-swap",
        memory,
        "--cpus",
        cpus,
        "--read-only",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,size=2g,mode=1777",
        "-e",
        "CARGO_HOME=/tmp/cargo-home",
        "-e",
        "CARGO_TARGET_DIR=/target",
        "-e",
        "CARGO_TERM_COLOR=never",
        "-u",
        user,
    ]
    if not network:
        cmd += ["--network", "none", "-e", "CARGO_NET_OFFLINE=true"]

    cmd += args
    return subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout)


def vols(name):
    return ["-v", f"rc-repo-{name}:/repo", "-v", f"rc-target-{name}:/target", "-w", "/repo"]


# ---------------------------------------------------------------------------
def copy_repo(name, path):
    """Copy HEAD of the original repository to a Docker volume (the work tree stays untouched)."""
    marker = docker([*vols(name), IMAGE, "test", "-f", "/repo/.rc_copied"], user="0")
    if marker.returncode == 0:
        print(f"[{name}] already copied")
        _own(name)
        return

    head = sh(["git", "-C", path, "rev-parse", "HEAD"]).stdout.strip()
    arch = subprocess.run(
        ["git", "-C", path, "archive", "--format=tar", "HEAD"], capture_output=True
    )
    if arch.returncode != 0:
        sys.exit(f"[{name}] git archive failed: {arch.stderr.decode(errors='replace')}")

    # Volumes are created for root, so unpacking and chown run as root (without network)
    r = docker(
        [*vols(name), IMAGE, "sh", "-c", f"tar -x -C /repo && echo {head} > /repo/.rc_copied"],
        stdin=arch.stdout,
        user="0",
        caps=("CHOWN", "DAC_OVERRIDE", "FOWNER"),
    )
    if r.returncode != 0:
        sys.exit(f"[{name}] unpacking failed: {r.stderr.decode(errors='replace')[-2000:]}")

    _own(name)
    print(f"[{name}] copied HEAD={head[:10]}  ({len(arch.stdout) / 2**20:.1f} MiB)")


def _own(name):
    """Give the copy and the build folder to the non-root user (runner)."""
    r = docker(
        [*vols(name), IMAGE, "chown", "-R", UID, "/repo", "/target"],
        user="0",
        caps=("CHOWN", "DAC_OVERRIDE", "FOWNER"),
    )
    if r.returncode != 0:
        sys.exit(f"[{name}] chown failed: {r.stderr.decode(errors='replace')[-2000:]}")


def drop_members(name, members):
    """Remove members from the copied workspace (e.g. a GUI with unavailable dependencies)."""
    for m in members:
        pat = m.replace("/", "\\/")
        r = docker(
            [
                *vols(name),
                IMAGE,
                "sed",
                "-i",
                f'/^[[:space:]]*"{pat}",\\?[[:space:]]*$/d',
                "Cargo.toml",
            ]
        )
        if r.returncode != 0:
            sys.exit(f"[{name}] cannot remove member {m}: {r.stderr.decode(errors='replace')}")

    if members:
        print(f"[{name}] removed from the workspace: {', '.join(members)}")


def vendor(name, members_to_drop=()):
    """Fetch the dependencies into vendor/ (uses the network; downloads only, builds nothing)."""
    if docker([*vols(name), IMAGE, "test", "-f", "/repo/.rc_vendored"]).returncode == 0:
        print(f"[{name}] already vendored")
        return

    t = time.time()
    drop_members(name, members_to_drop)
    # Without --locked: after removing members, Cargo.lock must drop unused dependencies
    locked = "" if members_to_drop else "--locked "
    r = docker(
        [
            *vols(name),
            IMAGE,
            "sh",
            "-c",
            f"set -e; mkdir -p .cargo; cargo vendor {locked}--versioned-dirs vendor > /tmp/v.toml; "
            "printf '\\n' >> .cargo/config.toml; cat /tmp/v.toml >> .cargo/config.toml; touch .rc_vendored",
        ],
        network=True,
        timeout=3600,
    )

    if r.returncode != 0:
        sys.exit(f"[{name}] cargo vendor failed:\n{r.stderr.decode(errors='replace')[-3000:]}")

    print(f"[{name}] vendored ({time.time() - t:.0f}s)")


def members(name, cfg_repo, cfg):
    r = docker(
        [
            *vols(name),
            IMAGE,
            "cargo",
            "metadata",
            "--offline",
            "--locked",
            "--no-deps",
            "--format-version",
            "1",
        ]
    )
    if r.returncode != 0:
        sys.exit(f"[{name}] cargo metadata failed:\n{r.stderr.decode(errors='replace')[-3000:]}")

    meta = json.loads(r.stdout)
    keep, skipped = [], []
    for p in meta["packages"]:
        rel = p["manifest_path"].replace("\\", "/").replace("/repo", "", 1)
        bad = (
            p["name"] in cfg_repo.get("exclude", [])
            or any(s in rel for s in cfg["exclude_path_patterns"])
            or any(s in p["name"] for s in cfg["exclude_name_patterns"])
        )
        (skipped if bad else keep).append({"name": p["name"], "manifest": rel})

    return keep, skipped


TEST_LINE = re.compile(r"^test (\S+) \.\.\. (ok|FAILED|ignored)", re.M)
RUNNING = re.compile(r"^\s*Running (\S+) \(", re.M)


def test_package(name, pkg, timeout):
    t = time.time()
    try:
        r = docker(
            [
                *vols(name),
                IMAGE,
                "timeout",
                "-s",
                "KILL",
                str(timeout),
                "cargo",
                "test",
                "-p",
                pkg,
                "--offline",
                "--locked",
                "--no-fail-fast",
                "--lib",
                "--bins",
                "--tests",
                "--",
                "--test-threads=4",
            ],
            timeout=timeout + 120,
        )
        out = (r.stdout + r.stderr).decode("utf-8", errors="replace")
        rc = r.returncode
    except subprocess.TimeoutExpired:
        out, rc = "timeout", -1

    with open(
        os.path.join(out_dir(name), f"baseline.{pkg}.log"), "w", encoding="utf-8", newline="\n"
    ) as f:
        f.write(out)

    tests = TEST_LINE.findall(out)
    passed = [n for n, s in tests if s == "ok"]
    failed = [n for n, s in tests if s == "FAILED"]

    if rc in (124, 137, -1):
        status = "timeout"
    elif "could not compile" in out or (rc != 0 and not tests):
        status = "build_failed"
    elif failed or rc != 0:
        status = "tests_failed"
    else:
        status = "ok"

    return {
        "package": pkg,
        "status": status,
        "passed": passed,
        "failed": failed,
        "ignored": sum(s == "ignored" for _, s in tests),
        "seconds": round(time.time() - t),
        "error": out[-1500:] if status in ("build_failed", "timeout") else "",
    }


def prepare(args):
    cfg = load_config()
    names = [args.repo] if args.repo else list(cfg["repos"])
    for name in names:
        rc = cfg["repos"][name]
        print(f"===== {name}  ({rc['path']})", flush=True)
        copy_repo(name, rc["path"])
        vendor(name, rc.get("drop_members", []))
        keep, skipped = members(name, rc, cfg)
        print(
            f"[{name}] testing {len(keep)} crates / skipping {len(skipped)}: "
            + ", ".join(s["name"] for s in skipped),
            flush=True,
        )
        path = os.path.join(out_dir(name), "baseline.json")
        prev = {}

        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                prev = {p["package"]: p for p in json.load(f).get("packages", [])}

        results = []
        for i, m in enumerate(keep):
            if m["name"] in prev and not args.force:
                results.append(prev[m["name"]])
                continue

            res = test_package(name, m["name"], args.timeout)
            res["manifest"] = m["manifest"]
            results.append(res)
            print(
                f"[{name} {i + 1}/{len(keep)}] {m['name']}: {res['status']}  "
                f"pass={len(res['passed'])} fail={len(res['failed'])}  {res['seconds']}s",
                flush=True,
            )

            with open(
                path, "w", encoding="utf-8", newline="\n"
            ) as f:  # saved after every crate, so that the run can continue
                json.dump(
                    {
                        "repo": name,
                        "source": rc["path"],
                        "packages": results,
                        "skipped": skipped,
                        "updated": time.time(),
                    },
                    f,
                    ensure_ascii=False,
                    indent=1,
                )

        ok = [r for r in results if r["status"] == "ok"]
        print(
            f"[{name}] all tests pass in {len(ok)}/{len(results)} crates, "
            f"{sum(len(r['passed']) for r in results)} passing tests in total",
            flush=True,
        )


def main():
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--repo", default=None)
    p.add_argument("--timeout", type=int, default=3600, help="seconds for cargo test per crate")
    p.add_argument("--force", action="store_true", help="run the baseline again")
    a = ap.parse_args()

    if a.cmd == "prepare":
        prepare(a)


if __name__ == "__main__":
    main()
