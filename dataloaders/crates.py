"""Whole-crate examples (requirements -> complete code) from crates.io (human-written, pre-2023).

Single files from The Stack give too few self-contained examples, so this module
works on whole published crates instead. Stages:

1. ``select``: read the crates.io database dump (``static.crates.io/db-dump.tar.gz``)
   and pick, per crate, the newest non-yanked version published before the cutoff
   that has a permissive license, zero dependencies of any kind (the sandbox has
   no network), and a small ``.crate`` file.
2. ``fetch``: download those ``.crate`` files from ``static.crates.io`` (the static
   CDN, not the rate-limited API). Files are untrusted: they are only parsed here,
   and only built or run inside the network-isolated sandbox.
3. ``build``: unpack each crate in memory and emit spec / skeleton / solution, where
   the skeleton is every ``.rs`` file with non-test function bodies as ``todo!()``. It is
   only used to compare signatures in the evaluation, never as training output.
4. ``verify`` (with ``build --verify``): in the sandbox, ``cargo check --tests`` on
   the skeleton and ``cargo test`` on the original.
5. ``to_sft``: write the training pairs spec -> complete crate, and the held-out crates.

Multi-file text uses one format everywhere (also what the agent must emit)::

    === path/to/file ===
    <file contents>

Usage:
    tar -xzf db-dump.tar.gz -C F:/Soft/Python/crates-raw/dump  # crates/versions/dependencies.csv
    python -m dataloaders.crates select --dump F:/Soft/Python/crates-raw/dump
    python -m dataloaders.crates fetch
    python -m dataloaders.crates build --verify
    python -m dataloaders.crates to_sft
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import tarfile
import time
import tomllib
import urllib.request
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

RAW = Path("F:/Soft/Python/crates-raw")
OUT = Path("data/crates")
CUTOFF = "2023-01-01"  # same "before AI code assistants were common" rule as The Stack
MAX_CRATE_BYTES = 60_000  # compressed .crate size
MAX_SOURCE_CHARS = 14_000  # all .rs files together; keeps a skeleton within ~4k tokens
USER_AGENT = "rust-coder-dataset/0.1"
PERMISSIVE = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
    "0BSD",
    "Unlicense",
    "CC0-1.0",
    "BSL-1.0",
    "MIT-0",
}
FILE_HEADER = "=== {path} ==="
_HEADER_RE = re.compile(r"^=== (.+?) ===$", re.M)


def join_files(files: dict[str, str]) -> str:
    """Files -> the multi-file text format."""
    return "\n".join(
        FILE_HEADER.format(path=p) + "\n" + t.rstrip("\n") + "\n" for p, t in files.items()
    )


def split_files(text: str) -> dict[str, str]:
    """Inverse of :func:`join_files`."""
    heads = list(_HEADER_RE.finditer(text))
    out: dict[str, str] = {}
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        out[m.group(1)] = text[m.end() + 1 : end].rstrip("\n") + "\n"

    return out


def license_ok(expr: str) -> bool:
    """Every alternative of an SPDX expression ("MIT OR Apache-2.0", "MIT/Apache-2.0") is permissive."""
    parts = [p.strip(" ()") for p in re.split(r"\s+OR\s+|\s+AND\s+|/", expr or "")]
    return bool(parts) and all(p in PERMISSIVE for p in parts)


# --------------------------------------------------------------------------- select


def _rows(dump_dir: Path, name: str) -> Iterator[dict[str, str]]:
    """Stream one table of the unpacked dump (``tar -xzf db-dump.tar.gz -C dump``)."""
    csv.field_size_limit(1 << 30)
    path = next(dump_dir.glob(f"*/data/{name}"))
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def select(dump_dir: Path, out: Path, cutoff: str = CUTOFF) -> int:
    # Filter versions first so the multi-GB dependency table only needs a membership test.
    cand: dict[str, dict[str, str]] = {}
    for v in _rows(dump_dir, "versions.csv"):
        if v["created_at"] >= cutoff or v["yanked"] == "t" or not v["crate_size"]:
            continue

        if license_ok(v["license"]) and int(v["crate_size"]) <= MAX_CRATE_BYTES:
            cand[v["id"]] = {
                k: v[k] for k in ("crate_id", "num", "created_at", "license", "crate_size")
            }

    print(f"[select] {len(cand)} candidate versions", flush=True)
    for d in _rows(dump_dir, "dependencies.csv"):
        cand.pop(d["version_id"], None)

    print(f"[select] {len(cand)} without dependencies", flush=True)
    best: dict[str, dict[str, str]] = {}
    for v in cand.values():
        cur = best.get(v["crate_id"])
        if cur is None or v["created_at"] > cur["created_at"]:
            best[v["crate_id"]] = v

    names = {r["id"]: r["name"] for r in _rows(dump_dir, "crates.csv") if r["id"] in best}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for cid, v in sorted(best.items(), key=lambda kv: names.get(kv[0], "")):
            row = {
                "name": names[cid],
                "version": v["num"],
                "created_at": v["created_at"],
                "license": v["license"],
                "crate_size": int(v["crate_size"]),
            }
            f.write(json.dumps(row) + "\n")

    return len(best)


# --------------------------------------------------------------------------- fetch


def _crate_path(raw: Path, name: str, version: str) -> Path:
    return raw / "crates" / name[:2].lower() / f"{name}-{version}.crate"


def _download(raw: Path, row: dict[str, str]) -> bool:
    dest = _crate_path(raw, row["name"], row["version"])
    if dest.exists():
        return True

    url = f"https://static.crates.io/crates/{row['name']}/{row['name']}-{row['version']}.crate"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read(MAX_CRATE_BYTES * 4 + 1)

            if len(data) > MAX_CRATE_BYTES * 4:
                return False

            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)

            return True
        except OSError:
            time.sleep(2 * (attempt + 1))

    return False


def fetch(selected: Path, raw: Path, workers: int = 4, limit: int | None = None) -> tuple[int, int]:
    rows = [json.loads(line) for line in selected.open(encoding="utf-8")][:limit]
    ok = 0
    with ThreadPoolExecutor(workers) as pool:
        for i, good in enumerate(pool.map(lambda r: _download(raw, r), rows), 1):
            ok += good
            if i % 1000 == 0:
                print(f"[fetch] {i}/{len(rows)} ok={ok}", flush=True)

    return ok, len(rows)


# --------------------------------------------------------------------------- build


@dataclass
class CrateExample:
    name: str
    version: str
    spec: str
    skeleton: dict[str, str]  # path -> text (Cargo.toml + .rs files)
    solution: dict[str, str]  # path -> text (only the .rs files that changed)
    n_functions: int
    n_tests: int


_BAD_TOML = re.compile(r"^\s*(build\s*=|\[\[(bench|example|bin)\]\]|links\s*=)", re.M)
_NONEMPTY_DEPS = re.compile(
    r"^\[(?:target\.[^\]]*\.)?(?:dev-|build-)?dependencies[^\]]*\]\s*\n\s*[^\s\[]", re.M
)
_KEEP_DIRS = ("src/", "tests/")


def _read_crate(path: Path) -> dict[str, str] | None:
    """Text files of a .crate, paths relative to the crate root; None for unsafe archives."""
    files: dict[str, str] = {}
    try:
        with tarfile.open(path, "r:gz") as tar:
            for m in tar:
                parts = m.name.split("/", 1)
                if len(parts) != 2 or ".." in m.name.split("/") or m.name.startswith("/"):
                    return None
                if not m.isfile() or m.size > 200_000:
                    continue

                fh = tar.extractfile(m)
                if fh is None:
                    continue

                try:
                    files[parts[1]] = fh.read().decode("utf-8")
                except UnicodeDecodeError:
                    continue
    except (tarfile.TarError, OSError, EOFError):
        return None

    return files


def _readme(files: dict[str, str]) -> str:
    for p in files:
        if "/" not in p and p.lower().startswith("readme"):
            return files[p].strip()

    return ""


def build_crate(path: Path, name: str, version: str) -> CrateExample | None:
    from dataloaders.skeleton import strip_bodies  # tree-sitter: host-side only

    files = _read_crate(path)
    if files is None or "Cargo.toml" not in files or "build.rs" in files:
        return None

    toml = files["Cargo.toml"]
    if _BAD_TOML.search(toml) or _NONEMPTY_DEPS.search(toml):
        return None  # select() already dropped versions with deps; old crates keep empty headers

    rs = {p: t for p, t in files.items() if p.endswith(".rs") and p.startswith(_KEEP_DIRS)}
    if "src/lib.rs" not in rs or any(p.startswith("src/bin/") for p in rs):
        return None

    total = sum(len(t) for t in rs.values())
    if total > MAX_SOURCE_CHARS or total < 200:
        return None
    if any("unsafe" in t or "include_str!" in t or "include_bytes!" in t for t in rs.values()):
        return None  # unsafe fails the quality gate; include_* needs files we drop

    skeleton: dict[str, str] = {"Cargo.toml": toml}
    solution: dict[str, str] = {}
    spec: list[str] = []
    n_fn = n_tests = 0

    for p in sorted(rs):
        if p.startswith("tests/"):
            skeleton[p] = rs[p]
            n_tests += rs[p].count("#[test]")
            continue

        st = strip_bodies(rs[p], allow_mod_decl=True)
        if st is None:
            return None

        skeleton[p] = st.skeleton
        if st.skeleton != rs[p]:
            solution[p] = rs[p]

        spec += st.spec
        n_fn += st.n_functions
        n_tests += st.n_tests

    if n_fn == 0 or n_tests == 0:
        return None

    readme = _readme(files)
    if len(readme) > 4000:
        readme = readme[:4000] + "\n..."

    text = (f"# {name}\n\n{readme}\n\n" if readme else f"# {name}\n\n") + "\n".join(spec)
    if len(text.strip()) < 80:
        return None  # nothing to design from

    return CrateExample(name, version, text.strip(), skeleton, solution, n_fn, n_tests)


# Cargo needs a writable home; the sandbox has no network, so stay offline.
_ENV = "export CARGO_HOME=$PWD/.cargo-home CARGO_NET_OFFLINE=true CARGO_TERM_COLOR=never;"


def verify(ex: CrateExample, timeout: int = 180) -> bool:
    """In the sandbox: the skeleton type-checks (with tests) and the original passes ``cargo test``."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
    from sandbox import StepResult, get_backend

    files = {f"skel/{p}": t for p, t in ex.skeleton.items()}
    files |= {f"sol/{p}": t for p, t in ex.skeleton.items()}
    files |= {f"sol/{p}": t for p, t in ex.solution.items()}

    def run(cmd: str) -> list[str]:
        return ["sh", "-c", _ENV + cmd + " >log 2>&1; rc=$?; tail -20 log; exit $rc"]

    def steps(results: list[StepResult]) -> Iterator[list[str] | None]:
        yield run("cd skel && cargo check --tests -q")
        if not results[-1].ok:
            return

        yield run("cd sol && cargo test -q -- --test-threads=2")

    results = get_backend().run_job(files, steps, timeout=timeout)
    return len(results) == 2 and all(r.ok for r in results)


def build_all(
    selected: Path, raw: Path, out: Path, do_verify: bool, limit: int | None = None
) -> tuple[int, int]:
    rows = [json.loads(line) for line in selected.open(encoding="utf-8")]
    examples: list[CrateExample] = []
    for r in rows:
        path = _crate_path(raw, r["name"], r["version"])
        if path.exists():
            ex = build_crate(path, r["name"], r["version"])
            if ex is not None:
                examples.append(ex)
                if limit is not None and len(examples) >= limit:
                    break

    print(f"[build] {len(examples)} candidates from {len(rows)} selected", flush=True)
    if do_verify:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
        from sandbox import parallel_map

        oks = parallel_map(verify, examples)
        examples = [e for e, ok in zip(examples, oks) if ok]

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for e in examples:
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")

    return len(examples), len(rows)


# --------------------------------------------------------------------------- SFT

CODER_PROMPT = (
    "Write a Rust library crate for the requirements below: Cargo.toml and every source "
    "file, with doc comments and tests. Implement every function completely; do not leave "
    "placeholders such as `todo!()`. Use only the standard library (no dependencies). "
    "Output each file as a `=== path ===` line followed by its contents.\n\n"
    "Requirements:\n{spec}"
)
MIN_FUNCTIONS = 3  # smaller crates are mostly "hello world" uploads
PLACEHOLDER = re.compile(r"\b(?:todo|unimplemented)!\s*[(\[{]")
# Cargo.toml entries that say nothing about the code (and may hold names and mail addresses)
METADATA = {
    *("authors", "categories", "documentation", "exclude", "homepage", "include", "keywords"),
    *("license", "license-file", "metadata", "readme", "repository"),
}


def clean_manifest(text: str) -> str:
    """Cargo.toml without the generated header comment and the publishing metadata."""
    kept: list[str] = []
    entry: list[str] = []
    section = ""

    def finish() -> None:
        """Keep or drop the entry collected so far (it may span several lines)."""
        key = entry[0].split("=")[0].strip() if entry else ""
        if entry and not (section == "package" and key in METADATA):
            kept.extend(entry)

        entry.clear()

    for line in text.splitlines():
        if entry:  # inside a list or string that spans several lines
            entry.append(line)
        elif not line.strip() or line.lstrip().startswith("#"):
            continue
        elif line.startswith("["):
            section = line.strip("[] \t")
            if not _is_metadata_section(section):
                kept.extend(["", line] if kept else [line])

            continue
        elif _is_metadata_section(section):
            continue
        else:
            entry.append(line)

        if _is_complete("\n".join(entry)):
            finish()

    return "\n".join(kept) + "\n"


def _is_metadata_section(section: str) -> bool:
    return section == "badges" or section.startswith("package.metadata")


def _is_complete(entry: str) -> bool:
    try:
        tomllib.loads(entry)
    except tomllib.TOMLDecodeError:
        return False

    return True


def is_held_out(name: str, every: int = 20) -> bool:
    """Stable ~5% split by crate name: these crates are only used for evaluation."""
    return int(hashlib.sha256(name.encode()).hexdigest(), 16) % every == 0


def _fingerprint(text: str) -> str:
    return hashlib.md5("".join(text.split()).encode()).hexdigest()


def _hashes(ex: dict) -> list[str]:
    return [_fingerprint(t) for t in ex["solution"].values()]


def to_sft(
    src: Path, out_dir: Path, stack: Path | None = Path("data/skeleton/skeleton.jsonl")
) -> tuple[int, int]:
    """Write spec -> complete crate pairs; held-out crates go to ``eval.jsonl`` instead."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_train = n_eval = 0

    rows = [json.loads(x) for x in src.open(encoding="utf-8")]
    # Keep the eval set clean: no eval file may also appear in any training data.
    seen = Counter(h for ex in rows if not is_held_out(ex["name"]) for h in _hashes(ex))
    if stack is not None and stack.exists():
        seen.update(_fingerprint(json.loads(x)["solution"]) for x in stack.open(encoding="utf-8"))

    eval_hashes = {h for ex in rows if is_held_out(ex["name"]) for h in _hashes(ex)}
    used: set[str] = set()
    with (
        (out_dir / "coder.jsonl").open("w", encoding="utf-8", newline="\n") as train,
        (out_dir / "eval.jsonl").open("w", encoding="utf-8", newline="\n") as held_out,
    ):
        for ex in rows:
            hashes = _hashes(ex)
            if is_held_out(ex["name"]):
                if not any(h in seen for h in hashes):
                    held_out.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    n_eval += 1

                continue

            if any(h in eval_hashes or h in used for h in hashes):
                continue

            files = full_crate(ex)
            if ex["n_functions"] < MIN_FUNCTIONS or has_placeholder(files):
                continue

            used.update(hashes)
            pair = {
                "instruction": CODER_PROMPT.format(spec=ex["spec"]),
                "response": join_files(files),
            }
            train.write(json.dumps(pair, ensure_ascii=False) + "\n")
            n_train += 1

    return n_train, n_eval


def full_crate(ex: dict) -> dict[str, str]:
    """All files of the original crate, with a tidy Cargo.toml."""
    files: dict[str, str] = ex["skeleton"] | ex["solution"]
    return files | {"Cargo.toml": clean_manifest(files["Cargo.toml"])}


def has_placeholder(files: dict[str, str]) -> bool:
    return any(PLACEHOLDER.search(text) for name, text in files.items() if name.endswith(".rs"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Whole-crate examples from crates.io.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--dump", type=Path, default=RAW / "dump")
    s.add_argument("--cutoff", default=CUTOFF)
    fe = sub.add_parser("fetch")
    fe.add_argument("--workers", type=int, default=4)
    fe.add_argument("--limit", type=int, default=None)
    b = sub.add_parser("build")
    b.add_argument("--verify", action="store_true")
    b.add_argument("--limit", type=int, default=None)
    sub.add_parser("to_sft")

    for p in (s, fe, b):
        p.add_argument("--raw", type=Path, default=RAW)

    args = ap.parse_args(argv)
    selected = OUT / "selected.jsonl"
    if args.cmd == "select":
        print(f"[select] {select(args.dump, selected, args.cutoff)} crates -> {selected}")
    elif args.cmd == "fetch":
        ok, n = fetch(selected, args.raw, args.workers, args.limit)
        print(f"[fetch] {ok}/{n} downloaded -> {args.raw / 'crates'}")
    elif args.cmd == "build":
        n, total = build_all(selected, args.raw, OUT / "crates.jsonl", args.verify, args.limit)
        print(f"[build] {n} examples from {total} selected -> {OUT / 'crates.jsonl'}")
    else:
        n_train, n_eval = to_sft(OUT / "crates.jsonl", OUT)
        print(f"[to_sft] {n_train} train pairs, {n_eval} held-out crates -> {OUT}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
