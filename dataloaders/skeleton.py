"""Build training examples (requirements -> complete code) from human-written Rust files.

Source: The Stack (pre-2023 GitHub, human-written). The rows are single files,
so we keep files that stand alone:

- they have unit tests (``#[cfg(test)]`` with ``#[test]``) and doc comments;
- they import only ``std`` / ``core`` / ``alloc`` / ``crate`` / ``self`` / ``super``;
- they have no out-of-line ``mod name;`` declarations.

For each file we emit:

- ``spec``: the requirements, which the model sees. The module docs (``//!``) plus every
  documented item's doc comment with its kind and name, without signatures.
- ``solution``: the original file, which the model must produce.
- ``skeleton``: the original file with every non-test function body replaced by
  ``todo!()``. Only used to check that the file can be taken apart and compiled.

Usage:
    python -m dataloaders.skeleton --verify --out data/skeleton/skeleton.jsonl [--limit N]
    python -m dataloaders.skeleton --out data/skeleton/skeleton.jsonl --to_sft data/skeleton
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq
import tree_sitter_rust
from tree_sitter import Language, Node, Parser

from agent.answer import CODER_PROMPT, STD_ONLY, has_placeholder, write_answer

RUST = Language(tree_sitter_rust.language())
ALLOWED_ROOTS = {"std", "core", "alloc", "self", "super"}


def _todo_body(indent: int) -> bytes:
    pad = b" " * indent
    return b"{\n" + pad + b"    todo!()\n" + pad + b"}"


ITEM_KINDS = {
    "function_item": "fn",
    "struct_item": "struct",
    "enum_item": "enum",
    "trait_item": "trait",
    "type_item": "type",
    "const_item": "const",
    "impl_item": "impl",
    "mod_item": "mod",
}
_USE_ROOT = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?use\s+:?:?([A-Za-z_][A-Za-z0-9_]*)", re.M)
_TOP_SUPER = re.compile(r"^(?:pub\s+)?use\s+super::", re.M)
_EXTERN_CRATE = re.compile(r"^\s*extern\s+crate\s+(\w+)", re.M)


@dataclass
class Example:
    hexsha: str
    spec: str
    skeleton: str
    solution: str
    n_functions: int
    n_tests: int


def quick_filter(src: str, min_size: int = 400, max_size: int = 16_000) -> bool:
    """Cheap text checks before parsing."""
    if not (min_size <= len(src) <= max_size):
        return False
    if "#[cfg(test)]" not in src or "#[test]" not in src or "///" not in src:
        return False
    if "unsafe" in src or "macro_rules!" in src:
        return False
    if "crate::" in src or _TOP_SUPER.search(src):
        return False  # refers to other files of the crate

    roots = set(_USE_ROOT.findall(src)) | set(_EXTERN_CRATE.findall(src))
    return roots <= ALLOWED_ROOTS


def _is_test_module(node: Node) -> bool:
    """A ``mod`` preceded by ``#[cfg(test)]``."""
    prev = node.prev_named_sibling
    while prev is not None and prev.type == "attribute_item":
        if prev.text is not None and b"cfg(test)" in prev.text:
            return True

        prev = prev.prev_named_sibling

    return False


def _doc_before(node: Node) -> list[str]:
    """Outer doc comments (``///``) directly above an item, skipping attributes."""
    lines: list[str] = []
    prev = node.prev_sibling
    while prev is not None and prev.type in {"line_comment", "attribute_item"}:
        text = (prev.text or b"").decode("utf-8", "replace")
        if prev.type == "line_comment":
            if not text.startswith("///"):
                break

            lines.append(text[3:].strip())

        prev = prev.prev_sibling

    return lines[::-1]


def _name(node: Node) -> str:
    if node.type == "impl_item":
        trait = node.child_by_field_name("trait")
        ty = node.child_by_field_name("type")
        parts = [p.text.decode() for p in (trait, ty) if p is not None and p.text is not None]

        return " for ".join(parts)

    name = node.child_by_field_name("name")
    return name.text.decode() if name is not None and name.text is not None else "?"


def _walk(node: Node, in_test: bool = False) -> Iterator[tuple[Node, bool]]:
    for child in node.named_children:
        test = in_test or (child.type == "mod_item" and _is_test_module(child))
        yield child, test
        if child.type in {"mod_item", "impl_item", "trait_item", "declaration_list"}:
            yield from _walk(child, test)


@dataclass
class Stripped:
    skeleton: str
    spec: list[str]
    n_functions: int
    n_tests: int


def strip_bodies(src: str, allow_mod_decl: bool = False) -> Stripped | None:
    """Replace non-test function bodies with ``todo!()``; None if the file does not parse.

    ``allow_mod_decl`` keeps files with ``mod foo;`` (fine inside a whole crate).
    """
    data = src.encode("utf-8")
    tree = Parser(RUST).parse(data)
    root = tree.root_node

    if root.has_error:
        return None

    bodies: list[tuple[int, int, int]] = []
    spec: list[str] = []
    module_doc = [
        (c.text or b"").decode("utf-8", "replace")[3:].strip()
        for c in root.children
        if c.type == "line_comment" and (c.text or b"").startswith(b"//!")
    ]

    if module_doc:
        spec.append("\n".join(module_doc))

    n_tests = 0
    for node, in_test in _walk(root):
        if node.type == "mod_item" and node.child_by_field_name("body") is None:
            if allow_mod_decl:
                continue

            return None  # `mod foo;` refers to another file

        if in_test:
            if node.type == "function_item":
                n_tests += 1

            continue

        if node.type in ITEM_KINDS:
            doc = _doc_before(node)
            if doc:
                spec.append(f"{ITEM_KINDS[node.type]} {_name(node)}: " + " ".join(doc))

        if node.type == "function_item":
            body = node.child_by_field_name("body")
            if body is not None:
                bodies.append((body.start_byte, body.end_byte, node.start_point[1]))

    out = bytearray()
    last = 0
    for start, end, indent in sorted(bodies):
        if start < last:
            continue  # nested fn inside a replaced body

        out += data[last:start] + _todo_body(indent)
        last = end

    out += data[last:]
    return Stripped(out.decode("utf-8"), spec, len(bodies), n_tests)


def build(src: str, hexsha: str = "") -> Example | None:
    """Return an example, or None when the file does not fit."""
    if not quick_filter(src):
        return None

    st = strip_bodies(src)
    if st is None or not st.n_functions or st.n_tests == 0 or len(st.spec) < 2:
        return None

    return Example(
        hexsha=hexsha,
        spec="\n".join(st.spec),
        skeleton=st.skeleton,
        solution=src,
        n_functions=st.n_functions,
        n_tests=st.n_tests,
    )


def verify(ex: Example, timeout: int = 60) -> bool:
    """In the sandbox: the skeleton type-checks and the original's tests pass."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
    from sandbox import StepResult, get_backend

    files = {"skel.rs": ex.skeleton, "sol.rs": ex.solution}
    rustc = ["rustc", "--edition", "2021", "-A", "warnings", "--test"]

    def steps(results: list[StepResult]) -> Iterator[list[str] | None]:
        yield [*rustc, "--emit=metadata", "skel.rs", "-o", "skel.rmeta"]
        if not results[-1].ok:
            return

        yield [*rustc, "sol.rs", "-o", "sol"]
        if not results[-1].ok:
            return

        yield ["./sol", "--test-threads=1"]

    results = get_backend().run_job(files, steps, timeout=timeout)
    return len(results) == 3 and all(r.ok for r in results)


def iter_examples(pattern: str, limit: int | None) -> Iterator[Example]:
    count = 0
    for path in sorted(glob.glob(pattern)):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=["hexsha", "content"], batch_size=2048):
            for sha, src in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                ex = build(src, sha)
                if ex is None:
                    continue

                yield ex
                count += 1
                if limit is not None and count >= limit:
                    return


# The files come without a manifest; as a crate they need this one.
MANIFEST = """[package]
name = "module"
version = "0.1.0"
edition = "2021"
"""


def to_sft(src: Path, out_dir: Path) -> int:
    """Write spec -> complete crate pairs (instruction/response).

    Only crates that pass ``cargo test`` are kept: some examples in doc comments do not
    compile, which the earlier check of the bare file does not notice.
    """
    from agent.run import check_in_sandbox
    from sandbox import parallel_map

    examples: list[tuple[str, dict[str, str]]] = []
    for line in src.open(encoding="utf-8"):
        example = json.loads(line)
        files = {"Cargo.toml": MANIFEST, "src/lib.rs": example["solution"]}
        if not has_placeholder(files):
            examples.append((example["spec"], files))

    passed = parallel_map(lambda example: check_in_sandbox(example[1]).ok, examples)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "coder.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for (spec, files), ok in zip(examples, passed):
            if ok:
                pair = {
                    "instruction": CODER_PROMPT.format(spec=spec, libraries=STD_ONLY),
                    "response": write_answer(files),
                }
                out.write(json.dumps(pair, ensure_ascii=False) + "\n")

    return sum(passed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract skeleton/spec pairs from The Stack.")
    ap.add_argument("--data", default="data/the-stack-rust-clean/data/train-*.parquet")
    ap.add_argument("--out", type=Path, default=Path("data/skeleton/skeleton.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify", action="store_true", help="keep only sandbox-verified examples")
    ap.add_argument("--to_sft", type=Path, default=None, help="convert --out into SFT files here")
    args = ap.parse_args(argv)

    if args.to_sft is not None:
        n = to_sft(args.out, args.to_sft)
        print(f"{n} training pairs -> {args.to_sft / 'coder.jsonl'}")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = rejected = 0
    examples = iter_examples(args.data, args.limit)

    if args.verify:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
        from sandbox import parallel_map

        def checked() -> Iterator[Example]:
            nonlocal rejected
            chunk: list[Example] = []
            for ex in source:
                chunk.append(ex)
                if len(chunk) == 64:
                    for e, ok in zip(chunk, parallel_map(verify, chunk)):
                        rejected += not ok
                        if ok:
                            yield e

                    chunk = []

            for e, ok in zip(chunk, parallel_map(verify, chunk)):
                rejected += not ok
                if ok:
                    yield e

        source = examples
        examples = checked()

    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")
            n += 1
            if n % 1000 == 0:
                print(f"{n} examples", flush=True)

    print(f"done: {n} examples -> {args.out} (rejected by sandbox: {rejected})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
