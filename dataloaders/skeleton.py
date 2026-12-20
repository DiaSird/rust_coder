"""Build designer / implementer training examples from human-written Rust files.

Source: The Stack (pre-2023 GitHub, human-written). The rows are single files,
so we keep files that stand alone:

- they have unit tests (``#[cfg(test)]`` with ``#[test]``) and doc comments;
- they import only ``std`` / ``core`` / ``alloc`` / ``crate`` / ``self`` / ``super``;
- they have no out-of-line ``mod name;`` declarations.

For each file we emit:

- ``spec``: what the designer sees. The module docs (``//!``) plus every
  documented item's doc comment with its kind and name, without signatures.
- ``skeleton``: what the designer must produce. The original file with every
  non-test function body replaced by ``todo!()``; types, signatures, docs and
  tests are kept.
- ``solution``: the original file. The implementer turns the skeleton into it.

Usage:
    python -m dataloaders.skeleton --out data/skeleton/skeleton.jsonl [--limit N]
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


DESIGNER_PROMPT = (
    "Design a single-file Rust module for the requirements below. Write all types, "
    "signatures, doc comments and unit tests; leave every non-test function body as "
    "`todo!()`. Use only the standard library.\n\nRequirements:\n{spec}"
)
IMPLEMENTER_PROMPT = (
    "Implement every `todo!()` in this Rust module so that all tests pass. Keep the "
    "signatures, docs and tests unchanged. Return the whole file.\n\n```rust\n{skeleton}```"
)


def to_sft(src: Path, out_dir: Path) -> tuple[int, int]:
    """Split verified examples into designer.jsonl and implementer.jsonl (instruction/response)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with (
        src.open(encoding="utf-8") as f,
        (out_dir / "designer.jsonl").open("w", encoding="utf-8", newline="\n") as d,
        (out_dir / "implementer.jsonl").open("w", encoding="utf-8", newline="\n") as m,
    ):
        for line in f:
            ex = json.loads(line)
            d.write(
                json.dumps(
                    {
                        "instruction": DESIGNER_PROMPT.format(spec=ex["spec"]),
                        "response": f"```rust\n{ex['skeleton']}```",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            m.write(
                json.dumps(
                    {
                        "instruction": IMPLEMENTER_PROMPT.format(skeleton=ex["skeleton"]),
                        "response": f"```rust\n{ex['solution']}```",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            n += 1

    return n, n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract skeleton/spec pairs from The Stack.")
    ap.add_argument("--data", default="data/the-stack-rust-clean/data/train-*.parquet")
    ap.add_argument("--out", type=Path, default=Path("data/skeleton/skeleton.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify", action="store_true", help="keep only sandbox-verified examples")
    ap.add_argument("--to_sft", type=Path, default=None, help="convert --out into SFT files here")
    args = ap.parse_args(argv)

    if args.to_sft is not None:
        n, _ = to_sft(args.out, args.to_sft)
        print(f"{n} designer / implementer pairs -> {args.to_sft}")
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
