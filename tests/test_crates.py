import io
import tarfile

import pytest

from dataloaders.crates import build_crate, join_files, license_ok, split_files, verify

LIB = """//! Small math helpers.

/// Adds two numbers.
pub fn add(a: i32, b: i32) -> i32 {
    a + b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds() {
        assert_eq!(add(2, 3), 5);
    }
}
"""
TOML = '[package]\nname = "mathy"\nversion = "0.1.0"\nedition = "2021"\n'


def _crate(tmp_path, files: dict[str, str]):
    path = tmp_path / "mathy-0.1.0.crate"
    with tarfile.open(path, "w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"mathy-0.1.0/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    return path


def test_file_format_roundtrip_and_license():
    files = {"Cargo.toml": TOML, "src/lib.rs": LIB}
    assert split_files(join_files(files)) == files
    assert license_ok("MIT OR Apache-2.0") and not license_ok("GPL-3.0") and not license_ok("")


def test_build_crate_skeleton(tmp_path):
    readme = "Mathy: tiny helpers for adding numbers, used to test the crate pipeline."
    ex = build_crate(
        _crate(tmp_path, {"Cargo.toml": TOML, "src/lib.rs": LIB, "README.md": readme}),
        "mathy",
        "0.1.0",
    )
    assert ex is not None and ex.n_functions == 1 and ex.n_tests == 1
    assert "todo!()" in ex.skeleton["src/lib.rs"] and "a + b" not in ex.skeleton["src/lib.rs"]
    assert ex.solution == {"src/lib.rs": LIB} and "Mathy" in ex.spec


def test_build_crate_rejects_dependencies(tmp_path):
    toml = TOML + '\n[dependencies]\nserde = "1"\n'
    assert (
        build_crate(_crate(tmp_path, {"Cargo.toml": toml, "src/lib.rs": LIB}), "mathy", "0.1.0")
        is None
    )


@pytest.mark.docker
def test_verify_in_sandbox(tmp_path):
    readme = "Mathy: tiny helpers for adding numbers, used to test the crate pipeline."
    ex = build_crate(
        _crate(tmp_path, {"Cargo.toml": TOML, "src/lib.rs": LIB, "README.md": readme}),
        "mathy",
        "0.1.0",
    )
    assert ex is not None and verify(ex)
    ex.solution["src/lib.rs"] = LIB.replace("a + b", "a - b")
    assert not verify(ex)


def test_build_crate_allows_empty_dependency_header(tmp_path):
    toml = TOML + "\n[dependencies]\n\n[dev-dependencies]\n"
    files = {"Cargo.toml": toml, "src/lib.rs": LIB, "README.md": "Mathy adds numbers. " * 5}
    assert build_crate(_crate(tmp_path, files), "mathy", "0.1.0") is not None
