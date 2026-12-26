"""Ensure project text files are UTF-8 encoded without BOMs."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEXT_SUFFIXES = {
    ".css",
    ".example",
    ".html",
    ".js",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
TEXT_NAMES = {".gitignore"}
EXCLUDED_DIRECTORIES = {
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
}


def test_project_text_files_are_utf8_without_bom() -> None:
    failures: list[str] = []

    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(
            excluded in path.parts
            for excluded in EXCLUDED_DIRECTORIES
        ):
            continue
        if path.suffix not in TEXT_SUFFIXES and path.name not in TEXT_NAMES:
            continue

        raw = path.read_bytes()
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            failures.append(str(path.relative_to(PROJECT_ROOT)))
            continue

        if raw.startswith(b"\xef\xbb\xbf"):
            failures.append(
                f"{path.relative_to(PROJECT_ROOT)} (UTF-8 BOM)"
            )

    assert failures == [], "Non-UTF-8 text files: " + ", ".join(failures)
