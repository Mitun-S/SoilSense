"""Refuse to commit anything that could be challenge data.

Runs as a git pre-commit hook and in CI. It blocks:
  * tabular data, model and archive files (.parquet, .csv, .feather, .pkl, .joblib, .zip, ...)
  * secrets files (.env) and anything under a data/ folder
  * any text that contains a masked consumer id (SOL followed by 7 digits)
  * any text that assigns an API key value
  * any staged file larger than 1 MB

Usage:
  python tools/leak_guard.py            # check staged files (pre-commit)
  python tools/leak_guard.py --all      # check every tracked file (CI)
  python tools/leak_guard.py PATH ...   # check the given files
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

BLOCKED_SUFFIXES = {".parquet", ".csv", ".tsv", ".feather", ".arrow", ".pkl", ".pickle", ".joblib", ".nc",
                    ".xlsx", ".xls", ".zip", ".gz", ".7z", ".tar", ".rar", ".db", ".duckdb", ".sqlite",
                    ".h5", ".hdf5", ".npy", ".npz"}
BLOCKED_NAMES = {".env"}
ID_PATTERN = re.compile(rb"SOL\d{7}")
KEY_PATTERN = re.compile(rb"(?i)(api[-_]?key|DATA_GOV_IN_KEY)\s*[=:]\s*[\"']?[A-Za-z0-9]{20,}")
MAX_BYTES = 1_000_000
# files allowed to mention the id pattern because they define the check itself
ALLOWED_PATTERN_FILES = {"tools/leak_guard.py", "ps5_soilsense/tests/test_leak_guard.py"}


def _git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def check(paths: list[str]) -> list[str]:
    problems: list[str] = []
    for p in paths:
        path = Path(p)
        rel = p.replace("\\", "/")
        if not path.is_file():
            continue
        if path.name in BLOCKED_NAMES or rel.startswith("data/") or "/data/" in rel:
            problems.append(f"{rel}: secrets and data folders never go into the repository")
            continue
        if path.suffix.lower() in BLOCKED_SUFFIXES:
            problems.append(f"{rel}: data file type {path.suffix} is not allowed in the repository")
            continue
        size = path.stat().st_size
        if size > MAX_BYTES:
            problems.append(f"{rel}: {size / 1e6:.1f} MB is over the 1 MB limit")
            continue
        if rel in ALLOWED_PATTERN_FILES:
            continue
        blob = path.read_bytes()
        if ID_PATTERN.search(blob):
            problems.append(f"{rel}: contains a masked consumer id")
        if KEY_PATTERN.search(blob):
            problems.append(f"{rel}: looks like it contains an API key")
    return problems


def main(argv: list[str]) -> int:
    if not argv or argv[0] == "--all":
        import os
        os.chdir(_git("rev-parse", "--show-toplevel")[0])  # git paths are relative to the top level
    if argv and argv[0] == "--all":
        paths = _git("ls-files")
    elif argv:
        paths = argv
    else:
        paths = _git("diff", "--cached", "--name-only", "--diff-filter=ACM")
    problems = check(paths)
    for msg in problems:
        print(f"leak_guard: {msg}")
    if problems:
        print("leak_guard: commit blocked. Keep challenge data outside the repository.")
        return 1
    print(f"leak_guard: {len(paths)} file(s) checked, clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
