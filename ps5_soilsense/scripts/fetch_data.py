"""Download the challenge data to a folder OUTSIDE the repository and point SOILSENSE_DATA at it.

    python scripts/fetch_data.py --manifest "<manifest link from the portal>" --dest D:\\soilsense_data

The link is read from --manifest or the SOILSENSE_MANIFEST environment variable; it is never written
to disk. Downloads resume where they stopped. Only file names and sizes are printed.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=os.environ.get("SOILSENSE_MANIFEST"))
    ap.add_argument("--dest", default=r"D:\soilsense_data")
    ap.add_argument("--statement", default="statement_5", help="only files under this folder")
    a = ap.parse_args()
    if not a.manifest:
        print("give --manifest or set SOILSENSE_MANIFEST")
        return 2
    dest = Path(a.dest).resolve()
    if REPO in dest.parents or dest == REPO:
        print("refusing: the data folder must be outside the repository")
        return 2
    files = requests.get(a.manifest, timeout=60).json()["files"]
    files = [f for f in files if f["path"].replace("\\", "/").startswith(a.statement + "/")]
    if not files:
        print(f"this link has no files under {a.statement}/")
        return 1
    total = sum(f["size"] for f in files)
    print(f"{len(files)} files, {total / 1e6:.1f} MB -> {dest}")
    for f in files:
        out = dest / f["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        have = out.stat().st_size if out.exists() else 0
        if have >= f["size"]:
            print(f"  have  {f['path']}")
            continue
        with requests.get(f["url"], headers={"Range": f"bytes={have}-"}, stream=True, timeout=120) as r:
            r.raise_for_status()
            mode = "ab" if r.status_code == 206 else "wb"
            with open(out, mode) as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        print(f"  got   {f['path']} ({f['size'] / 1e6:.1f} MB)")
    data_dir = dest / a.statement
    if a.statement != "statement_5":       # other problems must not change where this one looks for its data
        print(f"saved to {data_dir}")
        return 0
    if sys.platform == "win32":
        subprocess.run(["setx", "SOILSENSE_DATA", str(data_dir)], check=False, capture_output=True)
    print(f"SOILSENSE_DATA -> {data_dir} (open a new terminal to pick it up)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
