"""Run a step on the challenge records and print only whether it worked.

    python scripts/safe_run.py run | deck

The full output stays in reports/real/logs. On failure: the exception type and our own file:line, never its message.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = {"run": ["-m", "trafolife.run"], "deck": ["scripts/build_deck.py"]}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        print(__doc__)
        return 2
    log = ROOT / "reports" / "real" / "logs" / f"{sys.argv[1]}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8")
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run([sys.executable, *STEPS[sys.argv[1]], *sys.argv[2:]], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc == 0:
        print(f"{sys.argv[1]}: OK")
        return 0
    text = log.read_text(encoding="utf-8", errors="replace")
    exc = re.findall(r"^([A-Za-z_][\w.]*(?:Error|Exception))\b", text, re.M)
    print(f"{sys.argv[1]}: FAILED (exit {rc}), {exc[-1] if exc else 'unknown'}")
    for f, ln, fn in re.findall(r'File "([^"]*trafolife[^"]*)", line (\d+), in (\w+)', text)[-5:]:
        print(f"  at {Path(f).name}:{ln} in {fn}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
