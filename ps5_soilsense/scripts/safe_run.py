"""Run one real-data step and print only whether it worked.

    python scripts/safe_run.py audit          # python -m soilsense.audit
    python scripts/safe_run.py pipeline       # python -m soilsense.pipeline
    python scripts/safe_run.py deck           # build/CodersnextDoor_Stage2_P5.pdf (exit 3: check the layout)
    python scripts/safe_run.py note           # build/CodersnextDoor_Stage2_Technical_Note.pdf

Everything the step prints goes to reports/real/logs/<step>.log on this machine. The terminal shows
OK or FAILED and, on failure, the exception type and the file:line of our own code where it happened,
never the message (a message can quote a value from the data). This is what we share outside the team.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
STEPS = {"audit": ["-m", "soilsense.audit"], "pipeline": ["-m", "soilsense.pipeline"],
         "physics": ["-m", "soilsense.validate_physics"],
         "challenge": ["-m", "soilsense.challenger"], "adopt": ["-m", "soilsense.pipeline", "--adopt"],
         "checks": ["-m", "soilsense.deep_checks"], "deck": ["scripts/build_deck.py"], "note": ["scripts/build_note.py"]}
FRAME = re.compile(r'File "([^"]*soilsense[^"]*)", line (\d+), in (\w+)')
EXC = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning))\b", re.M)


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        print(f"usage: safe_run.py {{{'|'.join(STEPS)}}} [extra args]")
        return 2
    step = sys.argv[1]
    logs = PKG / "reports" / "real" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / (f"{step}_rehearsal.log" if "--rehearse" in sys.argv else f"{step}.log")
    env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8")
    t0 = datetime.now()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run([sys.executable, *STEPS[step], *sys.argv[2:]], cwd=PKG, env=env,
                            stdout=fh, stderr=subprocess.STDOUT).returncode
    secs = (datetime.now() - t0).total_seconds()
    if rc == 0:
        print(f"{step}: OK ({secs:.0f}s). Full log kept locally: {log.relative_to(PKG)}")
        return 0
    text = log.read_text(encoding="utf-8", errors="replace")
    frames = [f"{Path(f).name}:{ln} in {fn}" for f, ln, fn in FRAME.findall(text)]
    exc = EXC.findall(text)
    print(f"{step}: FAILED (exit {rc}, {secs:.0f}s)")
    print("  exception: " + (exc[-1] if exc else "unknown"))
    for fr in frames[-6:]:
        print("  at " + fr)
    print(f"  full log (stays on this machine): {log.relative_to(PKG)}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
