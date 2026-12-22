# Installs the pre-commit hook that runs tools/leak_guard.py before every commit.
$root = git rev-parse --show-toplevel
$hook = Join-Path $root ".git/hooks/pre-commit"
@'
#!/bin/sh
PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY="python"
"$PY" tools/leak_guard.py || exit 1
'@ | Set-Content -NoNewline -Encoding ascii $hook
Write-Host "pre-commit hook installed at $hook"
