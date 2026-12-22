#!/bin/sh
# Linux or macOS: sh start_app.sh
set -e
cd "$(dirname "$0")/ps5_soilsense"
command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; PATH="$HOME/.local/bin:$PATH"; }
if [ ! -f .venv-app/ready ]; then
  uv venv --python 3.12 .venv-app
  uv pip install --python .venv-app/bin/python -r requirements-app.txt
  uv pip install --python .venv-app/bin/python --no-deps -e .
  touch .venv-app/ready
fi
(sleep 8; { command -v open >/dev/null && open http://localhost:8501; } || xdg-open http://localhost:8501 || true) >/dev/null 2>&1 &
echo "Opening SoilSense at http://localhost:8501  (Ctrl+C stops it)"
exec .venv-app/bin/python -m streamlit run app/main.py --server.port 8501 --server.headless true --server.address localhost
