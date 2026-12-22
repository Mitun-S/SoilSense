import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("leak_guard", ROOT / "tools" / "leak_guard.py")
leak_guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leak_guard)


def test_blocks_data_files(tmp_path):
    for name in ("bills.csv", "part-0.parquet", "model.joblib", "dump.zip"):
        f = tmp_path / name
        f.write_text("x")
        assert leak_guard.check([str(f)]), name


def test_blocks_ids_keys_env_and_big_files(tmp_path):
    ids = tmp_path / "notes.md"
    ids.write_text("row " + "SOL" + "1234567")
    key = tmp_path / "settings.py"
    key.write_text("api_key = '" + "a1" * 15 + "'")
    env = tmp_path / ".env"
    env.write_text("X=1")
    big = tmp_path / "big.txt"
    big.write_bytes(b"0" * 1_100_000)
    for f in (ids, key, env, big):
        assert leak_guard.check([str(f)]), f.name


def test_passes_clean_code(tmp_path):
    f = tmp_path / "ok.py"
    f.write_text("print('kWh per kWp')\nids = 'FAKE0000001'\n")
    assert leak_guard.check([str(f)]) == []
