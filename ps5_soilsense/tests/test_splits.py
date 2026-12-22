import json

import pytest

from soilsense import schema, splits
from soilsense.config import RunPaths


def test_folds_keep_each_home_whole(cleaned):
    tr = cleaned["train"]
    f = splits.consumer_folds(tr, n_folds=5, seed=1)
    per_home = tr.assign(f=f).groupby(schema.ID)["f"].nunique()
    assert (per_home == 1).all()
    assert set(f) == set(range(5))
    assert (splits.consumer_folds(tr, 5, 1) == f).all()


def test_sealed_validation_refuses_a_second_look_on_real_data(tmp_path):
    sv = splits.SealedValidation(RunPaths("synthetic"))
    sv.stamp, sv.strict = tmp_path / "VAL_OPENED.json", True
    first = sv.open(note="first")
    assert first["times_opened"] == 1
    with pytest.raises(RuntimeError):
        sv.open()
    again = sv.open(force=True, note="code fix")
    assert again["times_opened"] == 2
    hist = json.loads(sv.stamp.read_text())
    assert hist[1]["forced"] is True


def test_synthetic_reruns_are_recorded_not_blocked(tmp_path):
    sv = splits.SealedValidation(RunPaths("synthetic"))
    sv.stamp = tmp_path / "VAL_OPENED.json"
    sv.open()
    assert sv.open()["times_opened"] == 2


def test_real_mode_needs_the_data_folder(monkeypatch):
    monkeypatch.delenv("SOILSENSE_DATA", raising=False)
    with pytest.raises(RuntimeError):
        _ = RunPaths("real").data_dir
    with pytest.raises(ValueError):
        RunPaths("prod")
