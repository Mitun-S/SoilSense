"""Consumer-grouped folds and the sealed validation split."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import schema
from .config import RunPaths, cfg


def consumer_folds(df: pd.DataFrame, n_folds: int | None = None, seed: int | None = None) -> np.ndarray:
    """Fold id per row; every consumer sits in exactly one fold (no household in train and test)."""
    n_folds = n_folds or cfg()["model"]["n_folds"]
    rng = np.random.default_rng(cfg()["seed"] if seed is None else seed)
    ids = np.array(sorted(df[schema.ID].astype(str).unique()), dtype=object)
    rng.shuffle(ids)
    fold_of = {cid: k % n_folds for k, cid in enumerate(ids)}
    return df[schema.ID].astype(str).map(fold_of).to_numpy()


def leakage(df_a: pd.DataFrame, df_b: pd.DataFrame) -> int:
    return len(set(df_a[schema.ID].astype(str)) & set(df_b[schema.ID].astype(str)))


class SealedValidation:
    """The validation split is scored once. A second scoring needs force=True and is recorded."""

    def __init__(self, paths: RunPaths):
        self.stamp = paths.reports / "VAL_OPENED.json"
        # the synthetic twin has no secret to protect, so re-runs are allowed (and still recorded)
        self.strict = paths.mode == "real"

    def _history(self) -> list:
        return json.loads(self.stamp.read_text(encoding="utf-8")) if self.stamp.exists() else []

    def check(self, force: bool = False) -> None:
        """Refuse before any validation row is scored if the split was already opened."""
        history = self._history()
        if history and not force and self.strict:
            raise RuntimeError(
                "The validation split has already been scored "
                f"({history[-1]['opened_at']}). Re-scoring after seeing results is how leaks happen; "
                "pass --force only if the code changed for reasons unrelated to the validation score."
            )

    def record(self, force: bool = False, note: str = "") -> dict:
        """Write the stamp once the scores exist (a run that crashed before scoring revealed nothing)."""
        history = self._history()
        history.append({"opened_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "forced": bool(force or (history and not self.strict)), "note": note})
        self.stamp.parent.mkdir(parents=True, exist_ok=True)
        self.stamp.write_text(json.dumps(history, indent=2), encoding="utf-8")
        return {"times_opened": len(history), "history": history}

    def open(self, force: bool = False, note: str = "") -> dict:
        self.check(force)
        return self.record(force, note)
