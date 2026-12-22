"""Configuration loading and run-mode paths (S0)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

PKG_ROOT = Path(__file__).resolve().parents[2]  # ps5_soilsense/
CONFIG_DIR = PKG_ROOT / "config"
MODES = ("synthetic", "real")


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def cfg() -> dict:
    return load_yaml("soilsense.yaml")


def tariff() -> dict:
    return load_yaml("tariff_2026_27.yaml")


def locations() -> dict:
    return load_yaml("locations.yaml")


@dataclass(frozen=True)
class RunPaths:
    """All outputs of one run mode live under artifacts/<mode>, reports/<mode>, predictions/<mode>."""

    mode: str
    tag: str = ""          # "rehearsal" keeps a trial run's outputs apart from the real ones

    @property
    def _leaf(self) -> str:
        return f"{self.mode}_{self.tag}" if self.tag else self.mode

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")

    @property
    def artifacts(self) -> Path:
        return PKG_ROOT / cfg()["paths"]["artifacts"] / self._leaf

    @property
    def reports(self) -> Path:
        return PKG_ROOT / cfg()["paths"]["reports"] / self._leaf

    @property
    def figs(self) -> Path:
        return self.reports / "figs"

    @property
    def predictions(self) -> Path:
        return PKG_ROOT / cfg()["paths"]["predictions"] / self._leaf

    @property
    def app(self) -> Path:
        return self.artifacts / "app"

    @property
    def data_dir(self) -> Path:
        if self.mode == "synthetic":
            return PKG_ROOT / cfg()["paths"]["artifacts"] / "synthetic_data"
        env = cfg()["paths"]["data_env"]
        root = os.environ.get(env)
        if not root:
            raise RuntimeError(
                f"Set the {env} environment variable to the statement_5 data folder "
                f"(for example: setx {env} D:\\soilsense_data\\statement_5), then open a new terminal."
            )
        return Path(root)

    def ensure(self) -> RunPaths:
        for p in (self.artifacts, self.reports, self.figs, self.predictions, self.app):
            p.mkdir(parents=True, exist_ok=True)
        return self


def weather_cache() -> Path:
    override = os.environ.get("SOILSENSE_WEATHER_CACHE")
    p = Path(override) if override else PKG_ROOT / cfg()["paths"]["weather_cache"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def offline() -> bool:
    return os.environ.get("SOILSENSE_OFFLINE", "0") == "1"


def write_parquet_atomic(df, path: Path) -> None:
    """Write to a temporary file and rename, so an interrupted run never leaves a half-written cache."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    df.to_parquet(tmp)
    os.replace(tmp, path)


def read_parquet_cache(path: Path):
    """Read a cache file; a corrupt one is deleted and None returned so the caller rebuilds it."""
    import pandas as pd

    path = Path(path)
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        path.unlink(missing_ok=True)
        return None
