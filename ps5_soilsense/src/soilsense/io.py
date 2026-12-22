"""Reading the three splits. Prints shapes only, never rows."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import schema
from .config import RunPaths, cfg


def _read_table(folder: Path) -> pd.DataFrame:
    if folder.is_file():
        return pd.read_parquet(folder)
    files = sorted(folder.rglob("*.parquet"))  # flat or partitioned layouts
    if not files:
        raise FileNotFoundError(f"no parquet files under {folder}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_split(paths: RunPaths, split: str) -> pd.DataFrame:
    table = cfg()["paths"]["table"]
    base = paths.data_dir / split
    candidates = [base / table, base / f"{table}.parquet", base]
    for cand in candidates:
        if cand.exists() and (cand.is_file() or any(cand.rglob("*.parquet"))):
            df = schema.coerce(_read_table(cand))
            schema.assert_schema(df, split)
            df["split"] = split
            return df
    raise FileNotFoundError(f"could not find {table} for split '{split}' under {paths.data_dir}")


def load_all(paths: RunPaths, verbose: bool = True) -> dict[str, pd.DataFrame]:
    out = {s: load_split(paths, s) for s in cfg()["data"]["splits"]}
    if verbose:
        for s, df in out.items():
            print(f"  {s:<5} rows={len(df):>6,}  consumers={df[schema.ID].nunique():>5,}")
    return out
