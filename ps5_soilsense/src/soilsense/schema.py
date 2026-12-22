"""Column contract for the rooftop_solar_monthly table (from the challenge data dictionary)."""
from __future__ import annotations

import pandas as pd

ID = "cons_code"
POSTING = "pstng_date_new"
NET_METER_DATE = "net_sol_met_date"
GEN_METER_DATE = "gen_sol_met_date"
TARGET = "tot_sol_gen_units_kwh"
TARGET_KVAH = "tot_sol_gen_units_kvh"
GROSS = "gross_cons_units"
IMPORT = "tot_imp_units_kwh"
EXPORT = "tot_exp_units_kwh"
CAPACITY = "sol_inst_pack"

COLUMNS: dict[str, str] = {
    "cons_code": "string",
    "circle": "string",
    "division": "string",
    "volt_lvl": "float",
    "sub_division": "string",
    "section": "string",
    "ucrate_cat": "string",
    "new_kva_kw_load_md": "float",
    "net_sol_met_date": "datetime",
    "gen_sol_met_date": "datetime",
    "phase_supply_type": "string",
    "bill_load": "float",
    "sanc_load": "float",
    "sol_inst_pack": "float",
    "mru": "string",
    "portion": "string",
    "pstng_date_new": "datetime",
    "tot_sol_gen_units_kwh": "float",
    "tot_sol_gen_units_kvh": "float",
    "tot_imp_units_kwh": "float",
    "tot_imp_units_kvh": "float",
    "tot_exp_units_kwh": "float",
    "tot_exp_units_kvh": "float",
    "gross_cons_units": "float",
}
WITHHELD_IN_TEST = {TARGET, TARGET_KVAH, GROSS}
CATEGORICAL = ["circle", "division", "sub_division", "section", "ucrate_cat", "phase_supply_type", "mru", "portion"]


class SchemaError(ValueError):
    pass


def expected_columns(split: str) -> list[str]:
    cols = list(COLUMNS)
    if split == "test":
        cols = [c for c in cols if c not in WITHHELD_IN_TEST]
    return cols


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Cast columns to the contract types without changing values."""
    out = df.copy()
    for col, kind in COLUMNS.items():
        if col not in out.columns:
            continue
        if kind == "datetime":
            out[col] = pd.to_datetime(out[col], errors="coerce")
        elif kind == "float":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        else:
            out[col] = out[col].astype("string").str.strip()
    return out


def assert_schema(df: pd.DataFrame, split: str) -> None:
    need = set(expected_columns(split))
    missing = sorted(need - set(df.columns))
    if missing:
        raise SchemaError(f"{split}: missing columns {missing}")
    if split == "test":
        leaked = sorted(WITHHELD_IN_TEST & set(df.columns))
        if leaked:
            raise SchemaError(f"test split unexpectedly contains target columns {leaked}")
    if df[ID].isna().any():
        raise SchemaError(f"{split}: {int(df[ID].isna().sum())} rows without a consumer id")
