import pandas as pd
import pytest

from soilsense import schema


def test_contract_has_24_columns_and_three_withheld():
    assert len(schema.COLUMNS) == 24
    assert schema.WITHHELD_IN_TEST == {schema.TARGET, schema.TARGET_KVAH, schema.GROSS}
    assert len(schema.expected_columns("test")) == 21


def test_coerce_types_without_changing_values():
    df = pd.DataFrame({"cons_code": [" X1 "], "sol_inst_pack": ["3.3"], "pstng_date_new": ["2026-05-10"],
                       "tot_exp_units_kwh": [12]})
    out = schema.coerce(df)
    assert out.loc[0, "cons_code"] == "X1"
    assert out["sol_inst_pack"].dtype == "float64" and out.loc[0, "sol_inst_pack"] == 3.3
    assert pd.api.types.is_datetime64_any_dtype(out["pstng_date_new"])


def test_assert_schema_rejects_missing_and_leaked_columns(twin):
    train = twin["splits"]["train"]
    schema.assert_schema(train, "train")
    with pytest.raises(schema.SchemaError):
        schema.assert_schema(train.drop(columns=[schema.EXPORT]), "train")
    with pytest.raises(schema.SchemaError):
        schema.assert_schema(train, "test")  # test must not carry the target
    bad = train.copy()
    bad.loc[bad.index[0], schema.ID] = pd.NA
    with pytest.raises(schema.SchemaError):
        schema.assert_schema(bad, "train")
