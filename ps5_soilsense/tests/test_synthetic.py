import numpy as np
import pandas as pd

from soilsense import schema, splits, synthetic


def test_splits_follow_the_contract(twin):
    for name, df in twin["splits"].items():
        schema.assert_schema(df, name)
    assert not (schema.WITHHELD_IN_TEST & set(twin["splits"]["test"].columns))


def test_splits_are_disjoint_by_consumer(twin):
    s = twin["splits"]
    assert splits.leakage(s["train"], s["val"]) == 0
    assert splits.leakage(s["train"], s["test"]) == 0
    assert splits.leakage(s["val"], s["test"]) == 0
    n = sum(d[schema.ID].nunique() for d in s.values())
    assert n == 120
    assert abs(s["train"][schema.ID].nunique() / n - 0.70) < 0.02


def test_ids_are_obviously_fake(all_rows):
    assert all_rows[schema.ID].str.startswith("FAKE").all()


def test_same_seed_same_twin():
    a, _ = synthetic.generate(n_consumers=20, seed=3)
    b, _ = synthetic.generate(n_consumers=20, seed=3)
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])


def test_physical_rules_hold(twin):
    tr = twin["splits"]["train"].merge(twin["hidden"], on=schema.ID)
    g, e, i = tr[schema.TARGET], tr[schema.EXPORT], tr[schema.IMPORT]
    assert (i >= 0).all() and (e >= 0).all() and (g >= 0).all()
    ok = ~tr["faulty"] & (g > 0)
    assert (e[ok] <= g[ok] + 1e-6).all()                      # export never above generation
    post = g > 0
    net = (i - e).clip(lower=0).round()
    assert (tr.loc[post, schema.GROSS] - net[post]).abs().max() <= 1   # gross is the net form after install
    before = tr[schema.POSTING] < tr["install_true"]
    assert (g[before] == 0).all()                              # nothing generated before the net meter


def test_quirks_are_present(all_rows, twin):
    assert all_rows[schema.POSTING].isna().sum() == 18
    pack = all_rows.groupby(schema.ID)[schema.CAPACITY].first()
    assert (pack == 0).mean() > 0.15 and (pack == 1.0).mean() > 0.08
    tr = twin["splits"]["train"]
    assert ((tr[schema.TARGET] == 0) & (tr[schema.EXPORT] > 0)).any()   # export billed, generation not read
    assert np.isclose(tr[schema.TARGET_KVAH], 0).all()
