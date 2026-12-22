from soilsense import audit


def test_install_lag_is_learned(twin):
    lag, acc = audit.best_install_lag(twin["splits"]["train"])
    assert -2 <= lag <= 3 and acc > 0.95
