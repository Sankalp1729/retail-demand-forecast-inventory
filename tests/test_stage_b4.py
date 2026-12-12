import numpy as np
import pandas as pd
import pytest

from stage_b4 import add_year, croston_sba, inventory
from train import simulate


def test_last_year_uses_only_matching_days_already_observed():
    demand = pd.DataFrame({"sku": np.arange(400)}, index=pd.date_range("2009-01-01", periods=400))
    assert add_year(demand, 363, False).last_year.isna().all()
    assert add_year(demand, 364, False).last_year.tolist() == list(range(14))


def test_vectorized_inventory_matches_the_existing_one_buffer_simulator():
    n = 84
    frame = pd.DataFrame({"sku": (np.arange(n) % 8 + 1)}, index=pd.date_range("2020-01-01", periods=n))
    outputs = {day: pd.DataFrame({"seasonal_naive": np.tile(frame.iloc[day-7:day, 0], 2)})
               for day in range(56, n, 7)}
    rows, levels = inventory(frame, outputs, 56, n, "seasonal_naive", [0., 1.])
    for i, multiplier in enumerate([0., 1.]):
        expected, _ = simulate(frame, outputs, 56, n, "seasonal_naive", multiplier)
        assert all(rows[i][name] == pytest.approx(value) for name, value in expected.items())
        assert levels[:, i].mean() == pytest.approx(expected["average_daily_on_hand"])
    assert croston_sba(np.zeros((10, 1)), .1).tolist() == [0.]
