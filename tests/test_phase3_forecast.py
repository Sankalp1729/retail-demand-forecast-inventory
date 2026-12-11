import numpy as np
import pandas as pd
import pytest

from phase3_forecast import MODELS, equal_service, evaluation_frame, interval_radii, tsb, validation_choice


def test_expected_fill_uses_same_demand_for_both_discrete_policies():
    rows = [
        {"demand_units": 100, "multiplier": 1, "unit_fill_rate": .82, "average_daily_on_hand": 20},
        {"demand_units": 100, "multiplier": 2, "unit_fill_rate": .93, "average_daily_on_hand": 42},
        {"demand_units": 100, "multiplier": 3, "unit_fill_rate": .82, "average_daily_on_hand": 24},
    ]
    assert validation_choice(rows)["multiplier"] == 2
    matched = equal_service(rows)
    assert matched["lower"]["multiplier"] == 1
    assert matched["expected_fill_rate"] == pytest.approx(.90)
    assert matched["expected_average_daily_on_hand"] == pytest.approx(36)
    assert equal_service(rows, target=.95)["status"] == "target_not_bracketed"


def test_tsb_updates_occurrence_during_zero_sales():
    history = np.array([[0, 0], [10, 0], [0, 0], [0, 0]])
    assert tsb(history).tolist() == pytest.approx([4.05, 0])


def test_mase_scale_is_based_on_history_and_intervals_use_validation():
    history = pd.DataFrame({"sku": np.arange(70)}, index=pd.date_range("2022-01-01", periods=70))
    forecasts = {56: pd.DataFrame({"date": history.index[56:], "sku": "sku", "lead_day": range(1, 15),
                                  **{name: np.arange(56, 70) - 2 for name in MODELS}})}
    validation = evaluation_frame(history, forecasts, 56, 70)
    assert validation["scale"].tolist() == [7] * 14
    assert interval_radii(validation) == {name: {"sku": 2} for name in MODELS}
