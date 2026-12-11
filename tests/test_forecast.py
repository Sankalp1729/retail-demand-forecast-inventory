import pandas as pd
from pandas.testing import assert_frame_equal

from train import examples


def test_features_do_not_read_future_units():
    base = pd.DataFrame({"test-sku": range(90)}, index=pd.date_range("2022-01-01", periods=90))
    changed = base.copy()
    changed.iloc[70:, 0] = 10000
    frame = examples(base, 70, include_target=False)
    assert_frame_equal(frame, examples(changed, 70, include_target=False))
    assert frame["seasonal_naive"].tolist() == list(range(63, 70)) * 2
