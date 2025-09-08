import os

import numpy as np
import pandas as pd
import pytest

from fbt import data

FIXTURE = os.path.join(os.path.dirname(__file__), "data", "french_sample.csv")


@pytest.fixture
def daily():
    return data.parse_french_csv(open(FIXTURE).read())


def test_parse_scales_percent_and_strips_names(daily):
    assert list(daily.columns) == ["Agric", "Food", "Soda"]
    assert daily.loc["2020-01-30", "Agric"] == pytest.approx(0.01)
    assert daily.loc["2020-01-30", "Food"] == pytest.approx(-0.02)


def test_missing_codes_become_nan(daily):
    assert np.isnan(daily.loc["2020-01-30", "Soda"])
    eq = data.parse_french_csv(open(FIXTURE).read(), data.EQUAL_WEIGHTED)
    assert np.isnan(eq.iloc[0]["Soda"]) and len(eq) == 1  # stops at the end of the block


def test_unknown_section_raises():
    with pytest.raises(ValueError):
        data.parse_french_csv(open(FIXTURE).read(), "nope")


def test_monthly_compounding_and_partial_months(daily):
    m = data.to_monthly(daily)
    assert m.loc["2020-01-31", "Agric"] == pytest.approx(1.01 * 1.02 - 1)
    assert np.isnan(m.loc["2020-01-31", "Soda"])  # no data in January at all
    assert m.loc["2020-02-29", "Soda"] == pytest.approx(1.03 * 1.01 - 1)
    assert list(m.index) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-29")]
