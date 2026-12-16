import numpy as np
import pandas as pd
import pytest

from battery_rl.data import parse_payload, synthetic_prices, to_hourly_local


def test_parse_flat_api_response():
    payload = {"unix_seconds": [1704067200, 1704070800, 1704074400], "price": [10.5, None, 12.0]}
    series = parse_payload(payload)
    assert list(series) == [10.5, 12.0]
    assert str(series.index[0]) == "2024-01-01 00:00:00+00:00"


def test_parse_envelope_api_response():
    payload = {
        "data": [
            {"timestamp": "2024-01-01T00:00:00Z", "values": [10.5]},
            {"timestamp": "2024-01-01T01:00:00Z", "values": {"price": 11.0}},
        ]
    }
    assert list(parse_payload(payload)) == [10.5, 11.0]


def test_unknown_api_response_is_an_error():
    with pytest.raises(ValueError):
        parse_payload({"surprise": 1})


def test_every_local_day_has_24_hours_across_daylight_saving_changes():
    index = pd.date_range("2024-03-25", "2024-11-05", freq="1h", tz="UTC")
    series = pd.Series(np.arange(len(index), dtype=float), index=index)
    local = to_hourly_local(series, "Europe/Prague")
    assert len(local) % 24 == 0 and not local.isna().any()
    assert (local.groupby(local.index.date).size() == 24).all()
    assert local.index[0].hour == 0 and local.index[-1].hour == 23


def test_quarter_hour_prices_are_averaged_to_hourly():
    index = pd.date_range("2025-10-01", periods=96 * 3, freq="15min", tz="UTC")
    series = pd.Series(np.tile([0.0, 10.0, 20.0, 30.0], 24 * 3), index=index)
    local = to_hourly_local(series, "Europe/Prague")
    assert np.allclose(local, 15.0)


def test_short_gaps_are_interpolated_and_long_gaps_reuse_the_previous_day():
    """A 2-hour gap is a straight line; every hour of a 12-hour gap copies yesterday."""
    index = pd.date_range("2024-01-01", periods=24 * 6, freq="1h", tz="UTC")
    daily_shape = 50 + 30 * np.sin(2 * np.pi * np.arange(24) / 24)  # not a straight line
    series = pd.Series(np.tile(daily_shape, 6), index=index)
    short_gap, long_gap = index[50:52], index[80:92]
    local = to_hourly_local(series.drop(short_gap).drop(long_gap), "Europe/Prague")
    assert not local.isna().any()

    utc = local.copy()
    utc.index = utc.index.tz_localize("Europe/Prague").tz_convert("UTC")
    for t in long_gap:
        assert utc[t] == pytest.approx(utc[t - pd.Timedelta(hours=24)])
    before, after = series[index[49]], series[index[52]]
    assert utc[short_gap[0]] == pytest.approx(before + (after - before) / 3)
    assert utc[short_gap[1]] == pytest.approx(before + 2 * (after - before) / 3)


def test_synthetic_prices_are_reproducible():
    a = synthetic_prices("2024-01-01", "2024-01-31", seed=5)
    b = synthetic_prices("2024-01-01", "2024-01-31", seed=5)
    pd.testing.assert_series_equal(a, b)
