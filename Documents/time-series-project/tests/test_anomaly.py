import numpy as np
import pandas as pd
import pytest

from ts_forecasting.evaluation.anomaly import (
    detect_error_anomalies,
    summarize_anomalies,
)


def make_forecast(errors, start="2025-01-01"):
    predicted = np.full(len(errors), 60.0)
    return pd.DataFrame({
        "date": pd.date_range(start, periods=len(errors), freq="D"),
        "actual": predicted + np.asarray(errors, dtype=float),
        "predicted_value": predicted,
    })


NORMAL = [1.0, -1.2, 0.8, -0.5, 1.1, -0.9, 0.3, -0.2, 0.7, -1.0]


def test_normal_errors_are_not_flagged():
    flagged = detect_error_anomalies(make_forecast(NORMAL))

    assert not flagged["is_anomaly"].any()
    assert (flagged["direction"] == "").all()


def test_a_large_error_is_flagged_with_its_direction():
    errors = NORMAL[:5] + [25.0] + NORMAL[5:] + [-30.0]
    flagged = detect_error_anomalies(make_forecast(errors))

    hits = flagged[flagged["is_anomaly"]]
    assert hits["error"].tolist() == [25.0, -30.0]
    assert hits["direction"].tolist() == ["under", "over"]  # actual above / below


def test_error_is_actual_minus_predicted():
    flagged = detect_error_anomalies(make_forecast(NORMAL))

    assert flagged["error"].tolist() == pytest.approx(NORMAL)
    assert flagged["abs_error"].tolist() == pytest.approx(np.abs(NORMAL))


def test_large_errors_cannot_hide_by_inflating_the_scale():
    # With mean/std, three huge errors would raise the std and escape detection.
    errors = NORMAL + [40.0, 45.0, 50.0]
    flagged = detect_error_anomalies(make_forecast(errors))

    assert flagged["is_anomaly"].sum() == 3


def test_higher_threshold_flags_fewer_days():
    errors = NORMAL + [6.0, 12.0, 30.0]
    data = make_forecast(errors)

    loose = detect_error_anomalies(data, threshold=2.0)["is_anomaly"].sum()
    strict = detect_error_anomalies(data, threshold=8.0)["is_anomaly"].sum()

    assert loose > strict >= 1


def test_constant_error_has_no_anomalies():
    flagged = detect_error_anomalies(make_forecast([2.0] * 8))

    assert not flagged["is_anomaly"].any()
    assert (flagged["robust_z"] == 0).all()


def test_one_different_error_among_identical_ones_is_flagged():
    flagged = detect_error_anomalies(make_forecast([2.0] * 8 + [9.0]))

    assert flagged["is_anomaly"].tolist() == [False] * 8 + [True]
    assert np.isinf(flagged["robust_z"].iloc[-1])


def test_days_without_actual_values_are_skipped():
    data = make_forecast(NORMAL + [30.0])
    data.loc[0, "actual"] = np.nan
    data["horizon_step"] = range(1, len(data) + 1)  # extra columns are kept

    flagged = detect_error_anomalies(data)

    assert len(flagged) == len(NORMAL)
    assert flagged["is_anomaly"].sum() == 1
    assert "horizon_step" in flagged.columns


def test_input_is_not_modified():
    data = make_forecast(NORMAL)
    before = data.copy()

    detect_error_anomalies(data)

    pd.testing.assert_frame_equal(data, before)


def test_missing_columns_are_reported():
    with pytest.raises(ValueError, match="Missing columns"):
        detect_error_anomalies(make_forecast(NORMAL).drop(columns="actual"))


def test_too_few_scored_days_are_rejected():
    with pytest.raises(ValueError, match="At least 5"):
        detect_error_anomalies(make_forecast([1.0, 2.0, 3.0]))


@pytest.mark.parametrize("threshold", [0, -1, float("nan"), float("inf"), True, "3"])
def test_invalid_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match="Threshold"):
        detect_error_anomalies(make_forecast(NORMAL), threshold=threshold)


def test_summary_lists_the_flagged_dates():
    flagged = detect_error_anomalies(make_forecast(NORMAL + [40.0]))

    summary = summarize_anomalies(flagged)

    assert summary == {"n_days": 11, "n_anomalies": 1, "share": 1 / 11,
                       "dates": ["2025-01-11"]}
