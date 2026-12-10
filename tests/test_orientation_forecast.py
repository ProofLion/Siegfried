"""Checks for quaternion forecasts and their separate error accounting."""

import csv
from pathlib import Path

import numpy as np
import pytest

from evaluation import evaluate, forecast, rotation_error_deg, select_origins
from orientation_forecast import predict_angular_velocity, predict_gdf
from results import compare_forecasts, compare_orientation_forecasts, save_results, summarize


def z_rotation(angle_degrees):
    half_angle = np.radians(angle_degrees) / 2
    return np.array([np.cos(half_angle), 0, 0, np.sin(half_angle)])


def physical_error(prediction, truth):
    return rotation_error_deg(np.r_[np.zeros(3), prediction], np.r_[np.zeros(3), truth])


@pytest.mark.parametrize("mode", ["direct", "recursive"])
def test_constant_angular_velocity_recovers_known_tumble_with_sign_flips(mode):
    history = np.array([z_rotation(angle) for angle in (160, 170, 180, 190)])
    history[::2] *= -1
    predictions = forecast(history, predict_angular_velocity, 3, 5, mode)
    assert physical_error(predictions[-1], z_rotation(220)) < 1e-5
    np.testing.assert_allclose(np.linalg.norm(predictions, axis=1), 1)


def test_gdf_fits_local_vectors_and_preserves_stationary_orientation():
    calls = []

    def local_forecast(history, horizon, dt):
        calls.append(history.copy())
        assert horizon == 5
        assert dt == 5
        return np.array([0, 0, np.radians(50)])

    history = np.array([z_rotation(angle) for angle in (150, 160, 170, 180)])
    history[1] *= -1
    result = predict_gdf(history, 5, 5, rotation_vector_forecast=local_forecast)
    np.testing.assert_allclose(calls[0][:, 2], np.radians([-30, -20, -10, 0]), atol=1e-12)
    assert physical_error(result, z_rotation(230)) < 1e-5

    stationary = np.array([z_rotation(50), -z_rotation(50), z_rotation(50)])
    result = predict_gdf(stationary, 5, 5, rotation_vector_forecast=local_forecast)
    assert physical_error(result, z_rotation(50)) < 1e-5
    assert len(calls) == 1


def test_gdf_reports_forecast_outside_local_rotation_chart():
    history = np.array([z_rotation(angle) for angle in (5, 10, 15)])
    with pytest.raises(ValueError, match="leaves the local rotation chart"):
        predict_gdf(history, 3, 5, rotation_vector_forecast=lambda *args: [0, 0, np.pi])


def frames_with_rotations(angles):
    return [
        {"image_path": Path(f"frame{index}.png"),
         "pose": np.r_[index, 2 * index, 3 * index, z_rotation(angle)]}
        for index, angle in enumerate(angles)
    ]


def settings_for(run="gdf", orientation=False):
    return {
        "run": run, "forecast_orientation": orientation, "history": 3,
        "horizons": [1, 2], "mode": "direct", "start_index": 0,
        "samples": 1, "stride": 1, "trajectory": "roe1", "domain": "synthetic",
    }


def linear_forecast(history, horizon, dt):
    return history[-1] + horizon * (history[-1] - history[-2])


def test_orientation_failure_keeps_position_rows_and_does_not_use_future_images():
    frames = frames_with_rotations([170, 190, 0, 10, 20])
    observed = []

    def cnn(path):
        index = int(path.stem.removeprefix("frame"))
        observed.append(index)
        return np.r_[frames[index]["pose"][:3], z_rotation(0)]

    baseline_rows = evaluate(frames, 5, settings_for(run="compare"), linear_forecast, cnn)
    observed.clear()
    rows = evaluate(frames, 5, settings_for(run="compare", orientation=True), linear_forecast, cnn)
    assert sorted(observed) == [0, 1, 2]
    assert [row for row in rows if row["task"] != "orientation_forecast"] == baseline_rows
    angles = [row for row in rows if row["task"] == "orientation_forecast"]
    assert len(angles) == 12
    assert all(row["position_error_m"] is None and row["pred_x"] is None for row in angles)
    assert all(row["target_index"] == 2 + row["horizon_frames"] for row in angles)
    assert not any(row["comparison_included"] for row in angles)
    failed = [row for row in angles if row["status"] == "failed"]
    assert len(failed) == 2
    assert all(row["method"] == "gdf" and "local rotation chart" in row["error"] for row in failed)
    assert compare_forecasts(rows) == compare_forecasts(baseline_rows)
    assert not compare_orientation_forecasts(rows)


def test_angular_results_export_degrees_separately(tmp_path):
    frames = frames_with_rotations([0, 10, 20, 30, 40])
    settings = settings_for(orientation=True)
    settings["output_dir"] = tmp_path
    rows = evaluate(frames, 5, settings, linear_forecast)
    angles = [row for row in summarize(rows) if row["task"] == "orientation_forecast"]
    assert all(row["included"] == 1 and row["mean_position_error_m"] is None for row in angles)
    assert all(row["mean_rotation_error_deg"] < 1e-5 for row in angles if row["method"] == "gdf")

    folder, _ = save_results(rows, settings, 5)
    with (folder / "orientation_comparisons.csv").open() as csv_file:
        angle_pairs = list(csv.DictReader(csv_file))
    with (folder / "comparisons.csv").open() as csv_file:
        position_pairs = list(csv.DictReader(csv_file))
    assert len(angle_pairs) == 6
    assert all(row["matched_cases"] == "1" and "a_mean_error_deg" in row for row in angle_pairs)
    assert all("a_mean_error_m" in row for row in position_pairs)
    assert (folder / "orientation_errors.png").is_file()


def test_cnn_only_flag_is_rejected_before_inference():
    with pytest.raises(ValueError, match="--forecast-orientation requires"):
        select_origins(5, settings_for(run="cnn", orientation=True))
