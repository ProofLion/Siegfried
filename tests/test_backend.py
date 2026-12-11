"""Small integration checks; no SHIRT images, CNN weights, or training needed."""

import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from evaluation import evaluate, position_error_m, rotation_error_deg, select_origins
import main
import model_adapters
from results import compare_forecasts, save_results, summarize
from technical_report import NvidiaSmiSampler, complexity_estimates


@pytest.fixture
def frames():
    return [
        {"image_path": Path(f"frame{index}.png"),
         "pose": np.array([index, 2 * index, 3 * index, 1, 0, 0, 0], dtype=float)}
        for index in range(20)
    ]


@pytest.fixture
def settings(tmp_path):
    return {
        "run": "compare", "history": 3, "horizons": [1, 2], "mode": "direct",
        "start_index": 0, "samples": 3, "stride": 1,
        "trajectory": "roe1", "domain": "synthetic", "checkpoint": Path("unused.pt"),
        "output_dir": tmp_path / "outputs",
    }


def moving_gdf(history, steps_ahead, dt_seconds):
    assert history.shape == (3, 3)
    return history[-1] + np.array([1, 2, 3]) * steps_ahead


def fake_cnn(path):
    index = int(path.stem.removeprefix("frame"))
    return np.array([index + 0.5, 2 * index, 3 * index, 1, 0, 0, 0])


def test_metrics_use_meters_and_sign_invariant_normalized_rotations():
    truth = np.array([0, 0, 0, 2, 0, 0, 0], dtype=float)
    guess = np.array([3, 4, 0, -3, 0, 0, 0], dtype=float)
    assert position_error_m(guess, truth) == pytest.approx(5)
    assert rotation_error_deg(guess, truth) == pytest.approx(0)
    guess[3:] = [0, 4, 0, 0]
    assert rotation_error_deg(guess, truth) == pytest.approx(180)
    guess[3:] = [1, 1, 0, 0]
    assert rotation_error_deg(guess, truth) == pytest.approx(90)
    guess[3:] = 0
    with pytest.raises(ValueError, match="zero quaternion"):
        rotation_error_deg(guess, truth)


def test_adapter_uses_independent_scalar_filters(monkeypatch):
    instances = []

    class ScalarFilter:
        def __init__(self, base, residual, window_size):
            assert window_size == 3
            instances.append(self)

        def update(self, value):
            assert value.shape == (3, 1)
            self.values = value[:, 0]

        def predict(self, steps_ahead, returns_cumsum):
            assert returns_cumsum
            return np.array([[self.values[-1] + steps_ahead]])

    monkeypatch.setattr(model_adapters, "GDF", ScalarFilter)
    history = np.array([[1, 10, 100], [2, 20, 200], [3, 30, 300]])
    np.testing.assert_allclose(model_adapters.predict_gdf(history, 2, 5), [5, 32, 302])
    model_adapters.predict_gdf(history, 1, 5)
    assert len(instances) == 6  # No state shared between coordinates or calls.
    np.testing.assert_array_equal(instances[0].values, [1, 2, 3])


def test_coupled_adapter_passes_one_vector_history(monkeypatch):
    history = np.arange(15, dtype=float).reshape(5, 3)
    models = []

    class MatrixFilter:
        def __init__(self, base, residual, window_size):
            assert window_size == 5
            assert base is not residual
            models.append(self)

        def update(self, values):
            np.testing.assert_array_equal(values, history)

        def predict(self, steps_ahead, returns_cumsum):
            assert steps_ahead == 2
            assert not returns_cumsum
            return np.array([[15.0, 16.0, 17.0]])

    monkeypatch.setattr(model_adapters, "GDF", MatrixFilter)
    np.testing.assert_array_equal(model_adapters.predict_coupled_gdf(history, 2, 5), [15, 16, 17])
    assert len(models) == 1


@pytest.mark.parametrize("mode", ["direct", "recursive"])
def test_compare_separates_tasks_and_reuses_only_observed_images(frames, settings, mode):
    settings["mode"] = mode
    calls = []

    def cnn(path):
        calls.append(path)
        return fake_cnn(path)

    rows = evaluate(frames, 5, settings, gdf_predict=moving_gdf, cnn_estimate=cnn)
    assert len(rows) == 27  # 3 current poses + 3 windows * 2 horizons * 4 forecasts.
    assert sorted(path.stem for path in calls) == [f"frame{i}" for i in range(5)]
    assert all(row["status"] == "ok" and row["comparison_included"] for row in rows)
    assert all(row["position_error_m"] == pytest.approx(0) for row in rows if row["method"] == "gdf")
    assert all(row["position_error_m"] == pytest.approx(0.5) for row in rows if row["method"] == "cnn_gdf")
    assert all(row["horizon_frames"] == 0 for row in rows if row["task"] == "pose_estimation")
    assert all(row["rotation_error_deg"] is None for row in rows if row["task"] == "forecast")
    for row in rows:
        assert row["target_index"] == row["origin_index"] + row["horizon_frames"]
        assert row["horizon_seconds"] == row["horizon_frames"] * 5


def test_model_failures_are_recorded_and_common_cases_match(frames, settings):
    def sometimes_fails(history, steps_ahead, dt_seconds):
        if history[-1, 0] == 2:
            raise FloatingPointError("example numerical failure")
        return moving_gdf(history, steps_ahead, dt_seconds)

    rows = evaluate(frames, 5, settings, gdf_predict=sometimes_fails, cnn_estimate=fake_cnn)
    failed = [row for row in rows if row["status"] == "failed"]
    assert len(failed) == 2
    assert all(row["method"] == "gdf" and row["pred_x"] is None for row in failed)
    assert all("example numerical failure" in row["error"] for row in failed)
    first_window = [row for row in rows if row["task"] == "forecast" and row["origin_index"] == 2]
    assert all(not row["comparison_included"] for row in first_window)
    assert any(row["status"] == "ok" for row in first_window)  # Baseline successes remain in raw data.
    for row in summarize(rows):
        if row["task"] == "forecast":
            assert row["included"] == 2 and row["excluded"] == 1


def test_failed_cnn_images_are_cached(frames, settings):
    calls = []

    def cnn(path):
        calls.append(path)
        if path.stem == "frame1":
            raise ValueError("unreadable image")
        return fake_cnn(path)

    rows = evaluate(frames, 5, settings, gdf_predict=moving_gdf, cnn_estimate=cnn)
    assert calls.count(Path("frame1.png")) == 1
    assert any("unreadable image" in row["error"] for row in rows)


def test_nonfinite_predictions_are_failures_not_zero_errors(frames, settings):
    settings["run"] = "gdf"
    rows = evaluate(frames, 5, settings, gdf_predict=lambda *args: np.full(3, np.nan))
    assert all(row["position_error_m"] is None for row in rows if row["method"] == "gdf")
    assert all(row["included"] == 0 for row in summarize(rows))


def test_cnn_only_needs_no_future_labels(frames, settings):
    settings.update(run="cnn", samples=1, horizons=[100])
    rows = evaluate(frames[:3], 5, settings, cnn_estimate=fake_cnn)
    assert len(rows) == 1 and rows[0]["target_index"] == 2


def test_invalid_selection_is_rejected_before_inference(frames, settings):
    settings["samples"] = 100
    with pytest.raises(ValueError, match="exceed"):
        evaluate(frames, 5, settings)
    settings.update(samples=1, history=2)
    with pytest.raises(ValueError, match="at least three"):
        select_origins(len(frames), settings)


def test_cli_checks_bounds_before_loading_checkpoint(monkeypatch, frames):
    monkeypatch.setattr(main, "load_trajectory", lambda *args: (frames, 5))
    monkeypatch.setattr(main, "make_cnn_estimator", lambda *args: pytest.fail("Must check bounds first"))
    with pytest.raises(SystemExit) as error:
        main.main(["--run", "compare", "--samples", "100"])
    assert error.value.code == 2


def test_cli_checks_coupled_history_before_loading_checkpoint(monkeypatch, frames, capsys):
    monkeypatch.setattr(main, "load_trajectory", lambda *args: (frames, 5))
    monkeypatch.setattr(main, "make_cnn_estimator", lambda *args: pytest.fail("Must check history first"))
    with pytest.raises(SystemExit) as error:
        main.main(["--run", "combined", "--gdf-model", "coupled", "--history", "4"])
    assert error.value.code == 2
    assert "at least five frames" in capsys.readouterr().err


def test_missing_checkpoint_has_readable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="CNN checkpoint not found"):
        model_adapters.make_cnn_estimator(tmp_path / "missing.pt")


def test_exports_include_metrics_settings_and_headless_figures(frames, settings, monkeypatch):
    rows = evaluate(frames, 5, settings, gdf_predict=moving_gdf, cnn_estimate=fake_cnn)
    folder, summary = save_results(rows, settings, 5)
    assert len(list(csv.DictReader((folder / "predictions.csv").open()))) == len(rows)
    assert len(list(csv.DictReader((folder / "summary.csv").open()))) == len(summary)
    metadata = json.loads((folder / "run.json").read_text())
    assert metadata["result_type"] == "development_diagnostic"
    assert metadata["settings"]["checkpoint"] == "unused.pt"
    for name in ("cnn_errors.png", "forecast_errors.png", "forecast_example.png"):
        with Image.open(folder / name) as image:
            assert image.width > 0 and image.height > 0

    # A second run creates another folder rather than overwriting the first.
    monkeypatch.setattr("results.save_figures", lambda *args: None)
    second, _ = save_results(rows, settings, 5)
    assert folder != second and (folder / "summary.csv").is_file()


def test_all_failed_comparisons_export_na_and_empty_figures(frames, settings):
    settings.update(run="gdf", samples=1)
    rows = evaluate(frames, 5, settings, gdf_predict=lambda *args: np.full(3, np.nan))
    folder, summary = save_results(rows, settings, 5)
    assert all(row["mean_position_error_m"] is None for row in summary)
    assert (folder / "forecast_errors.png").is_file()
    assert (folder / "forecast_example.png").is_file()


def test_auto_batches_unique_cnn_images_and_records_timing(frames, settings):
    class BatchCNN:
        def __init__(self):
            self.batches = []

        def predict_many(self, paths):
            self.batches.append([path for path in paths])
            return np.array([fake_cnn(path) for path in paths])

        def synchronize(self):
            pass

    settings["batch_size"] = 2
    estimator = BatchCNN()
    timings = {}
    rows = evaluate(frames, 5, settings, gdf_predict=moving_gdf,
                    cnn_estimate=estimator, timings=timings)
    assert [len(batch) for batch in estimator.batches] == [2, 2, 1]
    assert [path.stem for batch in estimator.batches for path in batch] == [
        "frame0", "frame1", "frame2", "frame3", "frame4"
    ]
    assert timings["cnn_images_requested"] == 5
    assert timings["cnn_inference_seconds"] >= 0
    assert all(row["status"] == "ok" for row in rows)


def test_failed_cnn_batch_is_reported_and_retried_per_image(frames, settings):
    class BatchCNN:
        def predict_many(self, paths):
            raise RuntimeError("batch unavailable")

        def __call__(self, path):
            return fake_cnn(path)

        def synchronize(self):
            pass

    messages = []
    timings = {}
    rows = evaluate(frames, 5, settings, gdf_predict=moving_gdf,
                    cnn_estimate=BatchCNN(), progress=messages.append, timings=timings)
    assert timings["cnn_batch_fallbacks"] == 1
    assert timings["cnn_batch_fallback_errors"] == ["RuntimeError: batch unavailable"]
    assert any("retrying images individually" in message for message in messages)
    assert all(row["status"] == "ok" for row in rows)


def test_cnn_batch_adapter_uses_existing_model_on_selected_device(tmp_path, monkeypatch):
    import torch

    class TinyModel(torch.nn.Module):
        def forward(self, images):
            pose = torch.tensor([1, 2, 3, 1, 0, 0, 0], dtype=torch.float32)
            return pose.unsqueeze(0).repeat(len(images), 1)

    def load_image(path, image_size):
        assert image_size == (2, 2)
        return torch.ones((1, 1, 2, 2))

    saved = {
        "image_size": (2, 2),
        "pos_mean": torch.zeros(3),
        "pos_std": torch.ones(3),
    }
    monkeypatch.setitem(
        sys.modules, "pose_estimator",
        SimpleNamespace(load_image=load_image, load_saved_model=lambda path: (TinyModel(), saved)),
    )
    monkeypatch.setattr(model_adapters, "resolve_device", lambda requested: torch.device("cpu"))
    checkpoint = tmp_path / "pose_model.pt"
    checkpoint.touch()
    estimator = model_adapters.make_cnn_estimator(checkpoint, "cpu")

    poses = estimator.predict_many(["one.png", "two.png"])
    np.testing.assert_allclose(poses, [[1, 2, 3, 1, 0, 0, 0]] * 2)
    np.testing.assert_allclose(estimator("one.png"), [1, 2, 3, 1, 0, 0, 0])
    assert estimator.device.type == "cpu"
    assert estimator.memory_usage()["status"] == "not_applicable"


def test_device_resolution_has_explicit_cuda_failure(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert model_adapters.resolve_device("auto").type == "cpu"
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        model_adapters.resolve_device("cuda")
    with pytest.raises(ValueError, match="device must be"):
        model_adapters.resolve_device("tpu")


def test_gpu_power_sampler_marks_unsupported_telemetry_unavailable():
    sampler = NvidiaSmiSampler(enabled=True)
    sampler.executable = None
    sampler.start()

    report = sampler.stop()
    assert report["status"] == "unavailable"
    assert "nvidia-smi is not available" in report["reason"]


def test_paired_comparisons_count_wins_ties_and_relative_error():
    rows = []
    for origin, error_a, error_b in ((0, 1.0, 3.0), (1, 1.0, 1.0), (2, 2.5, 2.0)):
        for method, error in (("cnn_gdf", error_a), ("gdf", error_b)):
            rows.append({
                "task": "forecast", "mode": "direct", "horizon_frames": 5,
                "origin_index": origin, "target_index": origin + 5, "method": method,
                "comparison_included": True, "position_error_m": error,
            })

    comparison = compare_forecasts(rows)[0]
    assert comparison["matched_cases"] == 3
    assert comparison["a_wins"] == 1
    assert comparison["b_wins"] == 1
    assert comparison["ties"] == 1
    assert comparison["a_win_percent"] == pytest.approx(100 / 3)
    assert comparison["a_error_change_vs_b_percent"] == pytest.approx(-25)


def test_exports_include_pairwise_csv_and_technical_report(frames, settings):
    timings = {}
    rows = evaluate(frames, 5, settings, gdf_predict=moving_gdf,
                    cnn_estimate=fake_cnn, timings=timings)
    folder, _ = save_results(rows, settings, 5, timings=timings)

    comparisons = list(csv.DictReader((folder / "comparisons.csv").open()))
    assert comparisons
    assert comparisons[0]["matched_cases"] == "3"
    report = json.loads((folder / "technical.json").read_text())
    assert report["report_type"] == "technical_run_diagnostics"
    assert report["complexity_estimates"]["cnn_inference"]["inputs"]["U_unique_images"] == 5
    assert report["gpu_telemetry"]["status"] == "not_sampled"
    assert report["power"]["cpu_watts"]["status"] == "unavailable"
    assert report["power"]["gpu"]["status"] == "not_sampled"
    assert report["memory"]["gpu"]["status"] == "unavailable"
    assert report["timings"]["wall_elapsed_seconds_before_technical_json_write"] >= 0
    assert complexity_estimates(settings, 5)["gdf_forecasts"]["complexity"].startswith("O(")
