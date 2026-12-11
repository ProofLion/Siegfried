"""Evaluate current-image poses and future trajectory forecasts."""

from collections import defaultdict
from functools import partial
import time

import numpy as np

import baseline
from model_adapters import GDF_MIN_HISTORY, predict_coupled_gdf, predict_gdf
import orientation_forecast

POSE_NAMES = ("x", "y", "z", "qw", "qx", "qy", "qz")


def position_error_m(prediction, truth):
    """Euclidean position distance for one pose/position or a batch."""
    return np.linalg.norm(np.asarray(prediction)[..., :3] - np.asarray(truth)[..., :3], axis=-1)


def rotation_error_deg(prediction, truth):
    """Shortest rotation angle; normalize both quaternions and ignore their sign."""
    return _quaternion_error_deg(
        np.asarray(prediction, dtype=float)[..., 3:], np.asarray(truth, dtype=float)[..., 3:]
    )


def _quaternion_error_deg(guess_q, true_q):
    guess_norm = np.linalg.norm(guess_q, axis=-1, keepdims=True)
    true_norm = np.linalg.norm(true_q, axis=-1, keepdims=True)
    if np.any(guess_norm == 0) or np.any(true_norm == 0):
        raise ValueError("A zero quaternion has no rotation angle.")
    dot = np.sum((guess_q / guess_norm) * (true_q / true_norm), axis=-1)
    return np.degrees(2 * np.arccos(np.clip(np.abs(dot), 0, 1)))


def forecast(history, predict, horizon, dt_seconds, mode):
    """Return one final prediction (direct) or every future step (recursive)."""
    history = np.asarray(history, dtype=float).copy()
    if horizon < 1 or mode not in ("direct", "recursive"):
        raise ValueError("Use a positive horizon and 'direct' or 'recursive' mode.")
    if mode == "direct":
        return np.array([predict(history, horizon, dt_seconds)])

    predictions = []
    for _ in range(horizon):
        pose = np.asarray(predict(history.copy(), 1, dt_seconds), dtype=float)
        predictions.append(pose.copy())
        history = np.vstack((history[1:], pose))
    return np.array(predictions)


def select_origins(frame_count, settings):
    """Validate all requested windows before calling either teammate's model."""
    for name in ("history", "samples", "stride"):
        if settings[name] < 1:
            raise ValueError(f"{name} must be positive.")
    if settings["start_index"] < 0:
        raise ValueError("start-index must be nonnegative.")
    if not settings["horizons"] or min(settings["horizons"]) < 1:
        raise ValueError("horizons must be positive frame counts.")
    if settings["run"] not in ("cnn", "gdf", "combined", "compare"):
        raise ValueError("run must be cnn, gdf, combined, or compare.")
    if settings["run"] == "cnn" and settings.get("forecast_orientation", False):
        raise ValueError("--forecast-orientation requires a gdf, combined, or compare run.")
    gdf_model = settings.get("gdf_model", "scalar")
    if gdf_model not in GDF_MIN_HISTORY:
        raise ValueError("gdf-model must be scalar or coupled.")
    if settings["run"] == "cnn" and gdf_model == "coupled":
        raise ValueError("--gdf-model coupled requires a gdf, combined, or compare run.")
    if settings["mode"] not in ("direct", "recursive"):
        raise ValueError("mode must be direct or recursive.")
    if settings["run"] != "cnn" and settings["history"] < GDF_MIN_HISTORY[gdf_model]:
        if gdf_model == "coupled":
            raise ValueError("Coupled GDF requires a history of at least five frames.")
        raise ValueError("GDF requires a history of at least three frames.")
    if settings["run"] != "gdf" and settings.get("batch_size", 32) < 1:
        raise ValueError("batch-size must be positive.")
    first = settings["start_index"] + settings["history"] - 1
    origins = [first + sample * settings["stride"] for sample in range(settings["samples"])]
    future = 0 if settings["run"] == "cnn" else max(settings["horizons"])
    if origins[-1] + future >= frame_count:
        raise ValueError("Requested windows exceed the trajectory; reduce samples, stride, or horizon.")
    return origins


def prediction_row(frames, dt, task, method, source, origin, horizon, mode, prediction=None, error=None):
    """Use the same CSV columns for successes and failures; missing values stay blank."""
    target = origin + horizon
    truth = np.asarray(frames[target]["pose"], dtype=float)
    row = {
        "task": task, "method": method, "input_source": source, "mode": mode,
        "origin_index": origin, "target_index": target,
        "target_image": str(frames[target]["image_path"]),
        "horizon_frames": horizon, "horizon_seconds": horizon * dt,
        "position_error_m": None, "rotation_error_deg": None,
        "status": "failed", "error": "", "comparison_included": False,
    }
    row.update({f"true_{name}": float(value) for name, value in zip(POSE_NAMES, truth)})
    row.update({f"pred_{name}": None for name in POSE_NAMES})
    if error is not None:
        row["error"] = f"{type(error).__name__}: {error}"
        return row
    try:
        prediction = np.asarray(prediction, dtype=float)
        names = {
            "pose_estimation": POSE_NAMES,
            "forecast": POSE_NAMES[:3],
            "orientation_forecast": POSE_NAMES[3:],
        }[task]
        expected = (len(names),)
        if prediction.shape != expected or not np.isfinite(prediction).all():
            raise ValueError(f"Expected a finite prediction with shape {expected}.")
        row.update({f"pred_{name}": float(value) for name, value in zip(names, prediction)})
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if task == "orientation_forecast":
                row["rotation_error_deg"] = float(_quaternion_error_deg(prediction, truth[3:]))
            else:
                row["position_error_m"] = float(position_error_m(prediction, truth))
            if task == "pose_estimation":
                row["rotation_error_deg"] = float(rotation_error_deg(prediction, truth))
        row["status"] = "ok"
    except Exception as problem:
        row["position_error_m"] = row["rotation_error_deg"] = None
        row["error"] = f"{type(problem).__name__}: {problem}"
    return row


def mark_common_cases(rows):
    """Forecast comparisons use exactly the same successful windows for every method."""
    groups = defaultdict(list)
    for row in rows:
        if row["task"] == "pose_estimation":
            row["comparison_included"] = row["status"] == "ok"
        else:
            key = (row["task"], row["origin_index"], row["target_index"], row["mode"])
            groups[key].append(row)
    for group in groups.values():
        included = all(row["status"] == "ok" for row in group)
        for row in group:
            row["comparison_included"] = included


def evaluate(frames, dt_seconds, settings, gdf_predict=None, cnn_estimate=None,
             progress=None, timings=None):
    """Run selected tasks. Each model failure becomes a row, not a substituted prediction."""
    origins = select_origins(len(frames), settings)
    if not np.isfinite(dt_seconds) or dt_seconds <= 0:
        raise ValueError("The dataset timestep must be positive and finite.")
    run = settings["run"]
    if run != "gdf" and cnn_estimate is None:
        raise ValueError("This run needs a CNN estimator.")
    if gdf_predict is None:
        gdf_predict = predict_coupled_gdf if settings.get("gdf_model") == "coupled" else predict_gdf
    horizons = sorted(set(settings["horizons"]))
    rows, cache = [], {}
    timings = timings if timings is not None else {}
    timings["cnn_inference_seconds"] = 0.0
    timings["cnn_images_requested"] = 0
    timings["cnn_batch_fallbacks"] = 0
    timings["cnn_batch_fallback_errors"] = []
    timings["forecast_method_seconds"] = {}

    def synchronize_cnn():
        synchronize = getattr(cnn_estimate, "synchronize", None)
        if synchronize is not None:
            synchronize()

    def timed_cnn_call(function, *args):
        synchronize_cnn()
        started = time.perf_counter()
        try:
            return function(*args)
        finally:
            synchronize_cnn()
            timings["cnn_inference_seconds"] += time.perf_counter() - started

    def cache_pose(index, prediction):
        try:
            pose = np.asarray(prediction, dtype=float)
            if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) == 0:
                raise ValueError("CNN must return a finite seven-value pose with a nonzero quaternion.")
            cache[index] = pose.copy()
        except Exception as error:
            cache[index] = error

    jobs = []
    sources = []
    if run in ("gdf", "compare"):
        sources.append(("labels", "gdf"))
    if run in ("combined", "compare"):
        sources.append(("cnn", "cnn_gdf"))
    for source, method in sources:
        jobs.extend((
            ("forecast", method, source, gdf_predict),
            ("forecast", f"persistence_{source}", source, baseline.predict),
        ))
    if settings.get("forecast_orientation", False):
        timings["orientation_method_seconds"] = {}
        predict_orientation = partial(orientation_forecast.predict_gdf, rotation_vector_forecast=gdf_predict)
        for source, method in sources:
            jobs.extend((
                ("orientation_forecast", method, source, predict_orientation),
                ("orientation_forecast", f"persistence_{source}", source, orientation_forecast.predict_persistence),
                ("orientation_forecast", f"angular_velocity_{source}", source, orientation_forecast.predict_angular_velocity),
            ))

    cnn_indexes = set(origins if run in ("cnn", "compare") else ())
    if run in ("combined", "compare"):
        for origin in origins:
            first = origin - settings["history"] + 1
            cnn_indexes.update(range(first, origin + 1))
    timings["cnn_images_requested"] = len(cnn_indexes)

    predict_many = getattr(cnn_estimate, "predict_many", None)
    if cnn_indexes and callable(predict_many):
        indexes = sorted(cnn_indexes)
        batch_size = settings.get("batch_size", 32)
        for start in range(0, len(indexes), batch_size):
            batch_indexes = indexes[start:start + batch_size]
            if progress:
                progress(f"CNN inference images {start + 1}-{start + len(batch_indexes)}/{len(indexes)}")
            paths = [frames[index]["image_path"] for index in batch_indexes]
            try:
                predictions = timed_cnn_call(predict_many, paths)
                if len(predictions) != len(batch_indexes):
                    raise ValueError("Batched CNN returned a different number of poses than requested.")
            except Exception as batch_error:
                timings["cnn_batch_fallbacks"] += 1
                message = f"{type(batch_error).__name__}: {batch_error}"
                timings["cnn_batch_fallback_errors"].append(message)
                if progress:
                    progress(f"Batched CNN inference failed ({message}); retrying images individually.")
                for index, path in zip(batch_indexes, paths):
                    try:
                        cache_pose(index, timed_cnn_call(cnn_estimate, path))
                    except Exception as error:
                        cache[index] = error
            else:
                for index, prediction in zip(batch_indexes, predictions):
                    cache_pose(index, prediction)

    def cnn_pose(index):
        # Cache failures too, so an unreadable image is not retried for each window.
        if index not in cache:
            try:
                cache_pose(index, timed_cnn_call(cnn_estimate, frames[index]["image_path"]))
            except Exception as error:
                cache[index] = error
        if isinstance(cache[index], Exception):
            raise cache[index]
        return cache[index].copy()

    for sample, origin in enumerate(origins):
        if progress:
            progress(f"Window {sample + 1}/{len(origins)}: last observed frame index {origin}")
        if run in ("cnn", "compare"):
            try:
                prediction, error = cnn_pose(origin), None
            except Exception as problem:
                prediction, error = None, problem
            rows.append(prediction_row(frames, dt_seconds, "pose_estimation", "cnn", "images",
                                       origin, 0, "current", prediction, error))
        for task, method, source, predict in jobs:
            method_started = time.perf_counter()
            first = origin if method.startswith("persistence") else origin - settings["history"] + 1
            components = slice(3, None) if task == "orientation_forecast" else slice(0, 3)
            try:
                if source == "labels":
                    history = np.array([frame["pose"][components] for frame in frames[first:origin + 1]])
                else:
                    history = np.array([cnn_pose(index)[components] for index in range(first, origin + 1)])
                history_error = None
            except Exception as error:
                history, history_error = None, error
            for horizon in horizons:
                prediction, error = None, history_error
                if error is None:
                    try:
                        prediction = forecast(history, predict, horizon, dt_seconds, settings["mode"])[-1]
                    except Exception as problem:
                        error = problem
                rows.append(prediction_row(frames, dt_seconds, task, method, source, origin,
                                           horizon, settings["mode"], prediction, error))
            timing_key = "orientation_method_seconds" if task == "orientation_forecast" else "forecast_method_seconds"
            method_times = timings[timing_key]
            method_times[method] = method_times.get(method, 0.0) + time.perf_counter() - method_started
    mark_common_cases(rows)
    return rows
