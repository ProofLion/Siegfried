"""Print comparable tables and save CSV and PNG experiment results."""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from technical_report import build_technical_report

DOCUMENTED_CHECKPOINTS = {
    "6c70eb5ea4ec821893bc8d439bc7323fc540546c0e010ae4a3c0e598ec221d26": "earlier PoseCNN",
    "d0e5540bad63500084d9a31d544ecae31a15c4c168703dcf3610aab1833194e8": "updated PoseCNN at 86b22a7f",
}

METHOD_LABELS = {
    "cnn": "CNN",
    "gdf": "GDF (true poses)",
    "cnn_gdf": "CNN -> GDF",
    "persistence_labels": "Last true position",
    "persistence_cnn": "Last CNN position",
}

ORIENTATION_METHOD_LABELS = {
    "gdf": "GDF (true quaternions)",
    "cnn_gdf": "CNN -> GDF",
    "persistence_labels": "Last true orientation",
    "persistence_cnn": "Last CNN orientation",
    "angular_velocity_labels": "True angular velocity",
    "angular_velocity_cnn": "CNN angular velocity",
}


def summarize(rows):
    """Summarize common successful cases, with raw success/exclusion counts visible."""
    groups = defaultdict(list)
    for row in rows:
        key = (row["task"], row["method"], row["input_source"], row["mode"], row["horizon_frames"])
        groups[key].append(row)
    summary = []
    for (task, method, source, mode, horizon), group in sorted(groups.items()):
        included = [row for row in group if row["comparison_included"]]
        positions = [row["position_error_m"] for row in included if row["position_error_m"] is not None]
        rotations = [row["rotation_error_deg"] for row in included if row["rotation_error_deg"] is not None]
        summary.append({
            "task": task, "method": method, "input_source": source, "mode": mode,
            "horizon_frames": horizon, "horizon_seconds": group[0]["horizon_seconds"],
            "attempted": len(group), "successful": sum(row["status"] == "ok" for row in group),
            "included": len(included), "excluded": len(group) - len(included),
            "mean_position_error_m": float(np.mean(positions)) if positions else None,
            "median_position_error_m": float(np.median(positions)) if positions else None,
            "mean_rotation_error_deg": float(np.mean(rotations)) if rotations else None,
        })
    return summary


def compare_forecasts(rows):
    """Compare position errors only on common successful forecast targets."""
    return _compare_forecast_errors(rows, "forecast", "position_error_m", "m")


def compare_orientation_forecasts(rows):
    """Compare angular errors only on common successful forecast targets."""
    return _compare_forecast_errors(rows, "orientation_forecast", "rotation_error_deg", "deg")


def _compare_forecast_errors(rows, task, error_column, unit):
    cases = defaultdict(dict)
    for row in rows:
        if row["task"] != task or not row["comparison_included"]:
            continue
        key = (row["mode"], row["horizon_frames"], row["origin_index"], row["target_index"])
        cases[key][row["method"]] = row[error_column]

    paired = defaultdict(lambda: {"a_errors": [], "b_errors": [], "a_wins": 0, "b_wins": 0, "ties": 0})
    for (mode, horizon, _, _), methods in cases.items():
        names = sorted(methods)
        for index, method_a in enumerate(names):
            for method_b in names[index + 1:]:
                values = paired[(mode, horizon, method_a, method_b)]
                error_a, error_b = methods[method_a], methods[method_b]
                values["a_errors"].append(error_a)
                values["b_errors"].append(error_b)
                tolerance = 1e-12 + 1e-9 * max(abs(error_a), abs(error_b))
                if error_a < error_b - tolerance:
                    values["a_wins"] += 1
                elif error_b < error_a - tolerance:
                    values["b_wins"] += 1
                else:
                    values["ties"] += 1

    comparisons = []
    for (mode, horizon, method_a, method_b), values in sorted(paired.items()):
        count = len(values["a_errors"])
        mean_a = float(np.mean(values["a_errors"]))
        mean_b = float(np.mean(values["b_errors"]))
        comparisons.append({
            "mode": mode,
            "horizon_frames": horizon,
            "method_a": method_a,
            "method_b": method_b,
            "matched_cases": count,
            "a_wins": values["a_wins"],
            "b_wins": values["b_wins"],
            "ties": values["ties"],
            "a_win_percent": 100 * values["a_wins"] / count,
            "b_win_percent": 100 * values["b_wins"] / count,
            "tie_percent": 100 * values["ties"] / count,
            f"a_mean_error_{unit}": mean_a,
            f"b_mean_error_{unit}": mean_b,
            f"a_median_error_{unit}": float(np.median(values["a_errors"])),
            f"b_median_error_{unit}": float(np.median(values["b_errors"])),
            f"mean_error_delta_a_minus_b_{unit}": mean_a - mean_b,
            "a_error_change_vs_b_percent": (
                100 * (mean_a - mean_b) / mean_b if mean_b != 0 else None
            ),
        })
    return comparisons


def _method_labels(gdf_model, orientation=False):
    labels = ORIENTATION_METHOD_LABELS if orientation else METHOD_LABELS
    if gdf_model == "coupled":
        return dict(labels, gdf=labels["gdf"].replace("GDF", "Coupled GDF"), cnn_gdf="CNN -> coupled GDF")
    return labels


def print_summary(summary, comparisons=None, gdf_model="scalar"):
    def number(value):
        return "N/A" if value is None else f"{value:.4f}"

    for task in ("pose_estimation", "forecast", "orientation_forecast"):
        selected = [row for row in summary if row["task"] == task]
        if not selected:
            continue
        print(f"\n{task.replace('_', ' ').title()} (position: m; rotation: degrees)")
        print(f"{'Method':<30} {'H(fr/s)':<11} {'Used/OK/Tried':<15} {'Pos mean':>10} {'Pos median':>11} {'Rot mean':>10}")
        labels = _method_labels(gdf_model, orientation=task == "orientation_forecast")
        for row in selected:
            counts = f"{row['included']}/{row['successful']}/{row['attempted']}"
            horizon = f"{row['horizon_frames']}/{row['horizon_seconds']:g}"
            label = labels[row["method"]]
            print(f"{label:<30} {horizon:<11} {counts:<15} "
                  f"{number(row['mean_position_error_m']):>10} "
                  f"{number(row['median_position_error_m']):>11} "
                  f"{number(row['mean_rotation_error_deg']):>10}")
    print("\nUsed = common successful cases; OK = individual successes; Tried = attempts.")
    if any(row["task"] == "forecast" for row in summary) and not any(
        row["task"] == "orientation_forecast" for row in summary
    ):
        print("Enable --forecast-orientation to evaluate future rotations.")
    if comparisons:
        labels = _method_labels(gdf_model)
        print("\nPaired forecast comparisons (lower position error wins; same successful targets)")
        print(f"{'H(fr)':<7} {'Method A':<21} {'Method B':<21} "
              f"{'A win %':>8} {'B win %':>8} {'Tie %':>7} {'A-B %':>9} {'N':>5}")
        for row in comparisons:
            label_a, label_b = labels[row["method_a"]], labels[row["method_b"]]
            change = row["a_error_change_vs_b_percent"]
            change_text = "N/A" if change is None else f"{change:+.1f}%"
            print(f"{row['horizon_frames']:<7} {label_a:<21} {label_b:<21} "
                  f"{row['a_win_percent']:>7.1f}% {row['b_win_percent']:>7.1f}% "
                  f"{row['tie_percent']:>6.1f}% {change_text:>9} {row['matched_cases']:>5}")
        print("A-B % = method A's mean error change relative to method B; negative favors A.")


def write_csv(path, rows, fieldnames=None):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _comparison_fields(unit):
    return [
        "mode", "horizon_frames", "method_a", "method_b", "matched_cases",
        "a_wins", "b_wins", "ties", "a_win_percent", "b_win_percent", "tie_percent",
        f"a_mean_error_{unit}", f"b_mean_error_{unit}", f"a_median_error_{unit}", f"b_median_error_{unit}",
        f"mean_error_delta_a_minus_b_{unit}", "a_error_change_vs_b_percent",
    ]


def save_figures(folder, rows, summary, dt_seconds, settings):
    # File output works without a desktop window, including automated tests.
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    context = f"{settings['trajectory']} / {settings['domain']}"
    gdf_model = settings.get("gdf_model", "scalar")
    position_labels = _method_labels(gdf_model)
    current = [row for row in rows if row["task"] == "pose_estimation" and row["status"] == "ok"]
    if any(row["task"] == "pose_estimation" for row in rows):
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
        times = [row["target_index"] * dt_seconds for row in current]
        axes[0].plot(times, [row["position_error_m"] for row in current], "o-")
        axes[1].plot(times, [row["rotation_error_deg"] for row in current], "o-")
        axes[0].set_ylabel("Position error (m)")
        axes[1].set_ylabel("Rotation error (degrees)")
        axes[1].set_xlabel("Time from first frame (s)")
        fig.suptitle(f"CNN current-image estimates — development diagnostics\n{context}")
        if not current:
            axes[0].text(0.5, 0.5, "No successful estimates", ha="center", transform=axes[0].transAxes)
        fig.savefig(folder / "cnn_errors.png", dpi=160)
        plt.close(fig)

    for task, error_column, ylabel, filename, labels in (
        ("forecast", "mean_position_error_m", "Mean position error (m)", "forecast_errors.png", position_labels),
        ("orientation_forecast", "mean_rotation_error_deg", "Mean rotation error (degrees)",
         "orientation_errors.png", _method_labels(gdf_model, orientation=True)),
    ):
        future_summary = [row for row in summary if row["task"] == task]
        if not future_summary:
            continue
        fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        for method in sorted({row["method"] for row in future_summary}):
            points = [row for row in future_summary if row["method"] == method and row["included"]]
            points.sort(key=lambda row: row["horizon_frames"])
            if points:
                axis.plot([row["horizon_seconds"] for row in points],
                          [row[error_column] for row in points], "o-", label=labels[method])
        axis.set(xlabel="Time ahead (s)", ylabel=ylabel,
                 title=f"Common successful forecasts — development diagnostics\n"
                       f"{context} | {settings['mode']} | history: {settings['history']} frames")
        if axis.lines:
            axis.legend()
        else:
            axis.text(0.5, 0.5, "No common successful forecasts", ha="center", transform=axis.transAxes)
        fig.savefig(folder / filename, dpi=160)
        plt.close(fig)

    if not any(row["task"] == "forecast" for row in summary):
        return
    future = [row for row in rows if row["task"] == "forecast" and row["comparison_included"]]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, layout="constrained")
    if future:
        origin = min(row["origin_index"] for row in future)
        example = [row for row in future if row["origin_index"] == origin]
        truth = {row["horizon_seconds"]: row for row in example}
        times = sorted(truth)
        for axis, coordinate in zip(axes, ("x", "y", "z")):
            axis.plot(times, [truth[time][f"true_{coordinate}"] for time in times], "k.-", label="truth")
            for method in sorted({row["method"] for row in example}):
                points = sorted((row for row in example if row["method"] == method),
                                key=lambda row: row["horizon_seconds"])
                axis.plot([row["horizon_seconds"] for row in points],
                          [row[f"pred_{coordinate}"] for row in points], "o--", label=position_labels[method])
            axis.set_ylabel(f"{coordinate} (m)")
        axes[0].legend(fontsize="small")
        fig.suptitle(f"Selected forecast targets — development diagnostics\n"
                     f"{context} | {settings['mode']} | origin index: {origin}")
    else:
        axes[0].text(0.5, 0.5, "No common successful forecasts", ha="center", transform=axes[0].transAxes)
    axes[-1].set_xlabel("Time after last observation (s)")
    fig.savefig(folder / "forecast_example.png", dpi=160)
    plt.close(fig)


def checkpoint_note(settings):
    if settings["run"] == "gdf":
        return "The forecast uses SHIRT label histories."
    model = DOCUMENTED_CHECKPOINTS.get(settings.get("checkpoint_sha256"))
    if model:
        return (
            f"The team documents SPEED+ synthetic training for the {model} checkpoint. "
            "Its weight file does not store the training split."
        )
    return "This checkpoint has unverified training data. Interpret its results as development diagnostics."


def save_results(rows, settings, dt_seconds, timings=None, device="not_used",
                 device_name=None, telemetry=None, cnn_memory=None, torch_info=None,
                 run_started=None, process_started=None):
    """Create a unique run directory so earlier experiments are never overwritten."""
    output_started = time.perf_counter()
    run_started = output_started if run_started is None else run_started
    process_started = time.process_time() if process_started is None else process_started
    timings = {} if timings is None else timings
    telemetry = {"status": "not_sampled", "reason": "No GPU telemetry sampler was provided."} \
        if telemetry is None else telemetry
    cnn_memory = {"status": "unavailable", "reason": "No CNN memory data was provided."} \
        if cnn_memory is None else cnn_memory
    torch_info = {} if torch_info is None else torch_info
    root = Path(settings["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"{settings['run']}-{settings['trajectory']}-{settings['domain']}-"
    folder = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    summary = summarize(rows)
    write_csv(folder / "predictions.csv", rows)
    write_csv(folder / "summary.csv", summary)
    write_csv(folder / "comparisons.csv", compare_forecasts(rows), _comparison_fields("m"))
    if settings.get("forecast_orientation", False):
        write_csv(folder / "orientation_comparisons.csv", compare_orientation_forecasts(rows),
                  _comparison_fields("deg"))
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "result_type": "development_diagnostic",
        "note": checkpoint_note(settings),
        "gdf_orientation": (
            f"Local quaternion rotation vectors modeled with the {settings.get('gdf_model', 'scalar')} GDF."
            if settings.get("forecast_orientation", False) else "disabled for this run"
        ),
        "comparison_policy": "Within each forecast task, metrics use common successful cases across its methods.",
        "dt_seconds": dt_seconds,
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in settings.items()},
    }
    (folder / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    save_figures(folder, rows, summary, dt_seconds, settings)
    timings["results_export_seconds"] = time.perf_counter() - output_started
    report = build_technical_report(
        settings, dt_seconds, timings, device, device_name, telemetry, cnn_memory,
        torch_info, run_started, process_started,
    )
    (folder / "technical.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return folder, summary
