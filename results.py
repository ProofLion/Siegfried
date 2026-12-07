"""Print comparable tables and save CSV/PNG development results."""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from technical_report import build_technical_report

METHOD_LABELS = {
    "cnn": "CNN",
    "gdf": "GDF (true poses)",
    "cnn_gdf": "CNN -> GDF",
    "persistence_labels": "Last true position",
    "persistence_cnn": "Last CNN position",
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
        positions = [row["position_error_m"] for row in included]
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
    """Compare methods only on common successful windows for each target."""
    cases = defaultdict(dict)
    for row in rows:
        if row["task"] != "forecast" or not row["comparison_included"]:
            continue
        key = (row["mode"], row["horizon_frames"], row["origin_index"], row["target_index"])
        cases[key][row["method"]] = row["position_error_m"]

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
            "a_mean_error_m": mean_a,
            "b_mean_error_m": mean_b,
            "a_median_error_m": float(np.median(values["a_errors"])),
            "b_median_error_m": float(np.median(values["b_errors"])),
            "mean_error_delta_a_minus_b_m": mean_a - mean_b,
            "a_error_change_vs_b_percent": (
                100 * (mean_a - mean_b) / mean_b if mean_b != 0 else None
            ),
        })
    return comparisons


def print_summary(summary, comparisons=None):
    def number(value):
        return "N/A" if value is None else f"{value:.4f}"

    for task in ("pose_estimation", "forecast"):
        selected = [row for row in summary if row["task"] == task]
        if not selected:
            continue
        print(f"\n{task.replace('_', ' ').title()} (position: m; rotation: degrees)")
        print(f"{'Method':<20} {'H(fr/s)':<11} {'Used/OK/Tried':<15} {'Pos mean':>10} {'Pos median':>11} {'Rot mean':>10}")
        for row in selected:
            counts = f"{row['included']}/{row['successful']}/{row['attempted']}"
            horizon = f"{row['horizon_frames']}/{row['horizon_seconds']:g}"
            label = METHOD_LABELS[row["method"]]
            print(f"{label:<20} {horizon:<11} {counts:<15} "
                  f"{number(row['mean_position_error_m']):>10} "
                  f"{number(row['median_position_error_m']):>11} "
                  f"{number(row['mean_rotation_error_deg']):>10}")
    print("\nUsed = common successful cases; OK = individual successes; Tried = attempts.")
    if any(row["task"] == "forecast" for row in summary):
        print("Forecast orientation: not implemented. N/A means unavailable, not zero error.")
    if comparisons:
        print("\nPaired forecast comparisons (lower position error wins; same successful targets)")
        print(f"{'H(fr)':<7} {'Method A':<21} {'Method B':<21} "
              f"{'A win %':>8} {'B win %':>8} {'Tie %':>7} {'A-B %':>9} {'N':>5}")
        for row in comparisons:
            label_a, label_b = METHOD_LABELS[row["method_a"]], METHOD_LABELS[row["method_b"]]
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


def save_figures(folder, rows, summary, dt_seconds, settings):
    # File output works without a desktop window, including automated tests.
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    context = f"{settings['trajectory']} / {settings['domain']}"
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

    future_summary = [row for row in summary if row["task"] == "forecast"]
    if not future_summary:
        return
    fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for method in sorted({row["method"] for row in future_summary}):
        points = [row for row in future_summary if row["method"] == method and row["included"]]
        points.sort(key=lambda row: row["horizon_frames"])
        if points:
            axis.plot([row["horizon_seconds"] for row in points],
                      [row["mean_position_error_m"] for row in points], "o-", label=METHOD_LABELS[method])
    axis.set(xlabel="Time ahead (s)", ylabel="Mean position error (m)",
             title=f"Common successful forecasts — development diagnostics\n"
                   f"{context} | {settings['mode']} | history: {settings['history']} frames")
    if axis.lines:
        axis.legend()
    else:
        axis.text(0.5, 0.5, "No common successful forecasts", ha="center", transform=axis.transAxes)
    fig.savefig(folder / "forecast_errors.png", dpi=160)
    plt.close(fig)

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
                          [row[f"pred_{coordinate}"] for row in points], "o--", label=METHOD_LABELS[method])
            axis.set_ylabel(f"{coordinate} (m)")
        axes[0].legend(fontsize="small")
        fig.suptitle(f"Selected forecast targets — development diagnostics\n"
                     f"{context} | {settings['mode']} | origin index: {origin}")
    else:
        axes[0].text(0.5, 0.5, "No common successful forecasts", ha="center", transform=axes[0].transAxes)
    axes[-1].set_xlabel("Time after last observation (s)")
    fig.savefig(folder / "forecast_example.png", dpi=160)
    plt.close(fig)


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
    comparisons = compare_forecasts(rows)
    write_csv(folder / "predictions.csv", rows)
    write_csv(folder / "summary.csv", summary)
    comparison_fields = [
        "mode", "horizon_frames", "method_a", "method_b", "matched_cases",
        "a_wins", "b_wins", "ties", "a_win_percent", "b_win_percent", "tie_percent",
        "a_mean_error_m", "b_mean_error_m", "a_median_error_m", "b_median_error_m",
        "mean_error_delta_a_minus_b_m",
        "a_error_change_vs_b_percent",
    ]
    write_csv(folder / "comparisons.csv", comparisons, comparison_fields)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "result_type": "development_diagnostic",
        "note": "Checkpoint training split is unrecorded; these are not verified held-out results.",
        "gdf_orientation": "not implemented; position metrics only",
        "comparison_policy": "Forecast metrics use common successful cases across all selected forecast methods.",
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
