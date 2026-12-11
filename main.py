"""Run small CNN/GDF development experiments without editing model files."""

import argparse
from hashlib import file_digest
from pathlib import Path
import time

from data_loader import load_trajectory
from evaluation import evaluate, forecast, select_origins
from model_adapters import make_cnn_estimator
from results import checkpoint_note, compare_forecasts, print_summary, save_results
from technical_report import NvidiaSmiSampler

ROOT = Path(__file__).resolve().parent


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=["cnn", "gdf", "combined", "compare"], default="gdf")
    parser.add_argument("--gdf-model", choices=["scalar", "coupled"], default="scalar",
                        help="Grey forecast model for position and optional orientation")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "shirtv1")
    parser.add_argument("--trajectory", choices=["roe1", "roe2"], default="roe1")
    parser.add_argument("--domain", choices=["synthetic", "lightbox"], default="synthetic")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "pose_model.pt")
    parser.add_argument("--history", type=int, default=10, help="Consecutive observed frames")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 10], help="Future frame offsets")
    parser.add_argument("--mode", choices=["direct", "recursive"], default="recursive")
    parser.add_argument("--forecast-orientation", action="store_true",
                        help="Evaluate future orientations alongside position forecasts")
    parser.add_argument("--start-index", type=int, default=0, help="First frame of the first history (zero-based)")
    parser.add_argument("--samples", type=int, default=20, help="Number of observation windows")
    parser.add_argument("--stride", type=int, default=10, help="Frames between window starts")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="CNN device: auto uses CUDA when available, otherwise CPU")
    parser.add_argument("--batch-size", type=int, default=32, help="CNN inference batch size")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    return parser


def main(argv=None):
    parser = build_parser()
    settings = vars(parser.parse_args(argv))
    run_started = time.perf_counter()
    process_started = time.process_time()
    timings = {}
    telemetry_sampler = None
    try:
        started = time.perf_counter()
        frames, dt = load_trajectory(settings["data_dir"], settings["trajectory"], settings["domain"])
        select_origins(len(frames), settings)  # Check bounds before loading a CNN.
        timings["data_loading_seconds"] = time.perf_counter() - started

        started = time.perf_counter()
        estimator = None if settings["run"] == "gdf" else make_cnn_estimator(
            settings["checkpoint"], settings["device"]
        )
        timings["cnn_model_loading_seconds"] = (
            time.perf_counter() - started if estimator is not None else 0.0
        )
        if estimator is not None:
            with estimator.checkpoint.open("rb") as checkpoint:
                settings["checkpoint_sha256"] = file_digest(checkpoint, "sha256").hexdigest()
        device = str(estimator.device) if estimator is not None else "not_used"
        if estimator is not None:
            estimator.reset_peak_memory_stats()
        telemetry_sampler = NvidiaSmiSampler(enabled=device.startswith("cuda"))
        telemetry_sampler.start()

        print(f"Development diagnostics: {settings['run']} / {settings['trajectory']} / {settings['domain']}")
        print(f"Timestep: {dt:g} s. Model files and checkpoint are used as-is; no training.")
        print(f"CNN execution device: {device}.")
        if settings["run"] != "cnn":
            print(f"GDF execution device: CPU. GDF model: {settings['gdf_model']}.")
        if settings["forecast_orientation"]:
            print("Forecast orientation: local quaternion GDF, persistence, and angular velocity.")
        if settings["device"] == "auto" and estimator is not None and device == "cpu":
            print("CUDA is unavailable in this PyTorch environment; auto selected CPU.")

        started = time.perf_counter()
        rows = evaluate(frames, dt, settings, cnn_estimate=estimator,
                        progress=lambda message: print(message, flush=True), timings=timings)
        timings["evaluation_seconds"] = time.perf_counter() - started
        telemetry = telemetry_sampler.stop()
        cnn_memory = (
            estimator.memory_usage() if estimator is not None
            else {"status": "not_applicable", "reason": "This run did not use the CNN."}
        )
        torch_info = None if estimator is None else {
            "runtime_version": estimator.torch.__version__,
            "cuda_available": estimator.torch.cuda.is_available(),
            "cuda_runtime_version": estimator.torch.version.cuda,
        }
        folder, summary = save_results(
            rows, settings, dt, timings=timings, device=device,
            device_name=estimator.device_name if estimator is not None else None,
            telemetry=telemetry, cnn_memory=cnn_memory, torch_info=torch_info,
            run_started=run_started, process_started=process_started,
        )
        print_summary(summary, compare_forecasts(rows), gdf_model=settings["gdf_model"])
        failures = sum(row["status"] == "failed" for row in rows)
        print(f"\nRecorded failures: {failures}. Details are in predictions.csv.")
        print(f"Results: {folder} (including comparisons.csv and technical.json)")
        if settings["forecast_orientation"]:
            print("Orientation results also include orientation_comparisons.csv and orientation_errors.png.")
        if settings["run"] != "gdf":
            print(checkpoint_note(settings))
        return 1 if failures else 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        if telemetry_sampler is not None:
            telemetry_sampler.stop()
        parser.exit(2, f"Experiment error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
