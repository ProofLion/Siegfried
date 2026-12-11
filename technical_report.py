"""Hardware telemetry and analytical complexity notes for experiment runs."""

import importlib.metadata
import os
import platform
import shutil
import statistics
import subprocess
import threading
import time


class NvidiaSmiSampler:
    """Sample whole-device NVIDIA telemetry without making it a run requirement."""

    def __init__(self, enabled, interval_seconds=0.5):
        self.enabled = enabled
        self.interval_seconds = interval_seconds
        self.executable = shutil.which("nvidia-smi")
        self.samples = []
        self.errors = []
        self.stop_event = threading.Event()
        self.thread = None

    def _sample_once(self):
        fields = "power.draw,utilization.gpu,memory.used,memory.total"
        try:
            result = subprocess.run(
                [
                    self.executable,
                    f"--query-gpu={fields}",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or "nvidia-smi returned an error.")
            line = result.stdout.strip().splitlines()[0]
            values = [value.strip() for value in line.split(",")]
            if len(values) != 4:
                raise ValueError(f"Unexpected nvidia-smi sample: {line}")

            def number(value):
                try:
                    return float(value)
                except ValueError:
                    return None

            sample = {
                "power_watts": number(values[0]),
                "gpu_utilization_percent": number(values[1]),
                "memory_used_mib": number(values[2]),
                "memory_total_mib": number(values[3]),
            }
            if not any(value is not None for value in sample.values()):
                raise ValueError("nvidia-smi did not provide numeric telemetry values.")
            self.samples.append(sample)
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, IndexError) as error:
            self.errors.append(str(error))

    def _sample_loop(self):
        while not self.stop_event.wait(self.interval_seconds):
            self._sample_once()

    def start(self):
        if not self.enabled:
            return
        if self.executable is None:
            self.errors.append("nvidia-smi is not available.")
            return
        self._sample_once()
        if self.samples:
            self.thread = threading.Thread(target=self._sample_loop, daemon=True)
            self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=6)

        if not self.enabled:
            return {"status": "not_sampled", "reason": "CNN inference did not use an NVIDIA GPU."}
        if not self.samples:
            reason = self.errors[0] if self.errors else "No telemetry samples were collected."
            return {"status": "unavailable", "reason": reason, "sample_count": 0}

        units = {
            "power_watts": "W",
            "gpu_utilization_percent": "%",
            "memory_used_mib": "MiB",
            "memory_total_mib": "MiB",
        }
        measurements = {}
        for key, unit in units.items():
            values = [sample[key] for sample in self.samples if sample[key] is not None]
            measurements[key] = (
                {
                    "average": statistics.fmean(values),
                    "maximum": max(values),
                    "unit": unit,
                    "sample_count": len(values),
                }
                if values else {"status": "unavailable", "unit": unit}
            )
        return {
            "status": "available",
            "source": "nvidia-smi",
            "scope": "Whole-device readings; not attributed to this process.",
            "sample_interval_seconds": self.interval_seconds,
            "sample_count": len(self.samples),
            "sample_errors": self.errors,
            "measurements": measurements,
        }


def complexity_estimates(settings, cnn_images_requested):
    """Describe asymptotic work from the selected code path, not observed timings."""
    run = settings["run"]
    coupled = settings.get("gdf_model") == "coupled"
    estimates = {
        "method": "Analytical estimate based on this runner's current algorithms.",
        "assumptions": [
            "CNN inference sums convolution work over fixed network layers.",
            "L is the history length, W is the number of windows, and H is the forecast horizon.",
        ],
    }
    if run != "gdf":
        estimates["cnn_input_preprocessing"] = {
            "complexity": "O(U * H_input * W_input)",
            "inputs": {"U_unique_images": cnn_images_requested},
            "note": "Each requested image is opened, resized, normalized, and batched once.",
        }
        estimates["cnn_inference"] = {
            "complexity": "O(U * sum(H_l * W_l * C_in_l * C_out_l * K_l^2))",
            "inputs": {
                "U_unique_images": cnn_images_requested,
                "batch_size": settings.get("batch_size", 32),
            },
            "note": "Layer dimensions come from the loaded CNN architecture and image size.",
        }
    if run != "cnn":
        horizons = sorted(set(settings["horizons"]))
        window_count = settings["samples"]
        history_length = settings["history"]
        gdf_methods = 2 if run == "compare" else 1
        if settings["mode"] == "recursive":
            work = sum(horizons)
            horizon_work = "sum(horizons)"
        else:
            work = len(horizons)
            horizon_work = "number_of_horizons"
        fit_work = "L * d^3" if coupled else "L"
        expression = f"O(G * W * {fit_work} * {horizon_work})"
        model_note = (
            "The d=3 model fits a ridge system and evaluates matrix exponentials for the residual history."
            if coupled else "The filter fits three independent scalar axes with fixed two-parameter regressions."
        )
        estimates["gdf_forecasts"] = {
            "complexity": expression,
            "inputs": {
                "G_gdf_methods": gdf_methods,
                "W_windows": window_count,
                "L_history_frames": history_length,
                "d_state_components": 3,
                "horizons": horizons,
                "forecast_steps_per_window_method": work,
            },
            "note": f"{model_note} Each direct target refits once. Recursive forecasts refit at every predicted step.",
        }
        if settings.get("forecast_orientation"):
            estimates["orientation_forecasts"] = {
                "complexity": expression,
                "inputs": estimates["gdf_forecasts"]["inputs"],
                "note": (
                    "Each orientation GDF call maps L quaternions into rotation vectors, "
                    "fits the selected filter, and converts one forecast back to a quaternion. "
                    "The angular velocity baseline also scans L observations per call."
                ),
            }
    return estimates


def build_technical_report(settings, dt_seconds, timings, device, device_name,
                           telemetry, cnn_memory, torch_info, run_started, process_started):
    """Build portable run facts and clearly scoped hardware measurements."""
    wall_elapsed = time.perf_counter() - run_started
    process_cpu_seconds = time.process_time() - process_started
    logical_cpus = os.cpu_count()
    cpu_utilization = (
        100 * process_cpu_seconds / (wall_elapsed * logical_cpus)
        if logical_cpus and wall_elapsed > 0 else None
    )
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None

    cnn_images_requested = timings.get("cnn_images_requested", 0)
    return {
        "report_type": "technical_run_diagnostics",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": {
            key: str(value) if hasattr(value, "__fspath__") else value
            for key, value in settings.items()
        },
        "software": {
            "python": platform.python_version(),
            "torch_distribution_version": torch_version,
            "torch_runtime_version": torch_info.get("runtime_version"),
            "torch_cuda_available": torch_info.get("cuda_available"),
            "torch_cuda_runtime_version": torch_info.get("cuda_runtime_version"),
        },
        "hardware": {
            "platform": platform.platform(),
            "cpu_name": platform.processor() or None,
            "logical_cpu_count": logical_cpus,
            "cnn_device": device,
            "gpu_name": device_name,
        },
        "complexity_estimates": complexity_estimates(settings, cnn_images_requested),
        "timings": {
            **timings,
            "wall_elapsed_seconds_before_technical_json_write": wall_elapsed,
            "process_cpu_seconds": process_cpu_seconds,
            "average_process_cpu_utilization_percent_of_logical_capacity": cpu_utilization,
        },
        "memory": {
            "gpu": cnn_memory,
            "cpu_process": {
                "status": "unavailable",
                "reason": "No portable process-memory sensor is configured.",
            },
        },
        "power": {
            "cpu_watts": {
                "status": "unavailable",
                "reason": "No portable CPU power sensor is configured.",
            },
            "gpu": telemetry.get(
                "measurements", {}
            ).get("power_watts", {
                "status": telemetry.get("status", "unavailable"),
                "reason": telemetry.get("reason", "No GPU power sample was recorded."),
            }),
        },
        "gpu_telemetry": telemetry,
        "interpretation": [
            "Big-O values are analytical estimates, not inferred from a single run.",
            "CPU utilization is process CPU time normalized by logical CPU capacity.",
            "NVIDIA power/utilization/memory readings describe the whole GPU, not this process alone.",
            "GPU power is not CPU power or total system power; unsupported sensors are marked unavailable.",
        ],
        "dataset_timestep_seconds": dt_seconds,
    }
