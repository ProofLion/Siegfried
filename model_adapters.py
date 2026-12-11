"""Small wrappers around the teammates' existing models; no training here."""

from pathlib import Path
import warnings

import numpy as np

from grey_dynamic_filter import GDF
from models.gm_mn import GM_MN
from models.scalar_gm import ScalarGM11

GDF_MIN_HISTORY = {"scalar": 3, "coupled": 5}


def resolve_device(device):
    """Resolve auto/cpu/cuda without importing torch for GDF-only runs."""
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda.")
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("CNN dependencies are unavailable. Run 'uv sync --locked'.") from error

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but this PyTorch installation cannot access CUDA. "
            "Install a CUDA-enabled PyTorch build or use --device cpu."
        )
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def predict_gdf(history, steps_ahead, dt_seconds):
    """Forecast x/y/z with three independent scalar GDFs, using frame steps."""
    history = _validate_history(history, "scalar")

    # Fresh instances prevent state from leaking between axes or windows.
    position = []
    with warnings.catch_warnings(), np.errstate(divide="raise", invalid="raise", over="raise"):
        warnings.simplefilter("error", RuntimeWarning)
        for axis in range(3):
            model = GDF(ScalarGM11(), ScalarGM11(), window_size=len(history))
            model.update(history[:, [axis]])
            position.append(float(model.predict(steps_ahead, returns_cumsum=True)[0, 0]))
    position = np.array(position)
    if not np.isfinite(position).all():
        raise ValueError("GDF returned a nonfinite position.")
    return position


def predict_coupled_gdf(history, steps_ahead, dt_seconds):
    """Forecast one three-component state with the coupled integral-matching GDF."""
    history = _validate_history(history, "coupled")
    model = GDF(GM_MN(), GM_MN(), window_size=len(history))
    model.update(history)
    with warnings.catch_warnings(), np.errstate(divide="raise", invalid="raise", over="raise"):
        warnings.simplefilter("error", RuntimeWarning)
        prediction = np.asarray(model.predict(steps_ahead, returns_cumsum=False), dtype=float)
    if prediction.shape != (1, 3) or not np.isfinite(prediction).all():
        raise ValueError("Coupled GDF must return one finite three-component prediction.")
    return prediction[0]


def _validate_history(history, model):
    history = np.asarray(history, dtype=float)
    minimum = GDF_MIN_HISTORY[model]
    if history.ndim != 2 or history.shape[1] != 3 or len(history) < minimum:
        raise ValueError(f"{model.capitalize()} GDF needs at least {minimum} observations with shape (N, 3).")
    if not np.isfinite(history).all():
        raise ValueError("GDF observations must be finite.")
    return history


class CNNBatchEstimator:
    """Run the existing CNN on batches without changing its model implementation."""

    def __init__(self, checkpoint, device):
        import torch
        import torch.nn.functional as functional
        from pose_estimator import load_image, load_saved_model

        model, saved = load_saved_model(checkpoint)
        self.torch = torch
        self.functional = functional
        self.load_image = load_image
        self.device = device
        self.model = model.to(device).eval()
        self.device_name = (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        )
        self.image_size = saved["image_size"]
        self.pos_mean = saved["pos_mean"].to(device)
        self.pos_std = saved["pos_std"].to(device)

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def reset_peak_memory_stats(self):
        if self.device.type == "cuda":
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def memory_usage(self):
        if self.device.type != "cuda":
            return {"status": "not_applicable", "reason": "CNN inference used the CPU."}
        return {
            "status": "available",
            "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(self.device),
        }

    def predict_many(self, image_paths):
        if not image_paths:
            return np.empty((0, 7), dtype=np.float64)

        images = self.torch.cat(
            [self.load_image(path, self.image_size) for path in image_paths]
        ).to(self.device)
        with self.torch.inference_mode():
            guesses = self.model(images.float())
            positions = guesses[:, :3] * self.pos_std + self.pos_mean
            quaternions = self.functional.normalize(guesses[:, 3:], dim=1)
            quaternions = self.torch.where(
                quaternions[:, :1] < 0, -quaternions, quaternions
            )
            poses = self.torch.cat((positions, quaternions), dim=1)
        return poses.cpu().numpy().astype(np.float64, copy=False)

    def __call__(self, image_path):
        return self.predict_many([image_path])[0]


def make_cnn_estimator(checkpoint, device="auto"):
    """Load the existing CNN through a device-aware batch inference adapter."""
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"CNN checkpoint not found: {checkpoint}")
    try:
        selected_device = resolve_device(device)
        estimator = CNNBatchEstimator(checkpoint, selected_device)
    except ImportError as error:
        raise RuntimeError("CNN dependencies are unavailable. Run 'uv sync --locked'.") from error

    estimator.checkpoint = checkpoint
    return estimator
