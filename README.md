# Siegfried: SHIRT trajectory prediction

CSCI 4622 runner for testing the team's CNN and Grey Dynamic Filter (GDF).
Uses the existing `shirtv1/` dataset and `pose_model.pt` checkpoint.

## Setup and running

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```powershell
uv sync --locked
uv run python main.py --run gdf
```

Choose a mode with `--run`:

| Mode | What it evaluates |
| --- | --- |
| `cnn` | Current-image pose estimates: position (m) and rotation (degrees) |
| `gdf` | Future positions from true past positions |
| `combined` | Future positions from CNN-estimated past positions |
| `compare` | All three, with separate pose-estimation and forecast tables |

For a small customized run, or to see all options:

```powershell
uv run python main.py --run compare --trajectory roe2 --domain lightbox --samples 5 --mode direct
uv run python main.py --run compare --gdf-model coupled --trajectory roe2 --domain lightbox --samples 5 --mode direct --forecast-orientation
uv run python main.py --help
```

Defaults: ROE1 synthetic, 10 observed frames, horizons 1/5/10, recursive mode,
20 windows, and stride 10. Horizons start after the last observation; SHIRT
frames are 5 seconds apart. Direct mode jumps to a target; recursive mode feeds
one-step predictions back into the history. Stride spaces windows while each
history keeps consecutive frames. `--start-index` is the first history's start.

`--gdf-model scalar` (the default) fits each of the three coordinates
independently and accepts histories of three or more frames. `--gdf-model coupled`
fits all three coordinates together using an integral-matching Grey Model with
ridge regularization and needs at least five frames.

`--forecast-orientation` adds future rotation estimates to `gdf`, `combined`,
and `compare`. The selected filter forecasts local rotation vectors centered on
the last observed orientation in a fit separate from position. Orientation
baselines hold the last orientation or assume constant angular velocity.
Histories and forecasts that leave the rotation chart produce angular failure
rows. Position comparisons use their own successful targets.

CNN inference accepts `--device auto|cpu|cuda` (default `auto`) and
`--batch-size N` (default 32). `auto` selects CUDA only when the installed
PyTorch build supports it; otherwise it reports and uses CPU. Explicit
`--device cuda` fails clearly if CUDA is unavailable. GPU acceleration applies
to CNN inference only; GDF remains NumPy/CPU. `uv sync --locked` installs the
project's locked PyTorch build. To use an NVIDIA GPU, install a CUDA-enabled
PyTorch build compatible with your driver by following the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/)
into the project's `.venv` after syncing. Since `uv run` normally reconciles
the environment to `uv.lock`, use `--no-sync` after installing the CUDA build.
Verify it with:

```powershell
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run --no-sync python main.py --run compare --device cuda
```

The current development environment uses CPU-only PyTorch, so `auto` selects
CPU until that environment is replaced with a CUDA-enabled build. This device
option accelerates inference from `main.py`. The CNN training code in
`pose_estimator.py` uses CUDA automatically when available and
falls back to CPU otherwise.

## Results

Each run creates a folder under `outputs/` containing:

- `summary.csv`: mean/median position error, mean rotation error, and sample counts.
- `comparisons.csv`: paired forecast win/tie rates and mean error deltas for each
  horizon, using common successful targets.
- `predictions.csv`: individual predictions, true values, errors, and failures.
- `run.json`: experiment settings, selected GDF model, and checkpoint SHA-256 and provenance when applicable.
- `technical.json`: analytical complexity estimates, selected device, run timings,
  CPU utilization, and supported memory/GPU telemetry.
- PNG figures: CNN errors, forecast errors by horizon, and an example x/y/z forecast.
- With `--forecast-orientation`: angular comparison rows in `summary.csv`,
  paired angular comparisons in `orientation_comparisons.csv`, and
  `orientation_errors.png`.

Forecasts are compared with holding the last observed position fixed, using
common successful windows. Failed cases remain in the CSV; `N/A` means unavailable.
`comparisons.csv` reports the percentage of matched targets each method wins,
ties, or loses, as well as mean-error change relative to the second method.
CNN pose-estimation errors and future-forecast errors are different tasks and
are intentionally not combined into a single winner statistic.

`technical.json` Big-O entries are analytical estimates from the selected
algorithms and their inputs, not values inferred from a single run. Runtime
measurements are specific to the machine and run. Process CPU utilization is
normalized by logical CPU capacity. NVIDIA telemetry, when available, is sampled
for the whole GPU and is not attributable to this process; CPU wattage and
portable process-memory readings are not estimated and are marked unavailable.
`timings` separates CNN image inference from forecast-method work; for an
end-to-end CNN/GDF cost, consider both fields along with the overall elapsed time.

The team documents training the bundled `pose_model.pt` on SPEED+ synthetic images only.
In our check on every tenth SHIRT frame, the CNN mean position errors were 0.71 m
(ROE1 synthetic), 0.72 m (ROE1 lightbox), 0.54 m (ROE2 synthetic), and 0.83 m
(ROE2 lightbox). Always predicting the SPEED+ training mean gives 1.51 m for ROE1
and 1.34 m for ROE2. Mean CNN rotation errors are 70°, 96°, 63°, and 96° in the same
order, against roughly 126° for random guessing.

## CNN pose estimator

`pose_estimator.py` holds the CNN (`PoseCNN`: per-image input normalization, three convolution blocks with 32, 64, and 128 filters, average pooling to a 4x6 grid, a 256-unit hidden layer, and a linear output of 7 values, ~881k parameters) and its training code. `estimate_pose(image_path)` returns `[x, y, z, qw, qx, qy, qz]` using the weights in `pose_model.pt`. Images are converted to grayscale, resized to 120x192, and scaled to 0 to 1. The model then normalizes each image to zero mean and unit standard deviation.

`pose_model.pt` is trained on the SPEED+ synthetic training set (47,966 images) for 25 epochs (Adam, learning rate 0.001 reduced 10x after epochs 18 and 22, batch size 16) with random brightness, contrast, blur, and noise augmentation. It is tested on SHIRT, which it never sees during training.

To retrain it, download SPEED+ (https://purl.stanford.edu/wv398fc4383) into `speedplusv2/`. The dataset is not in the repo and is gitignored. Then run:

```powershell
uv run python pose_estimator.py
```

This takes about 10 to 15 minutes on an NVIDIA GPU or several hours on a CPU. It saves `pose_model.pt`, then prints errors on 1,000 SPEED+ validation images and on SHIRT ROE1 and ROE2 (synthetic and lightbox).

## Files and tests

- `main.py`: commands and orchestration.
- `evaluation.py`: metrics, forecast windows, and CNN estimate caching.
- `model_adapters.py`: wrappers for the CNN and both GDF variants.
- `results.py`: tables and exports.
- `pose_estimator.py`, `grey_dynamic_filter.py`, `models/`: teammates' model code.

Poses use `[x, y, z, qw, qx, qy, qz]` (meters, scalar-first quaternion).
Run `uv run pytest` for integration tests using small fixtures, without training.
`image_comparison.py` separately compares image appearance with MSE/SSIM.
Keep `uv.lock` in Git; leave virtual environments and generated outputs out.
