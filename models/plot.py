import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from grey_dynamic_filter import GDF
from models.gm_11 import GM_11
from models.gm_mn import GM_MN

MARGIN = 0.2
POSITION_AXES = ("x", "y", "z")
QUATERNION_AXES = ("qw", "qx", "qy", "qz")

def roe_load(
    path: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    with open(path) as file:
        data = json.load(file)
        q = np.stack([x["q_vbs2tango_true"] for x in data])
        r = np.stack([x["r_Vo2To_vbs_true"] for x in data])

        return data, q, r, q.shape[0]

def compute_margin(data: np.ndarray) -> tuple[int, int]:
    min = np.min(data)
    max = np.max(data)
    margin = (max - min) * MARGIN

    return (min - margin, max + margin)

def mse(true, pred):
    return np.mean((true - pred) ** 2)

def baseline_jump(
    gdf: GDF,
    data: np.ndarray,
    t: np.ndarray,
    window_sizes: np.ndarray,
    component_labels: tuple[str, ...],
) -> None:
    dim = data.shape[1]
    fig, ax = plt.subplots(1, dim, squeeze = False)

    for i in range(dim):
        data_axis = data[:, [i]]

        y_lim = compute_margin(data_axis)
        ax[0, i].plot(t, data_axis, label = "Actual")
        ax[0, i].set_ylim(*y_lim)
        ax[0, i].set_xlabel("t")
        ax[0, i].set_ylabel(component_labels[i])

        for window_size in window_sizes:
            gdf.window_size = window_size

            gdf.update(data_axis[:window_size])
            predict = gdf.predict(np.arange(1, data.shape[0] - window_size + 1), returns_cumsum = True)

            x = t[window_size:]

            ax[0, i].plot(x, predict, label = f"Window Size = {window_size}", alpha = 0.5)

    ax[0, -1].legend()
    plt.show(block = False)

def baseline_metabolize(
    gdf: GDF,
    data: np.ndarray,
    t: np.ndarray,
    window_sizes: np.ndarray,
    steps: int,
    component_labels: tuple[str, ...],
) -> np.ndarray:
    dim = data.shape[1]
    fig, ax = plt.subplots(1, dim, squeeze = False)

    errors = np.zeros( (dim, len(window_sizes)) )

    for i in range(dim):
        data_axis = data[:, [i]]

        y_lim = compute_margin(data_axis)
        ax[0, i].plot(t, data_axis, label = "Actual")
        ax[0, i].set_ylim(*y_lim)
        ax[0, i].set_xlabel("t")
        ax[0, i].set_ylabel(component_labels[i])

        for j, window_size in enumerate(window_sizes):
            predictions = np.array([])

            gdf.window_size = window_size

            end = data.shape[0] - window_size

            for tail in range(0, end, steps):
                gdf.update(data_axis[tail : tail + window_size])

                predict = gdf.predict(np.arange(1, steps + 1), returns_cumsum = True)

                predictions = predict if predictions.size == 0 else np.vstack([predictions, predict])

            x = np.arange(window_size, predictions.shape[0] + window_size)

            ax[0, i].plot(x, predictions, label = f"Window Size = {window_size}", alpha = 0.5)

            errors[i, j] = mse(data_axis[window_size:], predictions[: end])

    ax[0, -1].legend()
    plt.show(block = False)

    return errors

def coupled_jump(
    gdf: GDF,
    data: np.ndarray,
    t: np.ndarray,
    window_sizes: np.ndarray,
    component_labels: tuple[str, ...],
) -> None:
    dim = data.shape[1]
    fig, ax = plt.subplots(1, dim, squeeze = False)

    for i in range(dim):
        data_axis = data[:, [i]]

        y_lim = compute_margin(data_axis)
        ax[0, i].plot(t, data_axis, label = "Actual")
        ax[0, i].set_ylim(*y_lim)
        ax[0, i].set_xlabel("t")
        ax[0, i].set_ylabel(component_labels[i])

    for window_size in window_sizes:
        gdf.window_size = window_size

        gdf.update(data[:window_size])

        try:
            predict = gdf.predict( np.arange(1, data.shape[0] - window_size + 1) )
            
        except ValueError as e:
            print(str(e))
            plt.close(fig)
            return

        x = t[window_size:]
        for i in range(dim):
            y = predict[:, i]

            ax[0, i].plot(x, y, label = f"Window Size = {window_size}", alpha = 0.5)

    ax[0, -1].legend()
    plt.show(block = False)

def coupled_metabolize(
    gdf: GDF,
    data: np.ndarray,
    t: np.ndarray,
    window_sizes: np.ndarray,
    steps: int,
    component_labels: tuple[str, ...],
) -> np.ndarray | None:
    dim = data.shape[1]
    fig, ax = plt.subplots(1, dim, squeeze = False)

    errors = np.zeros( (dim, len(window_sizes)) )

    for i in range(dim):
        data_axis = data[:, [i]]

        y_lim = compute_margin(data_axis)
        ax[0, i].plot(t, data_axis, label = "Actual")
        ax[0, i].set_ylim(*y_lim)
        ax[0, i].set_xlabel("t")
        ax[0, i].set_ylabel(component_labels[i])

    for j, window_size in enumerate(window_sizes):
        predictions = np.array([])

        gdf.window_size = window_size

        end = data.shape[0] - window_size

        for tail in range(0, end, steps):
            gdf.update(data[tail : tail + window_size])

            try:
                predict = gdf.predict( np.arange(1, steps + 1) )

            except ValueError as e:
                print(str(e))
                plt.close(fig)
                return None
            
            predictions = predict if predictions.size == 0 else np.vstack([predictions, predict])

        x = np.arange(window_size, predictions.shape[0] + window_size)
        for i in range(dim):
            y = predictions[:, i]

            ax[0, i].plot(x, y, label = f"Window Size = {window_size}", alpha = 0.5)

            errors[i, j] = mse(data[window_size:, i], y[: end])

    ax[0, -1].legend()
    plt.show(block = False)

    return errors

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-w",
        "--window-size",
        nargs = "+",
        type = int,
        required = True,
        help = "List of integers for GDF window size"
    )

    parser.add_argument(
        "-s",
        "--steps",
        type = int,
        default = 1,
        help = "Steps ahead to predict for metabolism"
    )

    args = parser.parse_args()

    window_sizes = args.window_size
    steps = args.steps

    roe1, roe1_q, roe1_r, roe1_size = roe_load("shirtv1/roe1/roe1.json")

    roe1_t = np.arange(roe1_size)

    gdf_baseline = GDF(GM_11(), GM_11(), 1)

    baseline_jump(gdf_baseline, roe1_r, roe1_t, window_sizes, POSITION_AXES)
    baseline_r_error = baseline_metabolize(gdf_baseline, roe1_r, roe1_t, window_sizes, steps, POSITION_AXES)

    baseline_jump(gdf_baseline, roe1_q, roe1_t, window_sizes, QUATERNION_AXES)
    baseline_q_error = baseline_metabolize(gdf_baseline, roe1_q, roe1_t, window_sizes, steps, QUATERNION_AXES)

    gdf_coupled = GDF(GM_MN(), GM_MN(), 1)

    coupled_jump(gdf_coupled, roe1_r, roe1_t, window_sizes, POSITION_AXES)
    coupled_r_error = coupled_metabolize(gdf_coupled, roe1_r, roe1_t, window_sizes, steps, POSITION_AXES)

    gdf_coupled.clear()

    coupled_jump(gdf_coupled, roe1_q, roe1_t, window_sizes, QUATERNION_AXES)
    coupled_q_error = coupled_metabolize(gdf_coupled, roe1_q, roe1_t, window_sizes, steps, QUATERNION_AXES)

    print(
        "\n"
        "Baseline r error:\n"
       f"{baseline_r_error}\n\n"
        "Baseline q error:\n"
       f"{baseline_q_error}\n\n"
        "Coupled r error:\n"
       f"{coupled_r_error}\n\n"
        "Coupled q error:\n"
       f"{coupled_q_error}\n"
    )

    plt.show()

if __name__ == "__main__":
    main()
