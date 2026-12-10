import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from grey_dynamic_filter import GDF
from models.gm_11 import GM_11
from models.gm_mn import GM_MN

MARGIN = 0.2
AXES = ["x", "y", "z", "w"]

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


def baseline_jump(
    gdf: GDF,
    data: np.ndarray,
    t: np.ndarray,
    window_sizes: np.ndarray
) -> None:
    dim = data.shape[1]
    fig, ax = plt.subplots(1, dim, squeeze = False)

    for i in range(dim):
        data_axis = data[:, [i]]

        y_lim = compute_margin(data_axis)
        ax[0, i].plot(t, data_axis, label = "Actual")
        ax[0, i].set_ylim(*y_lim)
        ax[0, i].set_xlabel("t")
        ax[0, i].set_ylabel(AXES[i])

        for window_size in window_sizes:
            gdf.window_size = window_size

            gdf.update(data_axis[:window_size])
            predict = gdf.predict(t, returns_cumsum = True)

            in_bounds = ((y_lim[0] <= predict) & (predict <= y_lim[1])).any(axis = 1)[window_size:]

            x = t[window_size:]

            y = predict[window_size:]

            ax[0, i].plot(x, y, label = f"Window Size = {window_size}", alpha = 0.5)

    ax[0, -1].legend()
    plt.show(block = False)

def baseline_metabolize(
    gdf: GDF,
    data: np.ndarray,
    t: np.ndarray,
    window_sizes: np.ndarray
) -> None:
    dim = data.shape[1]
    fig, ax = plt.subplots(1, dim, squeeze = False)

    for i in range(dim):
        data_axis = data[:, [i]]

        y_lim = compute_margin(data_axis)
        ax[0, i].plot(t, data_axis, label = "Actual")
        ax[0, i].set_ylim(*y_lim)
        ax[0, i].set_xlabel("t")
        ax[0, i].set_ylabel(AXES[i])

        for window_size in window_sizes:
            predictions = []

            gdf.window_size = window_size

            gdf.update(data_axis[:window_size])
            head = window_size

            for _ in range(t.shape[0] - window_size):
                predict = gdf.predict(window_size + 1, returns_cumsum = True)[0, 0]

                predictions.append(predict)
                gdf.update(data_axis[head])

                head += 1

            y = np.array(predictions)

            in_bounds = (y_lim[0] <= y) & (y <= y_lim[1])

            x = t[window_size:]

            ax[0, i].plot(x, y, label = f"Window Size = {window_size}", alpha = 0.5)

    ax[0, -1].legend()
    plt.show(block = False)

def coupled_jump(
    gdf: GDF,
    data: np.ndarray,
    t: np.ndarray,
    window_sizes: np.ndarray
) -> None:
    dim = data.shape[1]
    fig, ax = plt.subplots(1, dim, squeeze = False)

    y_lims = []
    for i in range(dim):
        data_axis = data[:, [i]]

        y_lim = compute_margin(data_axis)
        ax[0, i].plot(t, data_axis, label = "Actual")
        ax[0, i].set_ylim(*y_lim)
        ax[0, i].set_xlabel("t")
        ax[0, i].set_ylabel(AXES[i])

        y_lims.append(y_lim)

    for window_size in window_sizes:
        gdf.window_size = window_size

        gdf.update(data[:window_size])

        try:
            predict = gdf.predict(t)
            
        except ValueError as e:
            print(str(e))
            plt.close(fig)
            return

        for i in range(dim):
            x = t[window_size:]
            y = predict[window_size:, i]

            ax[0, i].plot(x, y, label = f"Window Size = {window_size}", alpha = 0.5)

    ax[0, -1].legend()
    plt.show(block = False)

def coupled_metabolize(
    gdf: GDF,
    data: np.ndarray,
    t: np.ndarray,
    window_sizes: np.ndarray
) -> None:
    dim = data.shape[1]
    fig, ax = plt.subplots(1, dim, squeeze = False)

    y_lims = []
    for i in range(dim):
        data_axis = data[:, [i]]

        y_lim = compute_margin(data_axis)
        ax[0, i].plot(t, data_axis, label = "Actual")
        ax[0, i].set_ylim(*y_lim)
        ax[0, i].set_xlabel("t")
        ax[0, i].set_ylabel(AXES[i])

        y_lims.append(y_lim)

    for window_size in window_sizes:
        predictions = []
        
        gdf.window_size = window_size

        gdf.update(data[:window_size])
        head = window_size

        for _ in range(t.shape[0] - window_size):
            try:
                predict = gdf.predict(window_size + 1)[0]

            except ValueError as e:
                print(str(e))
                plt.close(fig)
                return
            
            predictions.append(predict)
            gdf.update(data[head])

            head += 1

        predictions = np.array(predictions)
        
        for i in range(data.shape[1]):
            x = t[window_size:]
            y = predictions[:, i]

            ax[0, i].plot(x, y, label = f"Window Size = {window_size}", alpha = 0.5)

    ax[0, -1].legend()
    plt.show(block = False)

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

    args = parser.parse_args()

    window_sizes = args.window_size

    roe1, roe1_q, roe1_r, roe1_size = roe_load("shirtv1/roe1/roe1.json")

    roe1_t = np.arange(roe1_size)

    gdf_baseline = GDF(GM_11(), GM_11(), 1)
    gdf_coupled = GDF(GM_MN(), GM_MN(), 1)

    baseline_jump(gdf_baseline, roe1_r, roe1_t, window_sizes)
    baseline_jump(gdf_baseline, roe1_q, roe1_t, window_sizes)
    baseline_metabolize(gdf_baseline, roe1_r, roe1_t, window_sizes)
    baseline_metabolize(gdf_baseline, roe1_q, roe1_t, window_sizes)

    coupled_jump(gdf_coupled, roe1_r, roe1_t, window_sizes)
    coupled_jump(gdf_coupled, roe1_q, roe1_t, window_sizes)
    coupled_metabolize(gdf_coupled, roe1_r, roe1_t, window_sizes)
    coupled_metabolize(gdf_coupled, roe1_q, roe1_t, window_sizes)

    plt.show()

if __name__ == "__main__":
    main()
