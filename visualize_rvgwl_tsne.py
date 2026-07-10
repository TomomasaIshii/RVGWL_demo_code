"""
Visualize labeled time series by RVG-WL-kernel-based t-SNE.

Expected input CSV format, without a header:
    label,x_0,x_1,...,x_T

Example:
    a,1,31,5,1
    b,2,4,52,4
    c,4,5,6,7

The script also accepts rows such as:
    a,"[1, 31, 5, 1]"
"""

from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

from RVGWL_library import kernel_to_distance, make_rvg, wl_kernel_matrix


def _parse_series_cells(cells: list[str], line_no: int) -> np.ndarray:
    """Parse numeric cells after the label column."""
    cells = [cell.strip() for cell in cells if cell.strip() != ""]
    if not cells:
        raise ValueError(f"line {line_no}: no time-series values found.")

    if len(cells) == 1 and cells[0].startswith("[") and cells[0].endswith("]"):
        values = ast.literal_eval(cells[0])
    else:
        values = cells

    try:
        series = np.asarray([float(v) for v in values], dtype=float)
    except Exception as exc:
        raise ValueError(f"line {line_no}: failed to parse numeric values: {cells}") from exc

    if series.ndim != 1 or len(series) < 2:
        raise ValueError(f"line {line_no}: each time series must be one-dimensional and length >= 2.")
    if not np.isfinite(series).all():
        raise ValueError(f"line {line_no}: time series contains NaN or infinite values.")

    return series


def read_labeled_time_series(path: Path, *, has_header: bool = False) -> tuple[list[str], list[np.ndarray]]:
    """Read labeled time series from CSV."""
    labels: list[str] = []
    series_list: list[np.ndarray] = []

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for line_no, row in enumerate(reader, start=1):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if has_header and line_no == 1:
                continue

            label = row[0].strip()
            if not label:
                raise ValueError(f"line {line_no}: label is empty.")

            series = _parse_series_cells(row[1:], line_no=line_no)
            labels.append(label)
            series_list.append(series)

    if not labels:
        raise ValueError(f"no data rows found in {path}.")

    lengths = {len(s) for s in series_list}
    if len(lengths) != 1:
        raise ValueError(f"all series must have the same length. Found lengths: {sorted(lengths)}")

    return labels, series_list


def compute_embedding(
    labels: list[str],
    series_list: list[np.ndarray],
    *,
    wl_h: int = 2,
    label_type: str = "degree",
    time_window: int | None = None,
    directed: bool = False,
    neighbor_mode: str = "out",
    perplexity: float | None = None,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build RVGs, compute WL kernel/distance matrices, and run t-SNE."""
    graphs = [make_rvg(series, time_window=time_window, directed=directed) for series in series_list]

    K = wl_kernel_matrix(
        graphs,
        h=wl_h,
        include_initial_label=True,
        label_type=label_type,
        normalized=True,
        directed=directed,
        neighbor_mode=neighbor_mode,
    )
    D = kernel_to_distance(K)

    n = len(labels)
    if perplexity is None:
        perplexity = min(30.0, max(2.0, (n - 1) / 3.0))
    if perplexity >= n:
        raise ValueError(f"perplexity must be smaller than the number of samples ({n}).")

    tsne = TSNE(
        n_components=2,
        metric="precomputed",
        method="exact",
        init="random",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=random_state,
    )
    coords = tsne.fit_transform(D)
    return coords, K, D


def save_matrix_csv(matrix: np.ndarray, labels: list[str], output_path: Path) -> None:
    """Save a square matrix with label/index headers."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_names = [f"{label}_{idx:03d}" for idx, label in enumerate(labels)]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", *sample_names])
        for name, row in zip(sample_names, matrix):
            writer.writerow([name, *[f"{float(v):.10f}" for v in row]])


def save_coordinates_csv(coords: np.ndarray, labels: list[str], output_path: Path) -> None:
    """Save t-SNE coordinates."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "tsne_1", "tsne_2"])
        for label, (x, y) in zip(labels, coords):
            writer.writerow([label, f"{float(x):.10f}", f"{float(y):.10f}"])


def plot_embedding(coords: np.ndarray, labels: list[str], output_path: Path) -> None:
    """Create a scatter plot of the t-SNE embedding."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels_array = np.asarray(labels)

    fig, ax = plt.subplots(figsize=(7, 5), dpi=160)
    for label in sorted(set(labels)):
        mask = labels_array == label
        ax.scatter(coords[mask, 0], coords[mask, 1], s=36, alpha=0.85, label=label)

    ax.set_title("t-SNE based on RVG-WL kernel distance")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(title="label")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="RVG-WL-kernel-based t-SNE visualization for labeled time series.")
    parser.add_argument("--input", type=Path, default=Path("data.csv"), help="Input CSV path.")
    parser.add_argument("--output", type=Path, default=Path("rvgwl_tsne.png"), help="Output scatter plot path.")
    parser.add_argument("--coords-output", type=Path, default=Path("rvgwl_tsne_coordinates.csv"), help="Output t-SNE coordinate CSV path.")
    parser.add_argument("--kernel-output", type=Path, default=Path("rvgwl_kernel_matrix.csv"), help="Output WL kernel matrix CSV path.")
    parser.add_argument("--distance-output", type=Path, default=Path("rvgwl_distance_matrix.csv"), help="Output WL-distance matrix CSV path.")
    parser.add_argument("--has-header", action="store_true", help="Set this if the input CSV has a header row.")
    parser.add_argument("--wl-h", type=int, default=2, help="Number of WL refinement iterations.")
    parser.add_argument("--label-type", choices=["degree", "all 0", "index"], default="degree", help="Initial WL vertex label type.")
    parser.add_argument("--time-window", type=int, default=None, help="Maximum time distance for RVG edges.")
    parser.add_argument("--directed", action="store_true", help="Use directed RVGs and directed WL refinement.")
    parser.add_argument("--neighbor-mode", choices=["out", "in"], default="out", help="Directed-WL neighbor mode.")
    parser.add_argument("--perplexity", type=float, default=None, help="t-SNE perplexity. Default is chosen from sample size.")
    parser.add_argument("--random-state", type=int, default=0, help="Random seed for t-SNE.")
    args = parser.parse_args()

    labels, series_list = read_labeled_time_series(args.input, has_header=args.has_header)
    coords, K, D = compute_embedding(
        labels,
        series_list,
        wl_h=args.wl_h,
        label_type=args.label_type,
        time_window=args.time_window,
        directed=args.directed,
        neighbor_mode=args.neighbor_mode,
        perplexity=args.perplexity,
        random_state=args.random_state,
    )

    plot_embedding(coords, labels, args.output)
    save_coordinates_csv(coords, labels, args.coords_output)
    save_matrix_csv(K, labels, args.kernel_output)
    save_matrix_csv(D, labels, args.distance_output)

    print(f"Loaded {len(labels)} time series from {args.input}")
    print(f"Saved plot:        {args.output}")
    print(f"Saved coordinates: {args.coords_output}")
    print(f"Saved kernel:      {args.kernel_output}")
    print(f"Saved distance:    {args.distance_output}")


if __name__ == "__main__":
    main()
