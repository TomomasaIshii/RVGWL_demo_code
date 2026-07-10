"""
Generate demonstration data for RVG-WL t-SNE visualization.

Output format, without a header:
    label,x_0,x_1,...,x_29

Default data:
    30 increasing random-walk series labeled a
    30 decreasing random-walk series labeled b
    30 zero-drift random-walk series labeled c
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def simulate_random_walk(length: int, drift: float, rng: np.random.Generator, start: float = 0.0) -> np.ndarray:
    """Simulate x[t+1] = x[t] + drift + epsilon[t], epsilon[t] ~ N(0, 1)."""
    if length < 2:
        raise ValueError("length must be at least 2.")

    x = np.empty(length, dtype=float)
    x[0] = float(start)
    for t in range(length - 1):
        x[t + 1] = x[t] + drift + rng.normal(loc=0.0, scale=1.0)
    return x


def generate_demo_rows(length: int = 30, per_label: int = 30, seed: int = 42) -> list[list[str | float]]:
    """Generate labeled pseudo time series."""
    rng = np.random.default_rng(seed)
    specs = [("a", 1.0), ("b", -1.0), ("c", 0.0)]

    rows: list[list[str | float]] = []
    for label, drift in specs:
        for _ in range(per_label):
            series = simulate_random_walk(length=length, drift=drift, rng=rng, start=0.0)
            rows.append([label, *series.tolist()])
    return rows


def write_csv(rows: list[list[str | float]], output_path: Path) -> None:
    """Write rows as CSV, rounding numeric values for readability."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in rows:
            label = row[0]
            values = [f"{float(v):.6f}" for v in row[1:]]
            writer.writerow([label, *values])


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate demo labeled time-series data for RVG-WL experiments.")
    parser.add_argument("--output", type=Path, default=Path("data.csv"), help="Output CSV path.")
    parser.add_argument("--length", type=int, default=30, help="Length of each time series.")
    parser.add_argument("--per-label", type=int, default=30, help="Number of series for each label.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    rows = generate_demo_rows(length=args.length, per_label=args.per_label, seed=args.seed)
    write_csv(rows, args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
