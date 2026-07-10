# RVG-WL t-SNE demo

This demo characterizes labeled time series by Rising Visibility Graphs (RVGs), computes a Weisfeiler--Lehman (WL) subtree-kernel matrix between the RVGs, converts the kernel matrix to a distance matrix, and visualizes the samples with t-SNE.

## Files

- `RVGWL_library.py`: RVG construction and WL subtree-kernel definitions.
- `generate_data.py`: creates a demonstration `data.csv`.
- `visualize_rvgwl_tsne.py`: reads `data.csv`, computes RVG-WL similarities, and produces a t-SNE plot.
- `data.csv`: generated pseudo data, with rows of the form `label,x_0,x_1,...,x_29`.

## Generate demo data

```bash
python generate_data.py --output data.csv --length 30 --per-label 100 --seed 42
```

The generated data follows the recurrence

```text
x[t+1] = x[t] + drift + epsilon[t], epsilon[t] ~ N(0, 1)
```

with drift `+1` for label `a`, `-1` for label `b`, and `0` for label `c`.

## Run visualization

```bash
python visualize_rvgwl_tsne.py --input data.csv --output rvgwl_tsne_directed.png --directed
```

Main outputs:

- `rvgwl_tsne.png`: t-SNE scatter plot.
- `rvgwl_tsne_coordinates.csv`: t-SNE coordinates.
- `rvgwl_kernel_matrix.csv`: normalized WL kernel matrix.
- `rvgwl_distance_matrix.csv`: distance matrix used by t-SNE.

## Input CSV format

No header is required:

```csv
a,1,31,5,1
b,2,4,52,4
c,4,5,6,7
```

Rows such as `a,"[1, 31, 5, 1]"` are also accepted.
