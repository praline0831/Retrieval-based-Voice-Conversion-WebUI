#!/usr/bin/env python
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np
from sklearn.decomposition import PCA

EXP = Path("/data0/xbs66/class_project/SVC/miku/exp/miku_official_40k_e100")
OUT = EXP / "visualize" / "base_map"
OUT.mkdir(parents=True, exist_ok=True)

PCA_DIMS = 50
N_NEIGHBORS = 40
MIN_DIST = 0.05
SEED = 1234

print("loading retrieval library", flush=True)
features = np.load(EXP / "total_fea.npy", mmap_mode="r")
n_frames, n_dims = features.shape
if not np.isfinite(np.asarray(features[:1000])).all():
    raise ValueError("Non-finite values found in retrieval library")
print(f"library={n_frames:,} frames x {n_dims} dims", flush=True)

print("running PCA", flush=True)
pca = PCA(n_components=PCA_DIMS, svd_solver="auto", random_state=SEED)
reduced = pca.fit_transform(features)
print(
    f"pca_shape={reduced.shape} "
    f"explained_variance_ratio={pca.explained_variance_ratio_.sum():.6f}",
    flush=True,
)

print("running UMAP", flush=True)
import umap

start_time = time.time()
reducer = umap.UMAP(
    n_components=2,
    n_neighbors=N_NEIGHBORS,
    min_dist=MIN_DIST,
    metric="euclidean",
    random_state=SEED,
    low_memory=True,
    verbose=True,
)
coords = np.asarray(reducer.fit_transform(reduced), dtype=np.float32)
print(f"umap_elapsed={time.time() - start_time:.1f}s", flush=True)

coords_path = OUT / "base_map_umap_coords.npz"
np.savez_compressed(
    coords_path,
    coords=coords,
    pca_explained_variance_ratio=np.asarray(
        pca.explained_variance_ratio_.sum(), dtype=np.float32
    ),
    params=np.asarray(
        {
            "pca_dims": PCA_DIMS,
            "n_neighbors": N_NEIGHBORS,
            "min_dist": MIN_DIST,
            "seed": SEED,
        }
    ),
)
print(f"saved={coords_path}", flush=True)

# Reconstruct source ids and local frame ids. total_fea was concatenated in
# sorted 3_feature768 order, so this maps every library frame back to file.
feature_files = sorted((EXP / "3_feature768").glob("*.npy"))
if len(feature_files) == 0:
    raise FileNotFoundError(f"No feature files under {EXP / '3_feature768'}")
frame_counts = np.asarray(
    [np.load(path, mmap_mode="r").shape[0] for path in feature_files],
    dtype=np.int64,
)
if frame_counts.sum() != n_frames:
    raise ValueError(
        f"Feature count mismatch: total_fea={n_frames}, "
        f"features={frame_counts.sum()}"
    )
source_ids = np.repeat(np.arange(len(feature_files)), frame_counts).astype(np.int32)
starts = np.concatenate(([0], np.cumsum(frame_counts)[:-1]))
local_frame_ids = (
    np.arange(n_frames, dtype=np.int64) - starts[source_ids]
).astype(np.int32)
source_files = np.asarray([p.name for p in feature_files], dtype="U")

meta_path = OUT / "base_map_frame_meta.npz"
np.savez_compressed(
    meta_path,
    source_ids=source_ids,
    source_files=source_files,
    local_frame_ids=local_frame_ids,
)
print(f"saved={meta_path}", flush=True)

# Dark density base map: this is the one recommended for the live demo.
x, y = coords[:, 0], coords[:, 1]
xmin, xmax = np.quantile(x, [0.0005, 0.9995])
ymin, ymax = np.quantile(y, [0.0005, 0.9995])
pad_x = 0.03 * (xmax - xmin)
pad_y = 0.03 * (ymax - ymin)
xmin, xmax = xmin - pad_x, xmax + pad_x
ymin, ymax = ymin - pad_y, ymax + pad_y

dark_cmap = LinearSegmentedColormap.from_list(
    "miku_dark_density",
    [
        (0.00, "#050813"),
        (0.18, "#0a1a2e"),
        (0.38, "#104b68"),
        (0.58, "#1e8ba3"),
        (0.78, "#5fd6c7"),
        (1.00, "#e8ffff"),
    ],
)
light_cmap = LinearSegmentedColormap.from_list(
    "miku_light_density",
    [
        (0.00, "#ffffff"),
        (0.18, "#eef6ff"),
        (0.38, "#c6dff0"),
        (0.58, "#78a9c8"),
        (0.78, "#3c6f92"),
        (1.00, "#18344b"),
    ],
)

for style, cmap, face in (
    ("dark", dark_cmap, "#050813"),
    ("light", light_cmap, "#ffffff"),
):
    fig, ax = plt.subplots(figsize=(16, 12))
    hb = ax.hexbin(
        x,
        y,
        gridsize=240,
        cmap=cmap,
        bins="log",
        mincnt=1,
        linewidths=0,
        extent=(xmin, xmax, ymin, ymax),
        rasterized=True,
    )
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_facecolor(face)
    ax.set_title(
        "Miku retrieval library base map\n"
        f"PCA({PCA_DIMS}) → UMAP; {n_frames:,} frames"
    )
    ax.set_xlabel("UMAP dimension 1")
    ax.set_ylabel("UMAP dimension 2")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(hb, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label("log frame density")
    cb.outline.set_visible(False)
    fig.tight_layout()
    image_path = OUT / f"base_map_density_{style}.png"
    fig.savefig(image_path, dpi=200, facecolor=face)
    plt.close(fig)
    print(f"saved={image_path}", flush=True)

summary = {
    "library_frames": int(n_frames),
    "input_dims": int(n_dims),
    "pca_dims": PCA_DIMS,
    "pca_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
    "n_neighbors": N_NEIGHBORS,
    "min_dist": MIN_DIST,
    "seed": SEED,
    "umap_elapsed_sec": float(time.time() - start_time),
    "coords_npz": str(coords_path),
    "frame_meta_npz": str(meta_path),
    "density_dark_png": str(OUT / "base_map_density_dark.png"),
    "density_light_png": str(OUT / "base_map_density_light.png"),
}
summary_path = OUT / "base_map_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
print("done", flush=True)
