#!/usr/bin/env python
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import faiss
from sklearn.decomposition import PCA

EXP = Path("/data0/xbs66/class_project/SVC/miku/exp/miku_official_40k_e100")
VIZ = EXP / "visualize"
PHONEME_META = VIZ / "phoneme_forward" / "phoneme_frames_manifest_norm.npz"
PHONEME_DIR = VIZ / "phoneme_forward" / "frames_norm"
OUT = VIZ / "base_map_phoneme"
OUT.mkdir(parents=True, exist_ok=True)

PCA_DIMS = 50
N_NEIGHBORS = 40
MIN_DIST = 0.05
MAX_PHONEME_FRAMES_FOR_UMAP = 20
SEED = 1234

print("loading library and phoneme metadata", flush=True)
library = np.load(EXP / "total_fea.npy", mmap_mode="r")
manifest = np.load(PHONEME_META, allow_pickle=False)
clip_ids = manifest["clip_ids"].astype(np.int64)
frame_counts = manifest["frame_counts"].astype(np.int64)
phoneme_names = manifest["phoneme"].astype(str)
pitch_names = manifest["pitch"].astype(str)
batch_names = manifest["batch"].astype(str)
audio_files = manifest["audio_file"].astype(str)

# Load all normalized phoneme frames for label propagation.
phoneme_features = []
phoneme_labels = []
phoneme_clip_ids = []
phoneme_frame_ids = []
for clip_id, frame_count in zip(clip_ids, frame_counts):
    path = PHONEME_DIR / f"{int(clip_id):04d}.npy"
    encoded = np.load(path, allow_pickle=False)
    if encoded.ndim != 2 or encoded.shape[1] != 768:
        raise ValueError(f"Unexpected phoneme frame shape {encoded.shape}: {path}")
    if encoded.shape[0] != frame_count:
        raise ValueError(f"Frame count mismatch: {path}")
    phoneme_features.append(encoded.astype(np.float32, copy=False))
    phoneme_labels.extend([phoneme_names[clip_id]] * encoded.shape[0])
    phoneme_clip_ids.extend([int(clip_id)] * encoded.shape[0])
    phoneme_frame_ids.extend(np.arange(encoded.shape[0], dtype=np.int32).tolist())

phoneme_features = np.concatenate(phoneme_features, axis=0).astype(np.float32)
phoneme_labels = np.asarray(phoneme_labels, dtype="U")
phoneme_clip_ids = np.asarray(phoneme_clip_ids, dtype=np.int32)
phoneme_frame_ids = np.asarray(phoneme_frame_ids, dtype=np.int32)
if not np.isfinite(phoneme_features).all():
    raise ValueError("Non-finite phoneme features")
print(f"library_frames={len(library):,}", flush=True)
print(f"phoneme_frames={len(phoneme_features):,}", flush=True)
print(f"phoneme_labels={len(set(phoneme_labels.tolist()))}", flush=True)

# PCA fitted on the retrieval library. Phoneme frames are projected into the
# same space, so label propagation is done in the library's geometry.
print("running PCA", flush=True)
pca = PCA(n_components=PCA_DIMS, svd_solver="auto", random_state=SEED)
library_pca = pca.fit_transform(library).astype(np.float32)
phoneme_pca = pca.transform(phoneme_features).astype(np.float32)
print(
    f"pca_explained_variance_ratio={pca.explained_variance_ratio_.sum():.6f}",
    flush=True,
)

# Nearest-neighbor phoneme label propagation. This gives every retrieval frame
# a semantic color, not just a location.
print("propagating phoneme labels", flush=True)
faiss.omp_set_num_threads(4)
index = faiss.IndexFlatL2(PCA_DIMS)
index.add(np.ascontiguousarray(phoneme_pca, dtype=np.float32))
distances, indices = index.search(
    np.ascontiguousarray(library_pca, dtype=np.float32), 1
)
nearest_phoneme_labels = phoneme_labels[indices[:, 0]].astype("U")
nearest_phoneme_distance = np.sqrt(np.maximum(distances[:, 0], 0)).astype(np.float32)
threshold = float(np.quantile(nearest_phoneme_distance, 0.95))
print(
    f"label_distance_quantiles={np.quantile(nearest_phoneme_distance, [0, .25, .5, .75, .9, .95, .99, 1]).tolist()}",
    flush=True,
)
print(f"label_distance_threshold_p95={threshold:.6f}", flush=True)
confident = nearest_phoneme_distance <= threshold
print(f"confident_library_points={int(confident.sum()):,}", flush=True)

# Use a manageable subset of phoneme frames in the UMAP graph (20 frames/clip)
# while all phoneme frames are still used for label propagation above.
umap_phoneme_features = []
umap_phoneme_labels = []
umap_phoneme_clip_ids = []
umap_phoneme_frame_ids = []
rng = np.random.default_rng(SEED)
for clip_id, frame_count in zip(clip_ids, frame_counts):
    positions = np.arange(int(frame_count), dtype=np.int64)
    take = min(MAX_PHONEME_FRAMES_FOR_UMAP, int(frame_count))
    selected = rng.choice(positions, size=take, replace=False)
    encoded = np.load(
        PHONEME_DIR / f"{int(clip_id):04d}.npy", allow_pickle=False
    )[selected].astype(np.float32, copy=False)
    umap_phoneme_features.append(encoded)
    umap_phoneme_labels.extend([phoneme_names[clip_id]] * take)
    umap_phoneme_clip_ids.extend([int(clip_id)] * take)
    umap_phoneme_frame_ids.extend(selected.astype(np.int32).tolist())

umap_phoneme_features = np.concatenate(umap_phoneme_features, axis=0).astype(np.float32)
umap_phoneme_labels = np.asarray(umap_phoneme_labels, dtype="U")
umap_phoneme_clip_ids = np.asarray(umap_phoneme_clip_ids, dtype=np.int32)
umap_phoneme_frame_ids = np.asarray(umap_phoneme_frame_ids, dtype=np.int32)
umap_phoneme_pca = pca.transform(umap_phoneme_features).astype(np.float32)

combined_pca = np.concatenate([library_pca, umap_phoneme_pca], axis=0)
print(f"umap_input_frames={len(combined_pca):,}", flush=True)

print("running phoneme-aware UMAP", flush=True)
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
combined_coords = np.asarray(
    reducer.fit_transform(combined_pca), dtype=np.float32
)
print(f"umap_elapsed={time.time() - start_time:.1f}s", flush=True)

library_coords = combined_coords[: len(library_pca)]
phoneme_coords = combined_coords[len(library_pca):]

coords_path = OUT / "phoneme_base_map_coords.npz"
np.savez_compressed(
    coords_path,
    library_coords=library_coords,
    phoneme_coords=phoneme_coords,
    library_nearest_phoneme=nearest_phoneme_labels,
    library_nearest_phoneme_distance=nearest_phoneme_distance,
    library_label_confident=confident,
    phoneme_labels=umap_phoneme_labels,
    phoneme_clip_ids=umap_phoneme_clip_ids,
    phoneme_frame_ids=umap_phoneme_frame_ids,
    phoneme_label_distance_threshold=threshold,
    pca_explained_variance_ratio=np.asarray(
        pca.explained_variance_ratio_.sum(), dtype=np.float32
    ),
)
print(f"saved={coords_path}", flush=True)

unique_phonemes = sorted(set(phoneme_labels.tolist()))
phoneme_to_id = {label: idx for idx, label in enumerate(unique_phonemes)}
palette = np.concatenate(
    [
        plt.cm.tab20(np.arange(20)),
        plt.cm.tab20b(np.arange(20)),
        plt.cm.tab20c(np.arange(20)),
    ],
    axis=0,
)[: len(unique_phonemes)]
library_colors = np.asarray(
    [palette[phoneme_to_id[label]] for label in nearest_phoneme_labels]
)
library_colors[~confident] = (0.58, 0.58, 0.58, 0.35)
phoneme_colors = np.asarray(
    [palette[phoneme_to_id[label]] for label in umap_phoneme_labels]
)

def draw_map(ax, style):
    alpha = 0.42 if style == "dark" else 0.50
    ax.scatter(
        library_coords[:, 0],
        library_coords[:, 1],
        s=2,
        c=library_colors,
        alpha=alpha,
        linewidths=0,
        rasterized=True,
    )
    ax.scatter(
        phoneme_coords[:, 0],
        phoneme_coords[:, 1],
        s=4,
        c=phoneme_colors,
        alpha=0.72,
        linewidths=0,
        rasterized=True,
    )

for style, face in (("dark", "#050813"), ("light", "#ffffff")):
    fig, ax = plt.subplots(figsize=(18, 13))
    draw_map(ax, style)
    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=palette[idx], markersize=5)
        for idx in range(len(unique_phonemes))
    ]
    ax.legend(
        handles,
        unique_phonemes,
        title="phoneme",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        ncol=3,
        fontsize=6,
        title_fontsize=7,
        frameon=True,
    )
    ax.set_facecolor(face)
    ax.set_title(
        "Miku phoneme-aware retrieval base map\n"
        f"library points colored by propagated phoneme label; "
        f"{len(library):,} frames, {len(umap_phoneme_features):,} phoneme frames"
    )
    ax.set_xlabel("UMAP dimension 1")
    ax.set_ylabel("UMAP dimension 2")
    ax.grid(True, alpha=0.15)
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    image_path = OUT / f"phoneme_base_map_{style}.png"
    fig.savefig(image_path, dpi=200, facecolor=face)
    plt.close(fig)
    print(f"saved={image_path}", flush=True)

label_counts = {
    label: int(np.sum(nearest_phoneme_labels == label))
    for label in unique_phonemes
}
summary = {
    "library_frames": int(len(library)),
    "phoneme_frames_total": int(len(phoneme_features)),
    "phoneme_frames_for_umap": int(len(umap_phoneme_features)),
    "phoneme_labels": len(unique_phonemes),
    "pca_dims": PCA_DIMS,
    "pca_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
    "n_neighbors": N_NEIGHBORS,
    "min_dist": MIN_DIST,
    "seed": SEED,
    "label_confidence_threshold_p95": threshold,
    "confident_library_points": int(confident.sum()),
    "label_counts": label_counts,
    "coords_npz": str(coords_path),
    "dark_png": str(OUT / "phoneme_base_map_dark.png"),
    "light_png": str(OUT / "phoneme_base_map_light.png"),
}
summary_path = OUT / "phoneme_base_map_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
print("done", flush=True)
