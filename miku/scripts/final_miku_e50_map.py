#!/usr/bin/env python
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

EXP = Path("/data0/xbs66/class_project/SVC/miku/exp/miku_official_40k_e50_add")
VIZ = Path("/data0/xbs66/class_project/SVC/miku/exp/miku_official_40k_e100/visualize")
PHONEME_META = VIZ / "phoneme_forward" / "phoneme_frames_manifest_norm.npz"
PHONEME_DIR = VIZ / "phoneme_forward" / "frames_norm"
OUT = EXP / "visualize" / "final_base_map"
OUT.mkdir(parents=True, exist_ok=True)

PCA_DIMS = 50
N_NEIGHBORS = 40
MIN_DIST = 0.10
TARGET_WEIGHT = 0.70
HDB_MIN_CLUSTER_SIZE = 500
HDB_MIN_SAMPLES = 20
HDB_EPSILON = 0.20
SEED = 1234

print("loading data", flush=True)
library = np.load(EXP / "total_fea.npy", mmap_mode="r")
manifest = np.load(PHONEME_META, allow_pickle=False)
clip_ids = manifest["clip_ids"].astype(np.int64)
frame_counts = manifest["frame_counts"].astype(np.int64)
phoneme_names = manifest["phoneme"].astype(str)
pitch_names = manifest["pitch"].astype(str)
batch_names = manifest["batch"].astype(str)
audio_files = manifest["audio_file"].astype(str)

phoneme_features = []
phoneme_labels = []
phoneme_clip_ids = []
phoneme_frame_ids = []
for clip_id, frame_count in zip(clip_ids, frame_counts):
    path = PHONEME_DIR / f"{int(clip_id):04d}.npy"
    encoded = np.load(path, allow_pickle=False)
    if encoded.ndim != 2 or encoded.shape[1] != 768:
        raise ValueError(f"Unexpected phoneme feature shape {encoded.shape}: {path}")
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

# Use a compact supervised subset for UMAP fitting: at most 20 frames per
# phoneme clip. All frames are still available for HDBSCAN purity statistics.
MAX_FRAMES_PER_CLIP_FOR_UMAP = 20
rng = np.random.default_rng(SEED)
starts = np.concatenate(([0], np.cumsum(frame_counts)[:-1])).astype(np.int64)
sample_indices = []
for clip_id, frame_count in zip(clip_ids, frame_counts):
    start = int(starts[clip_id])
    positions = np.arange(start, start + int(frame_count), dtype=np.int64)
    take = min(MAX_FRAMES_PER_CLIP_FOR_UMAP, int(frame_count))
    selected = rng.choice(positions, size=take, replace=False)
    sample_indices.extend(selected.tolist())
sample_indices = np.asarray(sample_indices, dtype=np.int64)
phoneme_features = phoneme_features[sample_indices].astype(np.float32, copy=False)
phoneme_labels = phoneme_labels[sample_indices]
phoneme_clip_ids = phoneme_clip_ids[sample_indices]
phoneme_frame_ids = phoneme_frame_ids[sample_indices]

unique_phonemes = sorted(set(phoneme_labels.tolist()))
phoneme_to_id = {label: idx for idx, label in enumerate(unique_phonemes)}
phoneme_ids = np.asarray([phoneme_to_id[label] for label in phoneme_labels], dtype=np.int32)
print(f"library_frames={len(library):,}", flush=True)
print(f"phoneme_frames_total={int(frame_counts.sum()):,}", flush=True)
print(f"phoneme_frames_for_umap={len(phoneme_features):,}", flush=True)
print(f"phoneme_labels={len(unique_phonemes)}", flush=True)

print("running PCA on combined space", flush=True)
combined_for_pca = np.concatenate(
    [np.asarray(library, dtype=np.float32), phoneme_features], axis=0
)
pca = PCA(n_components=PCA_DIMS, svd_solver="auto", random_state=SEED)
combined_pca = pca.fit_transform(combined_for_pca).astype(np.float32)
library_pca = combined_pca[: len(library)]
phoneme_pca = combined_pca[len(library):]
print(
    f"pca_shape={combined_pca.shape} "
    f"explained_variance_ratio={pca.explained_variance_ratio_.sum():.6f}",
    flush=True,
)

print("fitting supervised UMAP on phoneme-labeled frames", flush=True)
import umap

start_time = time.time()
reducer = umap.UMAP(
    n_components=2,
    n_neighbors=N_NEIGHBORS,
    min_dist=MIN_DIST,
    metric="euclidean",
    target_metric="categorical",
    target_weight=TARGET_WEIGHT,
    random_state=SEED,
    low_memory=True,
    verbose=True,
)
phoneme_embedding = np.asarray(
    reducer.fit_transform(phoneme_pca, y=phoneme_ids), dtype=np.float32
)
print(f"supervised_umap_fit_elapsed={time.time() - start_time:.1f}s", flush=True)

print("projecting retrieval library into supervised embedding", flush=True)
library_embedding = np.asarray(reducer.transform(library_pca), dtype=np.float32)
combined_embedding = np.concatenate([library_embedding, phoneme_embedding], axis=0)
print(f"combined_embedding={combined_embedding.shape}", flush=True)

print("running HDBSCAN", flush=True)
hdbscan_start = time.time()
clusterer = HDBSCAN(
    min_cluster_size=HDB_MIN_CLUSTER_SIZE,
    min_samples=HDB_MIN_SAMPLES,
    cluster_selection_epsilon=HDB_EPSILON,
    cluster_selection_method="leaf",
    metric="euclidean",
)
cluster_ids = np.asarray(clusterer.fit_predict(combined_embedding), dtype=np.int32)
print(f"hdbscan_elapsed={time.time() - hdbscan_start:.1f}s", flush=True)
print(f"clusters={len(set(cluster_ids[cluster_ids >= 0]))}", flush=True)
print(f"noise_points={int(np.sum(cluster_ids < 0)):,}", flush=True)

# For every HDBSCAN cluster, find its dominant phoneme from labeled frames.
library_n = len(library)
phoneme_cluster_ids = cluster_ids[library_n:]
cluster_to_phoneme = {}
cluster_stats = {}
for cid in sorted(set(cluster_ids.tolist())):
    if cid < 0:
        continue
    mask = phoneme_cluster_ids == cid
    if not np.any(mask):
        cluster_to_phoneme[int(cid)] = None
        cluster_stats[int(cid)] = {
            "phoneme_points": 0,
            "library_points": int(np.sum(cluster_ids[:library_n] == cid)),
            "dominant_phoneme": None,
            "purity": 0.0,
        }
        continue
    counts = np.bincount(phoneme_ids[mask], minlength=len(unique_phonemes))
    dominant_id = int(np.argmax(counts))
    purity = float(counts[dominant_id] / counts.sum())
    dominant_phoneme = unique_phonemes[dominant_id]
    cluster_to_phoneme[int(cid)] = dominant_phoneme
    cluster_stats[int(cid)] = {
        "phoneme_points": int(counts.sum()),
        "library_points": int(np.sum(cluster_ids[:library_n] == cid)),
        "dominant_phoneme": dominant_phoneme,
        "purity": purity,
        "phoneme_counts": {
            unique_phonemes[i]: int(counts[i]) for i in np.argsort(counts)[::-1][:10]
        },
    }

# Color points by the dominant phoneme of their HDBSCAN cluster; noise stays gray.
palette = np.concatenate(
    [
        plt.cm.tab20(np.arange(20)),
        plt.cm.tab20b(np.arange(20)),
        plt.cm.tab20c(np.arange(20)),
    ],
    axis=0,
)[: len(unique_phonemes)]
phoneme_to_color = {
    label: palette[idx] for idx, label in enumerate(unique_phonemes)
}

point_colors = np.zeros((len(combined_embedding), 4), dtype=np.float32)
point_colors[:] = (0.55, 0.55, 0.55, 0.35)
for cid, phoneme_label in cluster_to_phoneme.items():
    if phoneme_label is None:
        continue
    mask = cluster_ids == cid
    point_colors[mask] = phoneme_to_color[phoneme_label]

coords_path = OUT / "supervised_umap_hdbscan_coords.npz"
np.savez_compressed(
    coords_path,
    embedding=combined_embedding,
    cluster_ids=cluster_ids,
    is_phoneme=np.concatenate(
        [np.zeros(library_n, dtype=bool), np.ones(len(phoneme_features), dtype=bool)]
    ),
    phoneme_labels=phoneme_labels,
    phoneme_clip_ids=phoneme_clip_ids,
    phoneme_frame_ids=phoneme_frame_ids,
    cluster_to_phoneme=np.asarray(
        json.dumps({str(k): v for k, v in cluster_to_phoneme.items()}), dtype="U"
    ),
    pca_explained_variance_ratio=np.asarray(
        pca.explained_variance_ratio_.sum(), dtype=np.float32
    ),
)
print(f"saved={coords_path}", flush=True)

# Clean image: color by cluster-dominant phoneme; noise gray.
for style, face in (("dark", "#050813"), ("light", "#ffffff")):
    fig, ax = plt.subplots(figsize=(18, 13))
    ax.scatter(
        combined_embedding[:, 0],
        combined_embedding[:, 1],
        s=3,
        c=point_colors,
        alpha=0.50,
        linewidths=0,
        rasterized=True,
    )
    shown_phonemes = sorted(
        set(v for v in cluster_to_phoneme.values() if v is not None)
    )
    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=phoneme_to_color[label], markersize=5)
        for label in shown_phonemes
    ]
    ax.legend(
        handles,
        shown_phonemes,
        title="cluster dominant phoneme",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        ncol=3,
        fontsize=7,
        title_fontsize=8,
        frameon=True,
    )
    ax.set_facecolor(face)
    ax.set_title(
        "Miku e50 final supervised UMAP + HDBSCAN map\n"
        f"{library_n:,} library frames + {len(phoneme_features):,} labeled phoneme frames; "
        f"noise points are gray"
    )
    ax.set_xlabel("supervised UMAP dimension 1")
    ax.set_ylabel("supervised UMAP dimension 2")
    ax.grid(True, alpha=0.15)
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    image_path = OUT / (
        "final_miku_e50_phoneme_map.png"
        if style == "dark"
        else "supervised_umap_hdbscan_light.png"
    )
    fig.savefig(image_path, dpi=200, facecolor=face)
    plt.close(fig)
    print(f"saved={image_path}", flush=True)

summary = {
    "library_frames": int(library_n),
    "phoneme_frames": int(len(phoneme_features)),
    "phoneme_labels": len(unique_phonemes),
    "pca_dims": PCA_DIMS,
    "pca_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
    "umap_n_neighbors": N_NEIGHBORS,
    "umap_min_dist": MIN_DIST,
    "target_weight": TARGET_WEIGHT,
    "hdbscan_min_cluster_size": HDB_MIN_CLUSTER_SIZE,
    "hdbscan_min_samples": HDB_MIN_SAMPLES,
    "hdbscan_epsilon": HDB_EPSILON,
    "hdbscan_clusters": len(cluster_to_phoneme),
    "noise_points": int(np.sum(cluster_ids < 0)),
    "cluster_stats": cluster_stats,
    "coords_npz": str(coords_path),
    "dark_png": str(OUT / "final_miku_e50_phoneme_map.png"),
    "light_png": str(OUT / "supervised_umap_hdbscan_light.png"),
}
summary_path = OUT / "supervised_umap_hdbscan_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
print("done", flush=True)
