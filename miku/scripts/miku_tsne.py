#!/usr/bin/env python
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

EXP = Path("/data0/xbs66/class_project/SVC/miku/exp/miku_official_40k_e100")
OUT = EXP / "visualize"
OUT.mkdir(parents=True, exist_ok=True)
TOTAL_FEA = EXP / "total_fea.npy"
FEATURE_DIR = EXP / "3_feature768"
MAX_FRAMES_PER_FILE = 20
PERPLEXITY = 40
PCA_DIMS = 50
SEED = 1234

rng = np.random.default_rng(SEED)
feature_files = sorted(FEATURE_DIR.glob("*.npy"))
if not feature_files:
    raise FileNotFoundError(f"No feature files under {FEATURE_DIR}")

frame_counts = np.asarray(
    [np.load(path, mmap_mode="r").shape[0] for path in feature_files], dtype=np.int64
)
offsets = np.concatenate(([0], np.cumsum(frame_counts)))

sample_indices = []
source_ids = []
source_frame_indices = []
for source_id, (path, count) in enumerate(zip(feature_files, frame_counts)):
    start = int(offsets[source_id])
    end = int(offsets[source_id + 1])
    positions = np.arange(start, end)
    take = min(MAX_FRAMES_PER_FILE, int(count))
    selected = rng.choice(positions, size=take, replace=False)
    sample_indices.extend(selected.tolist())
    source_ids.extend([source_id] * take)
    source_frame_indices.extend((selected - start).tolist())

sample_indices = np.asarray(sample_indices, dtype=np.int64)
source_ids = np.asarray(source_ids, dtype=np.int32)
source_frame_indices = np.asarray(source_frame_indices, dtype=np.int32)

print(f"feature_files={len(feature_files)}")
print(f"total_frames={int(frame_counts.sum())}")
print(f"sampled_frames={len(sample_indices)}")
print("loading sampled features", flush=True)
features = np.load(TOTAL_FEA, mmap_mode="r")[sample_indices].astype(np.float32, copy=True)
if not np.isfinite(features).all():
    raise ValueError("Non-finite values found in sampled features")

print(f"input_shape={features.shape}", flush=True)
print("running PCA", flush=True)
pca = PCA(n_components=PCA_DIMS, svd_solver="auto", random_state=SEED)
reduced = pca.fit_transform(features)
print(f"pca_shape={reduced.shape} explained_variance_ratio={pca.explained_variance_ratio_.sum():.6f}", flush=True)

print("running t-SNE", flush=True)
tsne = TSNE(
    n_components=2,
    perplexity=PERPLEXITY,
    init="pca",
    learning_rate="auto",
    method="barnes_hut",
    angle=0.5,
    max_iter=1000,
    random_state=SEED,
    verbose=1,
)
coords = tsne.fit_transform(reduced).astype(np.float32)

meta_path = OUT / "tsne_sample_meta.npz"
np.savez_compressed(
    meta_path,
    coords=coords,
    sample_indices=sample_indices,
    source_ids=source_ids,
    source_frame_indices=source_frame_indices,
    source_files=np.asarray([path.name for path in feature_files], dtype="U"),
)
print(f"saved={meta_path}", flush=True)

fig, ax = plt.subplots(figsize=(12, 12))
ax.scatter(
    coords[:, 0],
    coords[:, 1],
    s=3,
    alpha=0.35,
    linewidths=0,
    color="#2b7bba",
    rasterized=True,
)
ax.set_title(
    "Miku RVC retrieval library\n"
    f"t-SNE of sampled HuBERT features ({len(coords):,} frames, {len(feature_files):,} segments)"
)
ax.set_xlabel("t-SNE dimension 1")
ax.set_ylabel("t-SNE dimension 2")
ax.grid(True, alpha=0.2)
fig.tight_layout()
plot_path = OUT / "tsne_scatter.png"
fig.savefig(plot_path, dpi=180)
plt.close(fig)
print(f"saved={plot_path}", flush=True)

summary = {
    "input_total_frames": int(frame_counts.sum()),
    "sampled_frames": int(len(coords)),
    "feature_files": int(len(feature_files)),
    "max_frames_per_file": MAX_FRAMES_PER_FILE,
    "pca_dims": PCA_DIMS,
    "pca_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
    "perplexity": PERPLEXITY,
    "kl_divergence": float(tsne.kl_divergence_),
    "seed": SEED,
    "output_npz": str(meta_path),
    "output_png": str(plot_path),
}
summary_path = OUT / "tsne_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
