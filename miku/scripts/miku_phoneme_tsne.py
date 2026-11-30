#!/usr/bin/env python
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

EXP = Path("/data0/xbs66/class_project/SVC/miku/exp/miku_official_40k_e100")
VIZ = EXP / "visualize"
PHONEME_META_PATH = VIZ / "phoneme_forward" / "phoneme_features_meta.npz"
OLD_META_PATH = VIZ / "tsne_sample_meta.npz"
TOTAL_FEA_PATH = EXP / "total_fea.npy"
OUT = VIZ
OUT.mkdir(parents=True, exist_ok=True)

PCA_DIMS = 50
PERPLEXITY = 40
SEED = 1234

print("loading metadata", flush=True)
old_meta = np.load(OLD_META_PATH, allow_pickle=False)
phoneme_meta = np.load(PHONEME_META_PATH, allow_pickle=False)
total_fea = np.load(TOTAL_FEA_PATH, mmap_mode="r")

background_indices = old_meta["sample_indices"].astype(np.int64)
background_source_ids = old_meta["source_ids"].astype(np.int32)
background_features = np.asarray(total_fea[background_indices], dtype=np.float32)
phoneme_features = phoneme_meta["features"].astype(np.float32)
phoneme = phoneme_meta["phoneme"].astype(str)
batch = phoneme_meta["batch"].astype(str)
pitch = phoneme_meta["pitch"].astype(str)
midi_note = phoneme_meta["midi_note"].astype(np.int32)

if background_features.ndim != 2 or background_features.shape[1] != 768:
    raise ValueError(f"Unexpected background feature shape: {background_features.shape}")
if phoneme_features.ndim != 2 or phoneme_features.shape[1] != 768:
    raise ValueError(f"Unexpected phoneme feature shape: {phoneme_features.shape}")
if not np.isfinite(background_features).all() or not np.isfinite(phoneme_features).all():
    raise ValueError("Non-finite feature values found")

n_background = len(background_features)
n_phoneme = len(phoneme_features)
combined = np.concatenate([background_features, phoneme_features], axis=0)
print(f"background={n_background} phoneme={n_phoneme} combined={combined.shape}", flush=True)

print("running PCA", flush=True)
pca = PCA(n_components=PCA_DIMS, svd_solver="auto", random_state=SEED)
reduced = pca.fit_transform(combined)
print(
    f"pca_shape={reduced.shape} "
    f"explained_variance_ratio={pca.explained_variance_ratio_.sum():.6f}",
    flush=True,
)

print("running joint t-SNE", flush=True)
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
bg_coords = coords[:n_background]
ph_coords = coords[n_background:]

save_path = OUT / "tsne_phoneme_meta.npz"
np.savez_compressed(
    save_path,
    coords_all=coords,
    is_phoneme=np.concatenate(
        [np.zeros(n_background, dtype=bool), np.ones(n_phoneme, dtype=bool)]
    ),
    background_sample_indices=background_indices,
    background_source_ids=background_source_ids,
    phoneme_indices=np.arange(n_phoneme, dtype=np.int32),
    phoneme=phoneme,
    batch=batch,
    pitch=pitch,
    midi_note=midi_note,
)
print(f"saved={save_path}", flush=True)

phoneme_labels = sorted(set(phoneme.tolist()))
phoneme_to_id = {label: idx for idx, label in enumerate(phoneme_labels)}
palette = np.concatenate(
    [
        plt.cm.tab20(np.arange(20)),
        plt.cm.tab20b(np.arange(20)),
        plt.cm.tab20c(np.arange(20)),
    ],
    axis=0,
)[: len(phoneme_labels)]
colors = np.asarray([palette[phoneme_to_id[label]] for label in phoneme])

def draw_phoneme_points(ax, mask=None, with_background=True):
    if with_background:
        ax.scatter(
            bg_coords[:, 0],
            bg_coords[:, 1],
            s=2,
            alpha=0.14,
            linewidths=0,
            color="#b0b0b0",
            rasterized=True,
            label="retrieval library",
        )
    selected = np.arange(n_phoneme) if mask is None else np.flatnonzero(mask)
    for idx in selected:
        marker = "o" if batch[idx] == "original" else "^"
        ax.scatter(
            ph_coords[idx, 0],
            ph_coords[idx, 1],
            s=18,
            alpha=0.92,
            linewidths=0.18,
            edgecolors="#202020",
            color=colors[idx],
            marker=marker,
        )

fig, ax = plt.subplots(figsize=(15, 12))
draw_phoneme_points(ax, with_background=True)
handles = [
    Line2D([0], [0], marker="o", linestyle="", color=palette[idx], markersize=5)
    for idx in range(len(phoneme_labels))
]
legend = ax.legend(
    handles,
    phoneme_labels,
    title="phoneme",
    loc="upper left",
    bbox_to_anchor=(1.01, 1.0),
    ncol=3,
    fontsize=6,
    title_fontsize=7,
    frameon=True,
)
ax.add_artist(legend)
batch_handles = [
    Line2D([0], [0], marker="o", linestyle="", color="#404040", markersize=6, label="original"),
    Line2D([0], [0], marker="^", linestyle="", color="#404040", markersize=6, label="soft"),
    Line2D([0], [0], marker="o", linestyle="", color="#cfcfcf", markersize=5, alpha=0.6, label="retrieval library"),
]
ax.legend(
    handles=batch_handles,
    loc="lower left",
    bbox_to_anchor=(0.01, 0.01),
    fontsize=7,
    frameon=True,
)
ax.set_title(
    "Miku retrieval library + phoneme-labeled clips\n"
    f"joint PCA({PCA_DIMS}) + t-SNE; {n_background:,} library frames, {n_phoneme:,} phoneme clips"
)
ax.set_xlabel("t-SNE dimension 1")
ax.set_ylabel("t-SNE dimension 2")
ax.grid(True, alpha=0.18)
fig.tight_layout(rect=(0, 0, 0.86, 1))
overlay_path = OUT / "tsne_phoneme_overlay.png"
fig.savefig(overlay_path, dpi=180)
plt.close(fig)
print(f"saved={overlay_path}", flush=True)

fig, ax = plt.subplots(figsize=(15, 12))
draw_phoneme_points(ax, with_background=False)
ax.legend(
    handles,
    phoneme_labels,
    title="phoneme",
    loc="upper left",
    bbox_to_anchor=(1.01, 1.0),
    ncol=3,
    fontsize=6,
    title_fontsize=7,
    frameon=True,
)
ax.set_title(
    "Phoneme-labeled HuBERT features\n"
    f"joint PCA({PCA_DIMS}) + t-SNE; {n_phoneme:,} phoneme clips"
)
ax.set_xlabel("t-SNE dimension 1")
ax.set_ylabel("t-SNE dimension 2")
ax.grid(True, alpha=0.18)
fig.tight_layout(rect=(0, 0, 0.86, 1))
phoneme_only_path = OUT / "tsne_phoneme_only.png"
fig.savefig(phoneme_only_path, dpi=180)
plt.close(fig)
print(f"saved={phoneme_only_path}", flush=True)

summary = {
    "background_frames": int(n_background),
    "phoneme_clips": int(n_phoneme),
    "phoneme_labels": len(phoneme_labels),
    "pca_dims": PCA_DIMS,
    "pca_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
    "perplexity": PERPLEXITY,
    "kl_divergence": float(tsne.kl_divergence_),
    "seed": SEED,
    "output_npz": str(save_path),
    "output_overlay_png": str(overlay_path),
    "output_phoneme_only_png": str(phoneme_only_path),
}
summary_path = OUT / "tsne_phoneme_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
print("done", flush=True)
