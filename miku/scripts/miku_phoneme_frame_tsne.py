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
PHONEME_MANIFEST = VIZ / "phoneme_forward" / "phoneme_frames_manifest.npz"
PHONEME_FRAME_DIR = VIZ / "phoneme_forward" / "frames"
OLD_META_PATH = VIZ / "tsne_sample_meta.npz"
TOTAL_FEA_PATH = EXP / "total_fea.npy"
OUT = VIZ

MAX_FRAMES_PER_CLIP = 20
PCA_DIMS = 50
PERPLEXITY = 40
SEED = 1234

print("loading metadata", flush=True)
old_meta = np.load(OLD_META_PATH, allow_pickle=False)
phoneme_manifest = np.load(PHONEME_MANIFEST, allow_pickle=False)
total_fea = np.load(TOTAL_FEA_PATH, mmap_mode="r")

background_indices = old_meta["sample_indices"].astype(np.int64)
background_source_ids = old_meta["source_ids"].astype(np.int32)
background_features = np.asarray(total_fea[background_indices], dtype=np.float32)

clip_ids = phoneme_manifest["clip_ids"].astype(np.int64)
frame_counts = phoneme_manifest["frame_counts"].astype(np.int64)
phoneme_labels = phoneme_manifest["phoneme"].astype(str)
pitch_labels = phoneme_manifest["pitch"].astype(str)
batch_labels = phoneme_manifest["batch"].astype(str)
audio_files = phoneme_manifest["audio_file"].astype(str)

rng = np.random.default_rng(SEED)
phoneme_features = []
sampled_local_indices = []
sampled_clip_ids = []
sampled_phoneme = []
sampled_pitch = []
sampled_batch = []
sampled_audio_file = []

for clip_id, frame_count in zip(clip_ids, frame_counts):
    path = PHONEME_FRAME_DIR / f"{int(clip_id):04d}.npy"
    encoded = np.load(path, allow_pickle=False)
    if encoded.ndim != 2 or encoded.shape[1] != 768:
        raise ValueError(f"Unexpected frame feature shape {encoded.shape}: {path}")
    if encoded.shape[0] != frame_count:
        raise ValueError(f"Frame count mismatch for {path}: {encoded.shape[0]} != {frame_count}")

    take = min(MAX_FRAMES_PER_CLIP, int(frame_count))
    local_indices = np.linspace(0, frame_count - 1, take, dtype=np.int64)
    sampled = encoded[local_indices].astype(np.float32, copy=True)
    if not np.isfinite(sampled).all():
        raise ValueError(f"Non-finite sampled features in {path}")

    phoneme_features.append(sampled)
    sampled_local_indices.extend(local_indices.tolist())
    sampled_clip_ids.extend([int(clip_id)] * take)
    sampled_phoneme.extend([phoneme_labels[clip_id]] * take)
    sampled_pitch.extend([pitch_labels[clip_id]] * take)
    sampled_batch.extend([batch_labels[clip_id]] * take)
    sampled_audio_file.extend([audio_files[clip_id]] * take)

phoneme_features = np.concatenate(phoneme_features, axis=0).astype(np.float32)
sampled_local_indices = np.asarray(sampled_local_indices, dtype=np.int32)
sampled_clip_ids = np.asarray(sampled_clip_ids, dtype=np.int32)
sampled_phoneme = np.asarray(sampled_phoneme, dtype="U")
sampled_pitch = np.asarray(sampled_pitch, dtype="U")
sampled_batch = np.asarray(sampled_batch, dtype="U")
sampled_audio_file = np.asarray(sampled_audio_file, dtype="U")

if not np.isfinite(background_features).all() or not np.isfinite(phoneme_features).all():
    raise ValueError("Non-finite feature values found")

n_background = len(background_features)
n_phoneme = len(phoneme_features)
combined = np.concatenate([background_features, phoneme_features], axis=0)
print(f"background_frames={n_background}", flush=True)
print(f"phoneme_frames={n_phoneme}", flush=True)
print(f"combined_shape={combined.shape}", flush=True)

print("running PCA", flush=True)
pca = PCA(n_components=PCA_DIMS, svd_solver="auto", random_state=SEED)
reduced = pca.fit_transform(combined)
print(
    f"pca_shape={reduced.shape} "
    f"explained_variance_ratio={pca.explained_variance_ratio_.sum():.6f}",
    flush=True,
)

print("running joint frame-level t-SNE", flush=True)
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
start_time = time.time()
coords = tsne.fit_transform(reduced).astype(np.float32)
print(f"tsne_elapsed={time.time() - start_time:.1f}s", flush=True)

bg_coords = coords[:n_background]
ph_coords = coords[n_background:]

save_path = OUT / "tsne_phoneme_frames_meta.npz"
np.savez_compressed(
    save_path,
    coords_all=coords,
    is_phoneme=np.concatenate(
        [np.zeros(n_background, dtype=bool), np.ones(n_phoneme, dtype=bool)]
    ),
    background_sample_indices=background_indices,
    background_source_ids=background_source_ids,
    phoneme_clip_ids=sampled_clip_ids,
    phoneme_frame_local_indices=sampled_local_indices,
    phoneme=sampled_phoneme,
    pitch=sampled_pitch,
    batch=sampled_batch,
    audio_file=sampled_audio_file,
)
print(f"saved={save_path}", flush=True)

unique_phonemes = sorted(set(sampled_phoneme.tolist()))
phoneme_to_id = {label: idx for idx, label in enumerate(unique_phonemes)}
palette = np.concatenate(
    [
        plt.cm.tab20(np.arange(20)),
        plt.cm.tab20b(np.arange(20)),
        plt.cm.tab20c(np.arange(20)),
    ],
    axis=0,
)[: len(unique_phonemes)]
point_colors = np.asarray(
    [palette[phoneme_to_id[label]] for label in sampled_phoneme]
)

def draw_frame_points(ax, with_background=True):
    if with_background:
        ax.scatter(
            bg_coords[:, 0],
            bg_coords[:, 1],
            s=2,
            alpha=0.14,
            linewidths=0,
            color="#b0b0b0",
            rasterized=True,
        )
    ax.scatter(
        ph_coords[:, 0],
        ph_coords[:, 1],
        s=4,
        alpha=0.45,
        linewidths=0,
        color=point_colors,
        rasterized=True,
    )

fig, ax = plt.subplots(figsize=(15, 12))
draw_frame_points(ax, with_background=True)
handles = [
    Line2D([0], [0], marker="o", linestyle="", color=palette[idx], markersize=5)
    for idx in range(len(unique_phonemes))
]
legend = ax.legend(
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
ax.add_artist(legend)
batch_handles = [
    Line2D([0], [0], marker="o", linestyle="", color="#cfcfcf", markersize=5, alpha=0.6, label="retrieval library"),
    Line2D([0], [0], marker="o", linestyle="", color="#404040", markersize=5, alpha=0.8, label="phoneme frame"),
]
ax.legend(
    handles=batch_handles,
    loc="lower left",
    bbox_to_anchor=(0.01, 0.01),
    fontsize=7,
    frameon=True,
)
ax.set_title(
    "Miku retrieval library + frame-level phoneme labels\n"
    f"joint PCA({PCA_DIMS}) + t-SNE; {n_background:,} library frames, "
    f"{n_phoneme:,} phoneme frames ({MAX_FRAMES_PER_CLIP}/clip)"
)
ax.set_xlabel("t-SNE dimension 1")
ax.set_ylabel("t-SNE dimension 2")
ax.grid(True, alpha=0.18)
fig.tight_layout(rect=(0, 0, 0.86, 1))
overlay_path = OUT / "tsne_phoneme_frames_overlay.png"
fig.savefig(overlay_path, dpi=180)
plt.close(fig)
print(f"saved={overlay_path}", flush=True)

fig, ax = plt.subplots(figsize=(15, 12))
draw_frame_points(ax, with_background=False)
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
ax.set_title(
    "Frame-level phoneme-labeled HuBERT features\n"
    f"joint PCA({PCA_DIMS}) + t-SNE; {n_phoneme:,} phoneme frames"
)
ax.set_xlabel("t-SNE dimension 1")
ax.set_ylabel("t-SNE dimension 2")
ax.grid(True, alpha=0.18)
fig.tight_layout(rect=(0, 0, 0.86, 1))
phoneme_only_path = OUT / "tsne_phoneme_frames_only.png"
fig.savefig(phoneme_only_path, dpi=180)
plt.close(fig)
print(f"saved={phoneme_only_path}", flush=True)

summary = {
    "background_frames": int(n_background),
    "phoneme_total_frames": int(frame_counts.sum()),
    "phoneme_sampled_frames": int(n_phoneme),
    "phoneme_clips": int(len(clip_ids)),
    "phoneme_labels": len(unique_phonemes),
    "max_frames_per_clip": MAX_FRAMES_PER_CLIP,
    "pca_dims": PCA_DIMS,
    "pca_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
    "perplexity": PERPLEXITY,
    "kl_divergence": float(tsne.kl_divergence_),
    "seed": SEED,
    "output_npz": str(save_path),
    "output_overlay_png": str(overlay_path),
    "output_phoneme_only_png": str(phoneme_only_path),
}
summary_path = OUT / "tsne_phoneme_frames_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
print("done", flush=True)
