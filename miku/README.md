# Miku RVC experiments

Scripts, configs, loss curves, and visualization images generated for the Hatsune Miku RVC experiment on 2026-11-30.

## Layout

- `scripts/`: training and visualization scripts.
- `config/`: RVC training config for the 40k/v2/F0 model.
- `images/`: loss curve, t-SNE, and retrieval-library base maps.
- `reports/`: compact JSON summaries of datasets and embeddings.

## Main experiment

- Training: initialized from official RVC `f0G40k.pth` / `f0D40k.pth`.
- Data: 566 dry-vocal WAVs, 50.81 minutes, sliced into 1,034 training clips.
- Training: 100 epochs, batch size 8, checkpoint every 25 epochs.
- Output: 40k / v2 / F0 model with FAISS retrieval index.

## Visualizations

- `images/training/loss_curves.png`: generator/discriminator/mel/KL loss curves.
- `images/tsne/`: t-SNE comparisons of retrieval features and phoneme-labeled frames.
- `images/base_map/`: PCA + UMAP density map for the retrieval library.
- `images/base_map_phoneme/`: retrieval library with phoneme label propagation.
- `images/base_map_supervised_hdbscan/`: supervised UMAP plus HDBSCAN clustering.

Large WAV datasets, feature files, FAISS indexes, and model weights are intentionally not committed.
