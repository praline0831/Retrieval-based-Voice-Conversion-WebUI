# Miku RVC experiments

Scripts, config, reports, and the final visualization for the Hatsune Miku RVC experiment on 2026-11-30.

## Layout

- `scripts/`: training and visualization scripts.
- `config/miku_official_40k_e50_add.json`: final 40k/v2/F0 training config.
- `scripts/run_train_e50_add.sh`: final 50-epoch training pipeline.
- `scripts/final_miku_e50_map.py`: final-map generation script.
- `images/final_miku_e50_phoneme_map.png`: final e50 retrieval-library base map.
- `images/training/`: loss curves for e100, e50-add, and e50→70 output_v2 continuation.
- `demo_pipeline/`: reusable clean-vocal and song-style fine-tuning scripts.
- `webdemo/`: local FastAPI web demo for song fine-tuning and conversion.
- `reports/`: compact JSON summaries of datasets and embeddings.

## Main experiment

- Training: initialized from official RVC `f0G40k.pth` / `f0D40k.pth`.
- Data: 566 original dry-vocal WAVs plus 67 added consonant WAVs; 633 input segments, 54.37 minutes.
- Training: 50 epochs, batch size 8, checkpoint every 25 epochs.
- Output: 40k / v2 / F0 model with FAISS retrieval index.

## Final visualization

`images/final_miku_e50_phoneme_map.png` is the final retrieval-library map. It uses PCA(50) + supervised UMAP, with phoneme labels from the labeled subset, followed by HDBSCAN denoising and cluster-dominant phoneme coloring. Noise points are gray.

## Training curves

- `images/training/loss_curves_e100.png`: first 100-epoch run.
- `images/training/loss_curves_e50_add.png`: final 50-epoch run with added consonant data.
- `images/training/loss_curves_e50_ft_output_v2.png`: 20-epoch continuation on real output_v2 vocals.

## Web demo

See `webdemo/README.md` for setup and startup. Pipeline scripts in `demo_pipeline/` are executable and can also be run from the command line.

Large WAV datasets, feature files, FAISS indexes, and model weights are intentionally not committed.
