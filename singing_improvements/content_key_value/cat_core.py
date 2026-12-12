"""Reusable kNN-SVC CAT primitives for inference and offline prematch."""
import numpy as np


def build_next_id(meta, ntotal):
    nxt = np.full(ntotal, -1, dtype=np.int64)
    for _, start, length in meta["offsets"]:
        s, length = int(start), int(length)
        if s + length <= ntotal:
            nxt[s:s + length - 1] = np.arange(s + 1, s + length)
    return nxt


def optimize_cat_weights(picked, values, nxt, device="cpu", lr=0.1, max_steps=1000):
    """Optimize softmax candidate weights against left/right continuations.

    Returns weights [T,k] and a stats dict. Invalid utterance-boundary
    continuations fall back to the current candidate instead of crossing clips.
    """
    import torch
    import torch.nn.functional as F

    picked = np.asarray(picked, dtype=np.int64)
    T, k = picked.shape
    left_idx = np.maximum(picked - 1, 0)
    right_idx = np.minimum(picked + 1, len(values) - 1)
    valid_left = (picked > 0) & (nxt[left_idx] == picked)
    valid_right = nxt[picked] >= 0
    device = torch.device(device)
    base = torch.from_numpy(values[picked].astype(np.float32)).to(device)
    left = torch.from_numpy(values[left_idx].astype(np.float32)).to(device)
    right = torch.from_numpy(values[right_idx].astype(np.float32)).to(device)
    left = torch.where(torch.from_numpy(valid_left[..., None]).to(device), left, base)
    right = torch.where(torch.from_numpy(valid_right[..., None]).to(device), right, base)

    logits = torch.zeros((T, k), dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam(
        [logits], lr=lr, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=0.0, amsgrad=True)
    best_loss = float("inf")
    best_logits = logits.detach().clone()
    start_loss = None
    last_check = float("inf")
    stale = 0
    steps = 0
    for step in range(max_steps):
        weights = F.softmax(logits, dim=1)
        out = torch.sum(base * weights[..., None], dim=1)
        left_out = torch.sum(left * weights[..., None], dim=1)
        right_out = torch.sum(right * weights[..., None], dim=1)
        if T > 1:
            loss = 0.1 * (
                torch.mean((right_out[:-1] - out[1:]) ** 2)
                + torch.mean((left_out[1:] - out[:-1]) ** 2))
        else:
            loss = torch.mean((out - base[:, 0]) ** 2)
        value = float(loss.detach().cpu())
        if start_loss is None:
            start_loss = value
        if value < best_loss:
            best_loss = value
            best_logits = logits.detach().clone()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        steps = step + 1
        if (step + 1) % 100 == 0:
            stale = stale + 1 if abs(last_check - best_loss) < 1e-6 else 0
            last_check = best_loss
            if stale >= 2:
                break
    weights = F.softmax(best_logits, dim=1).detach().cpu().numpy().astype(np.float32)
    return weights, {
        "weight_loss_start": start_loss or 0.0,
        "weight_loss_end": best_loss,
        "weight_steps": steps,
        "weight_max": float(weights.max(axis=1).mean()),
    }


def weighted_harmonics(picked, weights, harmonics):
    if harmonics is None:
        return None
    return np.sum(harmonics[picked] * weights[..., None], axis=1).astype(np.float32)
