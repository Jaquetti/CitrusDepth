#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Visualizações de treino (rank 0)."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def to_np_img01(rgb_chw: torch.Tensor) -> np.ndarray:
    x = rgb_chw.detach().float().cpu().clamp(0, 1).numpy()
    return np.transpose(x, (1, 2, 0))


def robust_norm(x: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    a, b = np.nanpercentile(x, lo), np.nanpercentile(x, hi)
    if not np.isfinite(a) or not np.isfinite(b) or (b - a) < 1e-9:
        a, b = np.nanmin(x), np.nanmax(x)
        if not np.isfinite(a) or not np.isfinite(b) or (b - a) < 1e-9:
            return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - a) / (b - a), 0, 1).astype(np.float32)


@torch.no_grad()
def save_vis_batch(out_dir: Path, epoch: int, step: int, model: nn.Module,
                   dataset, device: torch.device, n: int = 4, seed: int = 1234,
                   show_lidar: bool = False):
    vis_dir = Path(out_dir) / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed + epoch)
    idxs = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)

    was_training = model.training
    model.eval()

    for k, idx in enumerate(idxs):
        sample = dataset[int(idx)]
        rgb = sample["rgb"].to(device)
        tdepth = sample["teacher_depth"].to(device)

        pred_m = torch.exp(model(rgb.unsqueeze(0))).squeeze(0).squeeze(0)

        rgb_np = to_np_img01(rgb)
        t_np = tdepth.squeeze(0).float().cpu().numpy()
        p_np = pred_m.float().cpu().numpy()
        err_np = np.abs(p_np - t_np)

        # Zera o céu no painel de erro quando há máscara. Sem isso o painel é
        # dominado pelo platô do teacher no céu — que não é supervisionado nem
        # avaliado — e esconde o erro na geometria que de fato importa.
        sky_np = None
        if "sky_mask" in sample:
            sky_np = sample["sky_mask"].squeeze(0).cpu().numpy()
            if sky_np.sum() > 0:
                err_np = np.where(sky_np > 0.5, np.nan, err_np)
            else:
                sky_np = None

        ncols = 5 if show_lidar else 4
        fig, axes = plt.subplots(1, ncols, figsize=(4.4 * ncols, 4))
        axes[0].imshow(rgb_np); axes[0].set_title("RGB")
        axes[1].imshow(robust_norm(t_np), cmap="magma"); axes[1].set_title("Teacher")
        axes[2].imshow(robust_norm(p_np), cmap="magma"); axes[2].set_title("Student")
        axes[3].imshow(robust_norm(err_np), cmap="inferno")
        axes[3].set_title("|erro| (céu excluído)" if sky_np is not None else "|erro|")

        if show_lidar:
            l_np = sample["lidar_depth"].squeeze(0).cpu().numpy()
            lm_np = sample["lidar_mask"].squeeze(0).cpu().numpy()
            overlay = np.zeros((*l_np.shape, 3), dtype=np.float32)
            if lm_np.sum() > 0:
                valid = l_np[lm_np > 0.5]
                lo, hi = float(valid.min()), float(valid.max())
                norm_d = (l_np - lo) / (hi - lo + 1e-6)
                overlay[lm_np > 0.5] = plt.cm.magma(norm_d[lm_np > 0.5])[:, :3]
            axes[4].imshow(rgb_np * 0.5 + overlay * 0.5)
            axes[4].set_title(f"LiDAR ({int(lm_np.sum())} px)")

        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(vis_dir / f"ep{epoch:03d}_step{step:06d}_k{k}.png", dpi=140)
        plt.close(fig)

    if was_training:
        model.train()
