#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utilitários de treino compartilhados: DDP, freeze, scheduler, logging, validação."""

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional

import math
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .losses import compute_losses, safe_log_depth, teacher_valid_mask
from .metrics import (IMG_STAT_KEYS, accumulate_image_stats,
                      metrics_from_image_stats)


# ══════════════════════════════════════════════════════════
# DDP
# ══════════════════════════════════════════════════════════
def ddp_init():
    """
    Inicializa DDP apenas quando o processo foi lançado por torchrun (WORLD_SIZE
    definido). Sem essa checagem, rodar o script direto — 1 GPU, CPU, ou um
    smoke test — quebrava tentando abrir um process group NCCL.
    """
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))

    if world > 1 and dist.is_available() and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, local_rank, world


def is_main(rank: int) -> bool:
    return rank == 0


def ddp_barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def ddp_all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


# ══════════════════════════════════════════════════════════
# Freeze
# ══════════════════════════════════════════════════════════
def freeze_batchnorm_(module: nn.Module):
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()
            for p in m.parameters(recurse=False):
                p.requires_grad = False


def set_requires_grad_(module: nn.Module, requires_grad: bool):
    for p in module.parameters():
        p.requires_grad = requires_grad


# ══════════════════════════════════════════════════════════
# Scheduler
# ══════════════════════════════════════════════════════════
class WarmupCosine:
    """
    Warmup linear + decaimento cosseno.

    `set_optimizer()` existe porque o optimizer é RECRIADO quando o encoder é
    descongelado. Antes o scheduler guardava a referência ao optimizer antigo e
    seguia atualizando o LR de um objeto descartado — o novo rodava com LR
    constante até o fim do treino, sem nenhum decaimento.
    """

    def __init__(self, optimizer, base_lr, warmup_steps, total_steps, min_lr=0.0):
        self.opt = optimizer
        self.base_lr = base_lr
        self.warmup_steps = max(0, warmup_steps)
        self.total_steps = max(1, total_steps)
        self.min_lr = min_lr
        self.step_idx = 0

    def set_optimizer(self, optimizer, rewarmup_steps: int = 0):
        """
        Reaponta o scheduler para o novo optimizer, preservando o progresso.

        `rewarmup_steps > 0` aplica uma rampa curta a partir do LR atual. Sem ela,
        o encoder recém-descongelado saltava de LR zero (congelado) para o LR cheio
        do cosseno num único step, com um AdamW novo e sem momento acumulado: as
        primeiras atualizações eram grandes o bastante para estourar o fp16 e a
        loss virava NaN em ~100 steps.
        """
        self.opt = optimizer
        self.rewarmup_start = self.step_idx if rewarmup_steps > 0 else None
        self.rewarmup_steps = max(0, rewarmup_steps)
        for pg in self.opt.param_groups:
            pg["lr"] = self.get_lr(self.step_idx)

    def step(self):
        self.step_idx += 1
        lr = self.get_lr(self.step_idx)
        for pg in self.opt.param_groups:
            pg["lr"] = lr

    def get_lr(self, t: int) -> float:
        if self.warmup_steps > 0 and t <= self.warmup_steps:
            return self.base_lr * (t / self.warmup_steps)
        tt = min(t, self.total_steps)
        progress = (tt - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = self.min_lr + (self.base_lr - self.min_lr) * cosine
        return lr * self._rewarmup_factor(t)

    def _rewarmup_factor(self, t: int) -> float:
        """Rampa linear de ~0 a 1 nos `rewarmup_steps` após um descongelamento."""
        start = getattr(self, "rewarmup_start", None)
        if start is None or self.rewarmup_steps <= 0:
            return 1.0
        elapsed = t - start
        if elapsed >= self.rewarmup_steps:
            return 1.0
        return max(1e-3, elapsed / self.rewarmup_steps)


# ══════════════════════════════════════════════════════════
# Logging
# ══════════════════════════════════════════════════════════
def ensure_dir(p: Path):
    Path(p).mkdir(parents=True, exist_ok=True)


def append_csv_row(csv_path: Path, header: List[str], row: Dict):
    is_new = not csv_path.exists()
    ensure_dir(csv_path.parent)
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        if is_new:
            w.writeheader()
        w.writerow(row)


def plot_curves(out_dir: Path, history: Dict[str, List[float]],
                loss_keys: List[str], val_keys: Optional[List[str]] = None):
    ensure_dir(out_dir)
    xs = history.get("epoch", [])
    if not xs:
        return

    val_keys = val_keys or []
    ncols = 2 if val_keys else 1
    fig, axes = plt.subplots(1, ncols, figsize=(8 * ncols, 5), squeeze=False)

    ax = axes[0][0]
    for k in loss_keys:
        if history.get(k):
            ax.plot(xs, history[k], label=k)
    ax.set_xlabel("epoch"); ax.set_ylabel("train loss")
    ax.set_title("Treino"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    if val_keys:
        ax = axes[0][1]
        for k in val_keys:
            if history.get(k) and not all(np.isnan(v) for v in history[k]):
                ax.plot(xs, history[k], label=k, marker="o", ms=3)
        ax.set_xlabel("epoch"); ax.set_ylabel("validação")
        ax.set_title("Validação"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(Path(out_dir) / "curves.png", dpi=160)
    plt.close(fig)


# ══════════════════════════════════════════════════════════
# Validação
# ══════════════════════════════════════════════════════════
@torch.no_grad()
def validate(model: nn.Module, loader, device: torch.device, weights: Dict[str, float],
             use_lidar: bool, fp16: bool = False,
             min_depth: float = 0.1, max_depth: float = 80.0,
             grad_scales: int = 4, sky_floor_m: float = 30.0,
             logl1_w_full: float = 1.0) -> Dict[str, float]:
    """
    Roda o val set e retorna {val_loss, val_<termo>..., val_AbsRel, ...}.

    As métricas de profundidade só são calculadas se `use_lidar` — o único GT
    real disponível é o LiDAR projetado. Sem ele, a seleção de checkpoint cai
    para a val loss contra o teacher.

    Agrega somas de pixels entre ranks para que o resultado independa do número
    de GPUs (média de médias por rank não seria a média global).
    """
    was_training = model.training
    model.eval()

    # Sem consistency em validação: ela mede robustez a jitter, não qualidade.
    val_weights = dict(weights)
    val_weights["cons"] = 0.0

    sum_loss = torch.zeros((), device=device)
    sum_terms: Dict[str, torch.Tensor] = {}
    n_batches = torch.zeros((), device=device)

    stats = torch.zeros(len(IMG_STAT_KEYS), device=device, dtype=torch.float64)

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        tdepth = batch["teacher_depth"].to(device, non_blocking=True)
        lidar_d = batch["lidar_depth"].to(device, non_blocking=True)
        lidar_m = batch["lidar_mask"].to(device, non_blocking=True)

        sky = batch.get("sky_mask")
        if sky is not None:
            sky = sky.to(device, non_blocking=True)

        tmask = teacher_valid_mask(tdepth, min_depth, max_depth, sky_mask=sky)
        log_t = safe_log_depth(tdepth)

        with torch.amp.autocast("cuda", enabled=(fp16 and device.type == "cuda")):
            log_pred = model(rgb)

        log_pred = log_pred.float()
        loss, terms = compute_losses(
            log_pred=log_pred, rgb=rgb, log_teacher=log_t, teacher_mask=tmask,
            weights=val_weights, log_pred_aug=None,
            lidar_depth=lidar_d if use_lidar else None,
            lidar_mask=lidar_m if use_lidar else None,
            sky_mask=sky, grad_scales=grad_scales, sky_floor_m=sky_floor_m,
            logl1_w_full=logl1_w_full,
        )

        sum_loss += loss.detach()
        for k, v in terms.items():
            sum_terms[k] = sum_terms.get(k, torch.zeros((), device=device)) + v.detach()
        n_batches += 1.0

        if use_lidar:
            pred_m = torch.exp(log_pred)
            keep = ((lidar_m > 0.5) & torch.isfinite(lidar_d) & torch.isfinite(pred_m)
                    & (lidar_d > min_depth) & (lidar_d < max_depth) & (pred_m > min_depth))
            stats = accumulate_image_stats(pred_m, lidar_d, keep, stats)

    ddp_all_reduce_sum(sum_loss)
    ddp_all_reduce_sum(n_batches)
    for k in sum_terms:
        ddp_all_reduce_sum(sum_terms[k])

    denom = n_batches.clamp_min(1.0)
    out = {"val_loss": (sum_loss / denom).item()}
    for k, v in sum_terms.items():
        out[f"val_{k}"] = (v / denom).item()

    if use_lidar:
        # Somar entre ranks dá a métrica EXATA sobre o val set inteiro, com memória
        # O(1) e independente do número de GPUs. Agregação POR IMAGEM — a mesma de
        # evaluation/eval_with_gt.py, para que a seleção do best.pt e os números
        # reportados no artigo sejam a mesma quantidade.
        ddp_all_reduce_sum(stats)
        for k, v in metrics_from_image_stats(stats).items():
            out[f"val_{k}"] = v
        out["val_n_img"] = float(stats[0].item())

    if was_training:
        model.train()
    return out


# ══════════════════════════════════════════════════════════
# Seleção de checkpoint
# ══════════════════════════════════════════════════════════
def is_better(metric_name: str, new: float, best: float) -> bool:
    if not np.isfinite(new):
        return False
    if not np.isfinite(best):
        return True
    lower_better = not any(metric_name.endswith(d) for d in ("delta1", "delta2", "delta3"))
    return new < best if lower_better else new > best


def initial_best(metric_name: str) -> float:
    lower_better = not any(metric_name.endswith(d) for d in ("delta1", "delta2", "delta3"))
    return float("inf") if lower_better else float("-inf")
