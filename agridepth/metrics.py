#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Métricas de profundidade — fonte única para validação (treino) e avaliação final.
"""

from typing import Dict, Optional

import numpy as np
import torch

METRIC_NAMES = ["AbsRel", "SqRel", "RMSE", "RMSElog", "SILog",
                "delta1", "delta2", "delta3"]

# Menor é melhor para estas; as delta são "maior é melhor".
LOWER_IS_BETTER = {"AbsRel", "SqRel", "RMSE", "RMSElog", "SILog"}


def nan_metrics() -> Dict[str, float]:
    return {k: float("nan") for k in METRIC_NAMES}


@torch.no_grad()
def depth_metrics_torch(pred: torch.Tensor, gt: torch.Tensor,
                        mask: torch.Tensor) -> Dict[str, float]:
    """
    pred/gt: tensores de profundidade em METROS, mesma forma.
    mask: booleano dos pixels válidos.
    """
    if mask.sum() < 10:
        return nan_metrics()

    p = pred[mask].double()
    g = gt[mask].double()

    diff = p - g
    rel = (diff.abs() / g)
    log_diff = torch.log(p) - torch.log(g)
    ratio = torch.maximum(p / g, g / p)

    return {
        "AbsRel": rel.mean().item(),
        "SqRel": ((diff ** 2) / g).mean().item(),
        "RMSE": torch.sqrt((diff ** 2).mean()).item(),
        "RMSElog": torch.sqrt((log_diff ** 2).mean()).item(),
        # clamp_min(0): a variância é E[x²]-E[x]², que pode ficar levemente negativa
        # por cancelamento em float quando o erro é quase constante — e aí o sqrt
        # devolve NaN silencioso no meio de uma tabela de resultados.
        "SILog": (torch.sqrt(((log_diff ** 2).mean() - log_diff.mean() ** 2).clamp_min(0.0))
                  * 100.0).item(),
        "delta1": (ratio < 1.25).double().mean().item(),
        "delta2": (ratio < 1.25 ** 2).double().mean().item(),
        "delta3": (ratio < 1.25 ** 3).double().mean().item(),
    }


@torch.no_grad()
def batch_depth_metrics(pred_m: torch.Tensor, gt_m: torch.Tensor,
                        gt_mask: torch.Tensor,
                        min_depth: float = 0.1,
                        max_depth: float = 80.0) -> Dict[str, float]:
    """Métricas agregadas sobre um batch inteiro (pixels de todas as amostras)."""
    mask = (gt_mask > 0.5) & torch.isfinite(gt_m) & torch.isfinite(pred_m) \
        & (gt_m > min_depth) & (gt_m < max_depth) & (pred_m > min_depth)
    return depth_metrics_torch(pred_m, gt_m, mask)


# ── Estatísticas suficientes, agregadas POR IMAGEM ────────
# A métrica é calculada por imagem e só então promediada entre imagens. É a
# convenção da literatura (KITTI/NYU) e é o que `evaluation/eval_with_gt.py`
# reporta — que é de onde saem os números do artigo.
#
# A versão anterior agregava por PIXEL (uma única média sobre os pixels válidos de
# todas as imagens juntas). As duas divergem sempre que o número de pixels válidos
# varia entre frames, e aqui varia muito: mediana de 6.549 pontos de LiDAR por
# frame, com saltos de até 48% entre frames vizinhos. Na agregação por pixel um
# frame com 20.000 pontos pesa 100x mais que um com 200.
#
# Isso importa porque `validate()` escolhe o `best.pt`. Com duas convenções no
# repositório, o checkpoint era selecionado por uma quantidade e reportado por
# outra. Agora há uma só.
#
# As somas continuam O(1) em memória e somáveis entre ranks DDP — o que muda é a
# unidade somada: soma de métricas-por-imagem e contagem de imagens, em vez de
# soma de resíduos-por-pixel e contagem de pixels.
IMG_STAT_KEYS = ["n_img"] + METRIC_NAMES


@torch.no_grad()
def accumulate_image_stats(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor,
                           stats: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Acumula a soma das métricas POR IMAGEM e a contagem de imagens.

    pred/gt/mask têm dimensão de batch à frente ([B,...]); cada item é uma imagem.
    Imagens com menos de 10 pixels válidos são puladas — o mesmo corte de
    `compute_depth_metrics`, para que treino e avaliação final descartem
    exatamente os mesmos frames.

    Retorna um tensor [len(IMG_STAT_KEYS)] somável via all_reduce.
    """
    device = pred.device
    if stats is None:
        stats = torch.zeros(len(IMG_STAT_KEYS), device=device, dtype=torch.float64)

    one = torch.ones((), device=device, dtype=torch.float64)
    for i in range(pred.shape[0]):
        mi = mask[i]
        if int(mi.sum()) < 10:
            continue
        # Indexa antes de converter: só os pixels válidos viram float64, então o
        # custo não escala com a resolução do frame.
        p = pred[i][mi].double()
        g = gt[i][mi].double()

        diff = p - g
        log_diff = torch.log(p) - torch.log(g)
        ratio = torch.maximum(p / g, g / p)
        ld_sq = (log_diff ** 2).mean()

        stats += torch.stack([
            one,
            (diff.abs() / g).mean(),
            ((diff ** 2) / g).mean(),
            torch.sqrt((diff ** 2).mean()),
            torch.sqrt(ld_sq),
            torch.sqrt((ld_sq - log_diff.mean() ** 2).clamp_min(0.0)) * 100.0,
            (ratio < 1.25).double().mean(),
            (ratio < 1.25 ** 2).double().mean(),
            (ratio < 1.25 ** 3).double().mean(),
        ])
    return stats


def metrics_from_image_stats(stats: torch.Tensor) -> Dict[str, float]:
    s = stats.tolist()
    n_img = s[0]
    if n_img < 1:
        return nan_metrics()
    return {k: v / n_img for k, v in zip(METRIC_NAMES, s[1:])}


def compute_depth_metrics(pred: np.ndarray, gt: np.ndarray,
                          min_depth: float = 0.1,
                          max_depth: float = 80.0,
                          extra_mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Wrapper numpy (usado por evaluation/eval_with_gt.py)."""
    valid = (np.isfinite(gt) & (gt > min_depth) & (gt < max_depth)
             & np.isfinite(pred) & (pred > min_depth))
    if extra_mask is not None:
        valid &= extra_mask.astype(bool)

    n_valid = int(valid.sum())
    if n_valid < 10:
        out = nan_metrics()
        out["n_valid_px"] = n_valid
        return out

    out = depth_metrics_torch(
        torch.from_numpy(np.asarray(pred, dtype=np.float64)),
        torch.from_numpy(np.asarray(gt, dtype=np.float64)),
        torch.from_numpy(valid),
    )
    out["n_valid_px"] = n_valid
    return out
