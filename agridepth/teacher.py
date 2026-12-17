#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Geração do cache de predições do teacher (DA3 Metric Large), em DDP."""

import json
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from .data import (atomic_save_npz_compressed, list_images, resize_depth_np,
                   resize_hw, sha1_of_path)
from .train_utils import ddp_barrier, ddp_init, is_main

TEACHER_IDS = {
    "large_metric": "depth-anything/da3metric-large",
    "da3_large_metric": "depth-anything/da3metric-large",
    "large-metric": "depth-anything/da3metric-large",
}


def load_teacher(variant: str, device: torch.device):
    from depth_anything_3.api import DepthAnything3

    key = variant.lower()
    if key not in TEACHER_IDS:
        raise ValueError(f"Teacher variant desconhecida: {variant}. "
                         f"Disponíveis: {sorted(set(TEACHER_IDS))}")
    teacher = DepthAnything3.from_pretrained(TEACHER_IDS[key]).to(device)
    teacher.eval()
    return teacher


@torch.no_grad()
def teacher_predict_metric_batch(teacher, pil_imgs: List[Image.Image],
                                 export_dir: str) -> np.ndarray:
    pred = teacher.inference(pil_imgs, export_dir=export_dir, export_format="mini_npz")
    d = pred.depth
    if isinstance(d, torch.Tensor):
        d = d.detach().cpu().numpy()
    d = np.asarray(d, dtype=np.float32)
    if d.ndim != 3:
        raise RuntimeError(f"Teacher depth shape inesperado: {d.shape} (esperado [N,H,W])")
    return d


class _PathDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return {"path": str(self.paths[i])}


@torch.no_grad()
def cache_teacher_ddp(rgb_dir: Path, cache_dir: Path, h: int, w: int,
                      teacher_variant: str, teacher_batch: int):
    rank, local_rank, world = ddp_init()
    device = torch.device("cuda", local_rank)

    cache_dir.mkdir(parents=True, exist_ok=True)
    rgb_paths = list_images(rgb_dir)
    if not rgb_paths:
        raise RuntimeError(f"Nenhuma imagem em {rgb_dir}")

    teacher = load_teacher(teacher_variant, device)
    tmp_dir = cache_dir / "_da3_tmp" / f"rank{rank}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ds = _PathDataset(rgb_paths)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=False)
    dl = DataLoader(ds, batch_size=1, sampler=sampler, num_workers=2, pin_memory=True)

    def flush(paths: List[Path]):
        imgs, outs = [], []
        for pp in paths:
            out = cache_dir / f"{sha1_of_path(pp)}.npz"
            if out.exists():
                continue
            imgs.append(resize_hw(Image.open(pp).convert("RGB"), h, w))
            outs.append(out)
        if not imgs:
            return
        depth_batch = teacher_predict_metric_batch(teacher, imgs, export_dir=str(tmp_dir))
        if depth_batch.shape[0] != len(outs):
            raise RuntimeError(f"Teacher retornou N={depth_batch.shape[0]}, esperava {len(outs)}")
        for i, out in enumerate(outs):
            atomic_save_npz_compressed(out, depth=resize_depth_np(depth_batch[i], h, w))

    pending: List[Path] = []
    for it, batch in enumerate(dl, 1):
        p = Path(batch["path"][0])
        if (cache_dir / f"{sha1_of_path(p)}.npz").exists():
            continue
        pending.append(p)
        if len(pending) >= max(1, teacher_batch):
            flush(pending)
            pending = []
        if is_main(rank) and it % 500 == 0:
            print(f"[cache rank0] iter={it}, pending={len(pending)}")
    flush(pending)

    ddp_barrier()
    if is_main(rank):
        (cache_dir / "cache_meta.json").write_text(
            json.dumps({"rgb_dir": str(rgb_dir), "h": h, "w": w,
                        "teacher_variant": teacher_variant}, indent=2),
            encoding="utf-8")
        print("✅ Cache do teacher finalizado (DDP).")
