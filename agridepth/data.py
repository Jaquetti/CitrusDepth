#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset do AgriDepth — RGB + cache do teacher (denso) + LiDAR opcional (esparso).

Usado pelas duas etapas: a Etapa 1 simplesmente não passa `lidar_depth_dir`.
"""

import hashlib
import os
import random
import zipfile
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


# ══════════════════════════════════════════════════════════
# IO
# ══════════════════════════════════════════════════════════
def sha1_of_path(p: Path) -> str:
    return hashlib.sha1(str(p).encode("utf-8")).hexdigest()


def list_images(rgb_dir: Path) -> List[Path]:
    files = [p for p in rgb_dir.rglob("*")
             if p.is_file() and p.suffix.lower() in IMG_EXTS]
    files.sort()
    return files


def resize_hw(img: Image.Image, h: int, w: int) -> Image.Image:
    return img.resize((w, h), Image.BILINEAR)


def pil_to_tensor_rgb01(pil_img: Image.Image) -> torch.Tensor:
    arr = np.array(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def depth_np_to_tensor(depth_m: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(depth_m.astype(np.float32))[None, ...].contiguous()


def atomic_save_npz_compressed(path: Path, **arrays):
    """
    Escrita atômica: o temporário SEMPRE termina em .npz (senão numpy acrescenta
    a extensão e o os.replace aponta para o arquivo errado).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp").with_suffix(".npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def safe_load_depth_npz(cp: Path) -> np.ndarray:
    try:
        with np.load(cp) as z:
            return z["depth"].astype(np.float32)
    except (KeyError, OSError, zipfile.BadZipFile, zlib.error, ValueError) as e:
        raise RuntimeError(f"Cache npz corrompido: {cp} ({type(e).__name__}: {e})") from e


def resize_depth_np(depth: np.ndarray, h: int, w: int) -> np.ndarray:
    if depth.shape == (h, w):
        return depth
    t = torch.from_numpy(depth)[None, None]
    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
    return t[0, 0].numpy().astype(np.float32)


def load_lidar_depth_png16(path: Path, h: int, w: int,
                           min_depth: float = 0.3, max_depth: float = 80.0,
                           mask_path: Optional[Path] = None
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Carrega depth LiDAR de PNG uint16 (mm → metros). Depth e máscara usam
    INTER_NEAREST: interpolar profundidade esparsa inventa pontos entre feixes.
    """
    import cv2

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=bool)
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    if raw.shape != (h, w):
        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)

    depth_m = raw.astype(np.float32) / 1000.0
    mask = (depth_m > min_depth) & (depth_m < max_depth) & np.isfinite(depth_m)

    # Máscara explícita de validade (mask_valid_lidar/), quando existir.
    if mask_path is not None and mask_path.exists():
        mraw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mraw is not None:
            if mraw.ndim == 3:
                mraw = mraw[:, :, 0]
            if mraw.shape != (h, w):
                mraw = cv2.resize(mraw, (w, h), interpolation=cv2.INTER_NEAREST)
            mask &= mraw > 127

    return depth_m, mask


def load_binary_mask_png(path: Path, h: int, w: int) -> np.ndarray:
    """
    Carrega máscara binária (uint8 0/255) como float32 0.0/1.0.

    INTER_NEAREST: interpolar uma máscara binária cria valores intermediários que
    viram bordas de meia-validade depois do threshold.
    """
    import cv2

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return np.zeros((h, w), dtype=np.float32)
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    if raw.shape != (h, w):
        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
    return (raw > 127).astype(np.float32)


# ══════════════════════════════════════════════════════════
# Augment
# ══════════════════════════════════════════════════════════
def augment_rgb_pil(img: Image.Image, rng: random.Random,
                    strength: float = 0.1) -> Image.Image:
    """
    Jitter fotométrico. `strength` é a amplitude relativa: 0.1 = ±10%.

    ATENÇÃO AO HISTÓRICO: até esta versão esta função só era chamada para gerar a
    VISTA DE CONSISTÊNCIA (`rgb_aug`), usada pelo termo `cons` — que está zerado
    por default. A imagem que o modelo via no treino passava apenas pelo flip
    horizontal, sem jitter nenhum. Ver `--aug_photo` no trainer.
    """
    if strength <= 0:
        return img
    lo, hi = 1.0 - strength, 1.0 + strength
    if rng.random() < 0.9:
        img = ImageEnhance.Brightness(img).enhance(lo + (hi - lo) * rng.random())
        img = ImageEnhance.Contrast(img).enhance(lo + (hi - lo) * rng.random())
        img = ImageEnhance.Color(img).enhance(lo + (hi - lo) * rng.random())
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.2 + 0.8 * rng.random()))
    return img


def random_erase_rgb(img: Image.Image, rng: random.Random,
                     p: float = 0.0, max_frac: float = 0.15) -> Image.Image:
    """
    Apaga um retângulo do RGB, deixando o ALVO intacto.

    Força o modelo a inferir profundidade por contexto em vez de decorar textura
    local — que é o que um modelo em sobreajuste faz. Seguro para profundidade:
    só mexe na entrada, a geometria do alvo não muda.
    """
    if p <= 0 or rng.random() >= p:
        return img
    w, h = img.size
    ew = int(w * (0.05 + (max_frac - 0.05) * rng.random()))
    eh = int(h * (0.05 + (max_frac - 0.05) * rng.random()))
    x = rng.randint(0, max(0, w - ew))
    y = rng.randint(0, max(0, h - eh))
    img = img.copy()
    img.paste((rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)),
              (x, y, x + ew, y + eh))
    return img


def hflip_all(img: Image.Image, *depths: np.ndarray):
    out = [img.transpose(Image.FLIP_LEFT_RIGHT)]
    out += [np.ascontiguousarray(d[:, ::-1]) for d in depths]
    return tuple(out)


# ══════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════
class DepthDataset(Dataset):
    """
    Supervisão densa (cache do teacher) + LiDAR esparso opcional.

    augment=True  → flip horizontal + jitter fotométrico, variando A CADA ÉPOCA.
                    Chame `set_epoch(epoch)` antes de iterar (o sampler DDP já
                    exige isso de qualquer forma).
    augment=False → determinístico, para validação.

    A augmentation antiga usava `random.Random(seed + idx)`, o que dava sempre o
    MESMO flip e o MESMO jitter para cada imagem em todas as épocas — na prática
    um dataset fixo com metade das imagens permanentemente espelhada.
    """

    def __init__(self,
                 rgb_paths: List[Path],
                 cache_dir: Path,
                 h: int, w: int,
                 lidar_depth_dir: Optional[Path] = None,
                 lidar_mask_dir: Optional[Path] = None,
                 sky_mask_dir: Optional[Path] = None,
                 augment: bool = True,
                 min_depth: float = 0.3,
                 max_depth: float = 80.0,
                 need_aug_view: bool = False,
                 seed: int = 1337,
                 max_retries: int = 12,
                 aug_photo: float = 0.0,
                 aug_erase: float = 0.0):
        self.rgb_paths = list(rgb_paths)
        self.cache_dir = Path(cache_dir)
        self.h, self.w = h, w
        self.augment = augment
        self.min_depth, self.max_depth = min_depth, max_depth
        self.need_aug_view = need_aug_view
        self.seed = seed
        self.max_retries = max_retries
        self.aug_photo = aug_photo
        self.aug_erase = aug_erase
        self.epoch = 0

        self.lidar_lookup: Dict[str, Path] = {}
        if lidar_depth_dir is not None and Path(lidar_depth_dir).exists():
            for p in Path(lidar_depth_dir).rglob("*.png"):
                self.lidar_lookup[p.stem] = p

        self.mask_lookup: Dict[str, Path] = {}
        if lidar_mask_dir is not None and Path(lidar_mask_dir).exists():
            for p in Path(lidar_mask_dir).rglob("*.png"):
                self.mask_lookup[p.stem] = p

        # Máscara de céu (1 = céu): pixels a EXCLUIR da supervisão do teacher.
        self.sky_lookup: Dict[str, Path] = {}
        if sky_mask_dir is not None and Path(sky_mask_dir).exists():
            for p in Path(sky_mask_dir).rglob("*.png"):
                self.sky_lookup[p.stem] = p

    @property
    def has_lidar(self) -> bool:
        return len(self.lidar_lookup) > 0

    @property
    def has_sky(self) -> bool:
        return len(self.sky_lookup) > 0

    def sky_coverage(self) -> float:
        """Fração de frames com máscara de céu — 0.0 se nenhuma foi encontrada."""
        if not self.rgb_paths:
            return 0.0
        hits = sum(1 for p in self.rgb_paths if p.stem in self.sky_lookup)
        return hits / len(self.rgb_paths)

    def set_epoch(self, epoch: int):
        """Varia a augmentation entre épocas mantendo tudo reprodutível."""
        self.epoch = int(epoch)

    def _cache_path(self, rgb_path: Path) -> Path:
        return self.cache_dir / f"{sha1_of_path(rgb_path)}.npz"

    def __len__(self):
        return len(self.rgb_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        for attempt in range(self.max_retries):
            j = (idx + attempt) % len(self.rgb_paths)
            p = self.rgb_paths[j]

            cp = self._cache_path(p)
            if not cp.exists():
                continue
            try:
                teacher_depth = safe_load_depth_npz(cp)
            except RuntimeError:
                try:
                    cp.unlink(missing_ok=True)
                except OSError:
                    pass
                continue

            img = resize_hw(Image.open(p).convert("RGB"), self.h, self.w)
            teacher_depth = resize_depth_np(teacher_depth, self.h, self.w)

            stem = p.stem
            if stem in self.lidar_lookup:
                lidar_depth, lidar_mask = load_lidar_depth_png16(
                    self.lidar_lookup[stem], self.h, self.w,
                    self.min_depth, self.max_depth,
                    mask_path=self.mask_lookup.get(stem),
                )
            else:
                lidar_depth = np.zeros((self.h, self.w), dtype=np.float32)
                lidar_mask = np.zeros((self.h, self.w), dtype=bool)

            lidar_mask_f = lidar_mask.astype(np.float32)

            # Zeros quando não há máscara: o DataLoader precisa da chave presente em
            # TODA amostra para fazer collate, e "nenhum pixel de céu" é o neutro
            # correto para teacher_valid_mask.
            if stem in self.sky_lookup:
                sky_mask = load_binary_mask_png(self.sky_lookup[stem], self.h, self.w)
            else:
                sky_mask = np.zeros((self.h, self.w), dtype=np.float32)

            if self.augment:
                rng = random.Random(self.seed * 1_000_003 + self.epoch * 100_003 + j)
                if rng.random() < 0.5:
                    # A máscara de céu TEM de virar junto com a imagem, senão ela
                    # passa a excluir o lado errado do frame.
                    img, teacher_depth, lidar_depth, lidar_mask_f, sky_mask = hflip_all(
                        img, teacher_depth, lidar_depth, lidar_mask_f, sky_mask
                    )
                # A vista de consistencia usa um SORTEIO DIFERENTE do da vista
                # principal — senao o termo `cons` compararia a imagem consigo
                # mesma e mediria zero.
                img_aug = (augment_rgb_pil(img.copy(), rng, max(self.aug_photo, 0.1))
                           if self.need_aug_view else None)
                # Jitter na vista PRINCIPAL: e esta que o modelo ve. Ate esta
                # versao ela so passava pelo flip.
                if self.aug_photo > 0 or self.aug_erase > 0:
                    img = augment_rgb_pil(img, rng, self.aug_photo)
                    img = random_erase_rgb(img, rng, self.aug_erase)
            else:
                img_aug = None

            out = {
                "rgb": pil_to_tensor_rgb01(img),
                "teacher_depth": depth_np_to_tensor(teacher_depth),
                "lidar_depth": depth_np_to_tensor(lidar_depth),
                "lidar_mask": depth_np_to_tensor(lidar_mask_f),
                "sky_mask": depth_np_to_tensor(sky_mask),
            }
            # O DataLoader não faz collate de None: só inclui a vista aumentada
            # quando ela é de fato usada (w_cons > 0).
            if img_aug is not None:
                out["rgb_aug"] = pil_to_tensor_rgb01(img_aug)
            return out

        raise RuntimeError(
            f"{self.max_retries} caches ausentes/corrompidos seguidos a partir do "
            f"índice {idx}. Refaça o cache-teacher."
        )
