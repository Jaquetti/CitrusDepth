#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_with_gt.py  v4
────────────────────
Avalia modelos de depth usando dataset com RGB + depth GT real (LiDAR projetado).

Modelos suportados:
  - Student MobileNetV3 (log-depth output, nosso)
  - AgriDepth (sigmoid output, metric, nosso)
  - Depth Anything V2 Metric S/B/L (HuggingFace)
  - Depth Anything V1 Large (relativo, HuggingFace)
  - ZoeDepth NK/N/K (HuggingFace Transformers)
  - Apple DepthPro (HuggingFace Transformers)
  - MiDaS v3.1 DPT-Large (relativo, torch.hub)
  - Median / LSQ alignment

Métricas:
  AbsRel, SqRel, RMSE, RMSElog, SILog, delta1, delta2, delta3

Exemplo:
  python eval_with_gt.py \\
      --dataset_dir /dados/citrus_lidar_dataset \\
      --depth_fmt png16 \\
      --models "student:/dados/checkpoints_stage2/best.pt" \\
      --models da3_large_metric \\
      --models dav2_large_metric \\
      --models zoe_nk \\
      --models depth_pro \\
      --align none \\
      --n_samples 1000 \\
      --out_dir /dados/eval_none \\
      --h 720 --w 1280
"""

import argparse
import csv
import json
import random
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agridepth.metrics import compute_depth_metrics
from agridepth.model import MobileNetV3UNetLogDepth, load_student_weights
from agridepth.splits import load_splits, sequence_key

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ══════════════════════════════════════════════════════════
# I/O helpers
# ══════════════════════════════════════════════════════════
def load_rgb(path: Path, h: int, w: int) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((w, h), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


def load_depth_gt(path: Path, h: int, w: int, fmt: str) -> Optional[np.ndarray]:
    try:
        if fmt == "npz":
            with np.load(path) as z:
                for key in ("depth", "depth_m", "gt", "arr_0"):
                    if key in z:
                        d = z[key].astype(np.float32)
                        break
                else:
                    d = z[list(z.keys())[0]].astype(np.float32)
        elif fmt == "npy":
            d = np.load(path).astype(np.float32)
        elif fmt == "png16":
            raw = np.array(Image.open(path), dtype=np.uint16)
            d = raw.astype(np.float32) / 1000.0
        elif fmt == "velodyne_uint8":
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise ValueError("cv2.imread retornou None")
            if raw.ndim == 3:
                raw = raw[:, :, 0]
            d = raw.astype(np.float32)
        elif fmt == "png8":
            raw = np.array(Image.open(path), dtype=np.uint8)
            d = raw.astype(np.float32) / 255.0
        else:
            raise ValueError(f"Formato desconhecido: {fmt}")

        if d.ndim == 3:
            d = d[:, :, 0]
        if d.shape != (h, w):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
        return d
    except Exception as e:
        print(f"  [warn] Erro ao carregar GT {path}: {e}")
        return None


def load_mask_binary(path: Path, h: int, w: int) -> Optional[np.ndarray]:
    try:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError("cv2.imread retornou None")
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        if raw.shape != (h, w):
            raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
        return (raw > 0)
    except Exception as e:
        print(f"  [warn] Erro ao carregar mask {path}: {e}")
        return None


def rgb_to_tensor(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(rgb.astype(np.float32) / 255.0)
    return t.permute(2, 0, 1).unsqueeze(0).to(device)


def rgb_to_tensor_imagenet(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    t = rgb.astype(np.float32) / 255.0
    t = (t - mean) / std
    return torch.from_numpy(t).permute(2, 0, 1).unsqueeze(0).to(device)


# ══════════════════════════════════════════════════════════
# Scale alignment
# ══════════════════════════════════════════════════════════
def align_prediction(pred, gt, min_depth, max_depth, method="none"):
    if method == "none":
        return pred
    mask = (
        np.isfinite(gt) & (gt > min_depth) & (gt < max_depth) &
        np.isfinite(pred) & (pred > 0.01)
    )
    if int(mask.sum()) < 10:
        return pred
    p, g = pred[mask], gt[mask]
    if method == "median":
        scale = np.median(g) / np.clip(np.median(p), 1e-6, None)
        return pred * scale
    if method == "lsq":
        A = np.stack([p, np.ones_like(p)], axis=1)
        a, b = np.linalg.lstsq(A, g, rcond=None)[0]
        return np.clip(a * pred + b, 0, None)
    return pred


# ══════════════════════════════════════════════════════════
# Dataset pairing
# ══════════════════════════════════════════════════════════
def find_pairs(rgb_dir, depth_dir, depth_fmt):
    ext_map = {"npz": ".npz", "npy": ".npy", "png16": ".png", "png8": ".png", "velodyne_uint8": ".png"}
    depth_ext = ext_map[depth_fmt]
    rgb_files = {p.stem: p for p in rgb_dir.rglob("*")
                 if p.is_file() and p.suffix.lower() in IMG_EXTS}
    depth_files = {p.stem: p for p in depth_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() == depth_ext}
    common = sorted(set(rgb_files.keys()) & set(depth_files.keys()))
    if not common:
        raise RuntimeError(f"Nenhum par RGB/depth. RGB={len(rgb_files)} Depth={len(depth_files)}")
    pairs = [(rgb_files[s], depth_files[s]) for s in common]
    print(f"  Pares encontrados: {len(pairs)}")
    return pairs


def sample_pairs(pairs, n, seed=42):
    if n >= len(pairs):
        return pairs
    rng = random.Random(seed)
    sampled = rng.sample(pairs, n)
    sampled.sort(key=lambda x: x[0].stem)
    print(f"  Amostrados: {n} de {len(pairs)} (seed={seed})")
    return sampled


def filter_pairs_by_split(pairs, split_file: Path, split: str):
    """
    Restringe a avaliação a um split do manifesto.

    Sem isto, a avaliação amostra do mesmo conjunto usado no treino — e como o
    LiDAR que serve de GT aqui é o mesmo sinal supervisionando a Etapa 2, as
    métricas medem memorização, não generalização.
    """
    manifest = load_splits(split_file)
    wanted = set(manifest.stems(split))
    kept = [p for p in pairs if p[0].stem in wanted]
    if not kept:
        raise SystemExit(
            f"Split {split!r} não casou com nenhum par RGB/depth. "
            f"O manifesto tem {len(wanted)} stems (ex: {sorted(wanted)[:3]})."
        )
    seqs = sorted({sequence_key(p[0].stem)[0] for p in kept})
    print(f"  Split     : {split} de {split_file}")
    print(f"              mode={manifest.mode} gap={manifest.gap} "
          f"| {len(kept)} de {len(pairs)} pares | sequências: {seqs}")
    return kept


# ══════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════
# Faixas de profundidade do relatório. Escolhidas pela distribuição do LiDAR
# neste dataset: 24% dos pontos em 0,3-2 m, 34% em 2-4 m, 14% em 4-6 m, 15% em
# 6-10 m, 7% em 10-20 m e 5% acima de 20 m.
DEPTH_BANDS = [(0.3, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 10.0), (10.0, 20.0), (20.0, 80.0)]


def compute_depth_metrics_gt(pred, gt, min_depth=0.1, max_depth=80.0, extra_mask=None):
    """
    Wrapper de agridepth.metrics — a implementação é compartilhada com o loop de
    validação do treino, para que "val_AbsRel" e "AbsRel" signifiquem a mesma coisa.

    NOTA: SILog agora usa o fator x100 (convenção KITTI/Eigen). A versão anterior
    deste arquivo usava x10, então a coluna SILog fica 10x maior que a de relatórios
    antigos. As demais métricas e o ranking entre modelos não mudam.
    """
    return compute_depth_metrics(pred, gt, min_depth=min_depth,
                                 max_depth=max_depth, extra_mask=extra_mask)


# ══════════════════════════════════════════════════════════
# AgriDepth architecture (nosso — modelo mais antigo, sigmoid output)
# ══════════════════════════════════════════════════════════
class AgriConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class AgriDecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv1 = AgriConvBNReLU(in_ch // 2 + skip_ch, out_ch)
        self.conv2 = AgriConvBNReLU(out_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, skip.shape[2:], mode='bilinear', align_corners=False)
        return self.conv2(self.conv1(torch.cat([x, skip], dim=1)))

class AgriDepthHead(nn.Module):
    def __init__(self, in_ch, mid_ch=48):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, mid_ch, 2, stride=2)
        self.conv = AgriConvBNReLU(mid_ch, mid_ch)
        self.pred = nn.Conv2d(mid_ch, 1, 1)
    def forward(self, x):
        return self.pred(self.conv(self.up(x)))

class AgriDepthModel(nn.Module):
    def __init__(self, backbone='efficientnet_b0', pretrained=False,
                 min_depth=0.3, max_depth=65.0):
        super().__init__()
        self.min_depth = min_depth
        self.max_depth = max_depth
        dec_channels = [96, 192, 384, 768]
        self.backbone_type = 'vit' if 'vit' in backbone.lower() else 'convnext'
        if self.backbone_type == 'convnext':
            try:
                self.encoder = timm.create_model(backbone, pretrained=pretrained,
                                                 features_only=True, out_indices=[0, 1, 2, 3])
            except TypeError:
                self.encoder = timm.create_model(backbone, pretrained=pretrained, features_only=True)
            enc_channels = self.encoder.feature_info.channels()[:4]
            self.adapt = nn.ModuleList([
                nn.Conv2d(ec, dc, 1) if ec != dc else nn.Identity()
                for ec, dc in zip(enc_channels, dec_channels)
            ])
        else:
            self.encoder = timm.create_model(backbone, pretrained=pretrained)
            embed_dim = self.encoder.embed_dim
            num_layers = len(self.encoder.blocks)
            self.hook_layers = [num_layers // 4 - 1, num_layers // 2 - 1,
                                3 * num_layers // 4 - 1, num_layers - 1]
            self._vit_features = {}
            for idx in self.hook_layers:
                self.encoder.blocks[idx].register_forward_hook(self._make_vit_hook(idx))
            pe = self.encoder.patch_embed
            ps = getattr(pe, 'patch_size', (16, 16))
            self.vit_patch_size = ps[0] if isinstance(ps, (tuple, list)) else ps
            self.adapt = nn.ModuleList([nn.Conv2d(embed_dim, ch, 1) for ch in dec_channels])
        ch = dec_channels
        self.dec3 = AgriDecoderBlock(ch[3], ch[2], ch[2])
        self.dec2 = AgriDecoderBlock(ch[2], ch[1], ch[1])
        self.dec1 = AgriDecoderBlock(ch[1], ch[0], ch[0])
        self.head = AgriDepthHead(ch[0], mid_ch=48)

    def _make_vit_hook(self, idx):
        def hook(module, input, output): self._vit_features[idx] = output
        return hook

    def forward(self, x):
        if self.backbone_type == 'vit':
            _ = self.encoder.forward_features(x)
            feats = []
            B, C, H, W = x.shape
            h = H // self.vit_patch_size; w = W // self.vit_patch_size
            for i, layer_idx in enumerate(self.hook_layers):
                tokens = self._vit_features[layer_idx]
                if tokens.shape[1] > h * w: tokens = tokens[:, -h * w:]
                spatial = tokens.permute(0, 2, 1).reshape(B, -1, h, w)
                projected = self.adapt[i](spatial)
                th = H // (4 * (2 ** i)); tw = W // (4 * (2 ** i))
                if projected.shape[2] != th or projected.shape[3] != tw:
                    projected = F.interpolate(projected, (th, tw), mode='bilinear', align_corners=False)
                feats.append(projected)
            self._vit_features.clear()
            f0, f1, f2, f3 = feats
        else:
            raw_feats = self.encoder(x)
            f0, f1, f2, f3 = [self.adapt[i](raw_feats[i]) for i in range(4)]
        d2 = self.dec3(f3, f2); d1 = self.dec2(d2, f1); d0 = self.dec1(d1, f0)
        out = self.head(d0)
        out = F.interpolate(out, x.shape[2:], mode='bilinear', align_corners=False)
        return torch.sigmoid(out) * (self.max_depth - self.min_depth) + self.min_depth


# ══════════════════════════════════════════════════════════
# HuggingFace generic wrapper (DA2, ZoeDepth, DepthPro)
# ══════════════════════════════════════════════════════════
class HFDepthWrapper:
    """
    Wrapper genérico para modelos HuggingFace Transformers de depth estimation.
    Funciona com: Depth Anything V1/V2, ZoeDepth, DepthPro.
    """
    def __init__(self, model_id: str, device: torch.device, dtype=torch.float32):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        print(f"  Carregando {model_id} ...")
        self.model_id = model_id
        self.device = device
        self.dtype = dtype

        if "DepthPro" in model_id:
            try:
                from transformers import DepthProImageProcessorFast
                self.processor = DepthProImageProcessorFast.from_pretrained(model_id)
            except ImportError:
                self.processor = AutoImageProcessor.from_pretrained(model_id)
        else:
            self.processor = AutoImageProcessor.from_pretrained(model_id)

        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device, dtype)
        self.model.eval()

    @torch.no_grad()
    def predict_depth(self, rgb_np: np.ndarray) -> np.ndarray:
        h, w = rgb_np.shape[:2]
        pil = Image.fromarray(rgb_np)
        inputs = self.processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device, self.dtype) if v.dtype.is_floating_point
                  else v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)

        # DepthPro prediz INVERSO CANONICO. A conversao para metros passa por
        # `post_process_depth_estimation`, que usa o campo de visao predito e o
        # tamanho da imagem. Ler `outputs.predicted_depth` direto pula essa etapa
        # e devolve numeros que nao sao profundidade metrica — medido num frame:
        # mediana 0,664 cru contra 0,944 pos-processado, com LiDAR em 2,712 m.
        if "DepthPro" in self.model_id and hasattr(
                self.processor, "post_process_depth_estimation"):
            pp = self.processor.post_process_depth_estimation(
                outputs, target_sizes=[(h, w)])
            return pp[0]["predicted_depth"].float().cpu().numpy().astype(np.float32)

        # ZoeDepth: remove o preenchimento das bordas, como manda a documentacao.
        # ZOE_SEM_CORRECAO=1 mantem o comportamento original, para comparacao.
        import os
        if "zoedepth" in self.model_id.lower() and os.environ.get("ZOE_SEM_CORRECAO") != "1":
            pp = self.processor.post_process_depth_estimation(
                outputs, source_sizes=[(h, w)])
            return pp[0]["predicted_depth"].squeeze().float().cpu().numpy().astype(np.float32)

        pred = outputs.predicted_depth  # [1, H_out, W_out]
        if pred.ndim == 2:
            pred = pred.unsqueeze(0)

        pred = F.interpolate(
            pred.unsqueeze(1).float(), size=(h, w),
            mode="bicubic", align_corners=False,
        ).squeeze().cpu().numpy()

        return pred.astype(np.float32)


# ══════════════════════════════════════════════════════════
# MiDaS v3.1 wrapper (torch.hub, relativo)
# ══════════════════════════════════════════════════════════
class MiDaSWrapper:
    """
    MiDaS v3.1 DPT-Large via torch.hub.
    Output é INVERSE depth relativo — precisa de alignment (median/lsq).
    """
    def __init__(self, model_type: str, device: torch.device):
        print(f"  Carregando MiDaS {model_type} via torch.hub ...")
        self.device = device
        self.model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        self.model = self.model.to(device).eval()

        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        if "DPT" in model_type:
            self.transform = midas_transforms.dpt_transform
        elif "small" in model_type.lower():
            self.transform = midas_transforms.small_transform
        else:
            self.transform = midas_transforms.default_transform

    @torch.no_grad()
    def predict_depth(self, rgb_np: np.ndarray) -> np.ndarray:
        h, w = rgb_np.shape[:2]
        input_batch = self.transform(rgb_np).to(self.device)
        prediction = self.model(input_batch)
        prediction = F.interpolate(
            prediction.unsqueeze(1), size=(h, w),
            mode="bicubic", align_corners=False,
        ).squeeze().cpu().numpy()

        # MiDaS retorna inverse depth — converter para depth
        prediction = np.clip(prediction, 1e-6, None)
        depth = 1.0 / prediction
        depth = depth.astype(np.float32)
        return depth


# ══════════════════════════════════════════════════════════
# ZoeDepth via torch.hub (fallback se HF não funcionar)
# ══════════════════════════════════════════════════════════
class ZoeDepthTorchHubWrapper:
    """ZoeDepth via torch.hub (fallback)."""
    def __init__(self, variant: str, device: torch.device):
        print(f"  Carregando ZoeDepth {variant} via torch.hub ...")
        self.device = device
        torch.hub.help("intel-isl/MiDaS", "DPT_BEiT_L_384", force_reload=False)
        self.model = torch.hub.load("isl-org/ZoeDepth", variant, pretrained=True, trust_repo=True)
        self.model = self.model.to(device).eval()

    @torch.no_grad()
    def predict_depth(self, rgb_np: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(rgb_np)
        depth = self.model.infer_pil(pil)
        return np.array(depth, dtype=np.float32)


# ══════════════════════════════════════════════════════════
# Depth Anything V3 Metric Large (API própria)
# ══════════════════════════════════════════════════════════
class DA3MetricWrapper:
    """
    Depth Anything V3 Metric Large via depth_anything_3 API.
    Requer: pip install depth_anything_3 (ou repo local)
    """
    def __init__(self, model_id: str, device: torch.device):
        from depth_anything_3.api import DepthAnything3
        print(f"  Carregando DA3 Metric: {model_id} ...")
        self.device = device
        self.model = DepthAnything3.from_pretrained(model_id).to(device)
        self.model.eval()
        self._tmp_dir = Path("/tmp/da3_eval_tmp")
        self._tmp_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def predict_depth(self, rgb_np: np.ndarray) -> np.ndarray:
        h, w = rgb_np.shape[:2]
        pil = Image.fromarray(rgb_np)
        pred = self.model.inference(
            [pil],
            export_dir=str(self._tmp_dir),
            export_format="mini_npz",
        )
        d = pred.depth
        if isinstance(d, torch.Tensor):
            d = d.detach().cpu().numpy()
        d = np.asarray(d, dtype=np.float32)
        if d.ndim == 3:
            d = d[0]
        # metric_depth = focal * net_output / 300, com a focal na resolucao de
        # entrada da rede. DA3_SEM_CONVERSAO=1 mantem o comportamento original.
        import os
        if os.environ.get("DA3_SEM_CONVERSAO") != "1":
            if (h, w) != (720, 1280):
                raise RuntimeError(f"Intrinsecos validos so para 1280x720, recebi {(w, h)}")
            net_h, net_w = d.shape
            fx_net = 527.5591059906969 * net_w / w
            fy_net = 528.5624579927512 * net_h / h
            fator = (fx_net + fy_net) / 2.0 / 300.0
            if not getattr(self, "_fator_impresso", False):
                print(f"  DA3 entrada da rede {net_w}x{net_h}, fator {fator:.6f}")
                self._fator_impresso = True
            d = d * fator
        if d.shape != (h, w):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        return d


# ══════════════════════════════════════════════════════════
# Model registry
# ══════════════════════════════════════════════════════════
_HF_MODELS = {
    # Depth Anything V2 Metric (outdoor)
    "dav2_small_metric":  "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "dav2_base_metric":   "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
    "dav2_large_metric":  "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
    # Depth Anything V2 Metric (indoor)
    "dav2_small_indoor":  "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "dav2_base_indoor":   "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
    "dav2_large_indoor":  "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
    # Depth Anything V1 (relativo — precisa alignment)
    "dav1_small":         "LiheYoung/depth-anything-small-hf",
    "dav1_base":          "LiheYoung/depth-anything-base-hf",
    "dav1_large":         "LiheYoung/depth-anything-large-hf",
    # ZoeDepth (métrico via HuggingFace)
    "zoe_nk":             "Intel/zoedepth-nyu-kitti",
    "zoe_n":              "Intel/zoedepth-nyu",
    "zoe_k":              "Intel/zoedepth-kitti",
    # Apple DepthPro (métrico)
    "depth_pro":          "apple/DepthPro-hf",
}

_MIDAS_MODELS = {
    "midas_large":     "DPT_Large",
    "midas_hybrid":    "DPT_Hybrid",
    "midas_small":     "MiDaS_small",
    "midas_beit_large": "DPT_BEiT_L_384",
}

_ZOE_TORCHHUB = {
    "zoe_nk_hub":  "ZoeD_NK",
    "zoe_n_hub":   "ZoeD_N",
    "zoe_k_hub":   "ZoeD_K",
}

_DA3_MODELS = {
    "da3_large_metric":  "depth-anything/da3metric-large",
}


def load_model_from_spec(spec: str, device: torch.device, h: int, w: int, fp16: bool,
                         weights: str = "model"):
    parts = spec.split(":")

    # ── Student (nosso) ──
    if parts[0] == "student":
        # spec: student:path[:name[:encoder]]
        ckpt_path = Path(parts[1])
        encoder_name = parts[3] if len(parts) > 3 else "mobilenetv3_large_100"
        print(f"\n  Carregando Student ({encoder_name}, weights={weights}) de {ckpt_path} ...")
        model = MobileNetV3UNetLogDepth(encoder_name=encoder_name, pretrained=False).to(device)
        # strict=True: um decoder faltando vira erro em vez de virar um modelo
        # com decoder aleatório e métrica silenciosamente ruim.
        load_student_weights(model, ckpt_path, device=device, weights=weights)

        @torch.no_grad()
        def predict(rgb_np):
            t = rgb_to_tensor(rgb_np, device)
            with torch.amp.autocast("cuda", enabled=(fp16 and device.type == "cuda")):
                log_d = model(t)
            return torch.exp(log_d).squeeze().float().cpu().numpy()

        name = parts[2] if len(parts) > 2 else "student_mobilenetv3"
        return name, predict

    # ── AgriDepth (nosso) ──
    if parts[0] == "agridepth":
        ckpt_path = Path(parts[1])
        backbone = parts[2] if len(parts) > 2 else "efficientnet_b0"
        max_depth = float(parts[3]) if len(parts) > 3 else 65.0
        print(f"\n  Carregando AgriDepth ({backbone}) de {ckpt_path} ...")
        model = AgriDepthModel(backbone=backbone, pretrained=False,
                               min_depth=0.3, max_depth=max_depth).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
        model.load_state_dict(sd, strict=False)
        model.eval()

        @torch.no_grad()
        def predict(rgb_np):
            t = rgb_to_tensor_imagenet(rgb_np, device)
            with torch.amp.autocast("cuda", enabled=(fp16 and device.type == "cuda")):
                depth = model(t)
            return depth.squeeze().float().cpu().numpy()

        return f"agridepth_{backbone}", predict

    # ── HuggingFace models ──
    key = parts[0]
    if key in _HF_MODELS:
        model_id = _HF_MODELS[key]
        dtype = torch.float16 if (fp16 and "DepthPro" not in model_id) else torch.float32
        try:
            wrapper = HFDepthWrapper(model_id, device, dtype)
            return key, wrapper.predict_depth
        except Exception as e:
            print(f"  [ERRO] Falha ao carregar {model_id}: {e}")
            traceback.print_exc()
            raise

    # ── MiDaS via torch.hub ──
    if key in _MIDAS_MODELS:
        try:
            wrapper = MiDaSWrapper(_MIDAS_MODELS[key], device)
            return key, wrapper.predict_depth
        except Exception as e:
            print(f"  [ERRO] Falha ao carregar MiDaS {key}: {e}")
            traceback.print_exc()
            raise

    # ── ZoeDepth via torch.hub (fallback) ──
    if key in _ZOE_TORCHHUB:
        try:
            wrapper = ZoeDepthTorchHubWrapper(_ZOE_TORCHHUB[key], device)
            return key, wrapper.predict_depth
        except Exception as e:
            print(f"  [ERRO] Falha ao carregar ZoeDepth hub {key}: {e}")
            traceback.print_exc()
            raise

    # ── DA3 Metric (API própria) ──
    if key in _DA3_MODELS:
        try:
            wrapper = DA3MetricWrapper(_DA3_MODELS[key], device)
            return key, wrapper.predict_depth
        except Exception as e:
            print(f"  [ERRO] Falha ao carregar DA3 {key}: {e}")
            traceback.print_exc()
            raise

    all_keys = (
        ["student:path[:name[:encoder]]", "agridepth:path:backbone[:max_depth]"]
        + list(_HF_MODELS.keys())
        + list(_MIDAS_MODELS.keys())
        + list(_ZOE_TORCHHUB.keys())
        + list(_DA3_MODELS.keys())
    )
    raise ValueError(f"Modelo desconhecido: {spec}\nDisponíveis:\n  " + "\n  ".join(all_keys))


# ══════════════════════════════════════════════════════════
# Evaluation loop
# ══════════════════════════════════════════════════════════
def evaluate_model_gt(
    model_name, predict_fn, pairs, h, w, depth_fmt,
    min_depth, max_depth, align_method, fp16,
    mask_lookup=None, verbose=True,
):
    all_metrics = []
    latencies = []
    skipped = 0
    n = len(pairs)

    print(f"\n{'─'*62}")
    print(f"  Modelo  : {model_name}")
    print(f"  Amostras: {n}  |  resolução {w}x{h}")
    print(f"  GT range: [{min_depth}, {max_depth}]m  |  align: {align_method}")
    if mask_lookup is not None:
        print(f"  Máscara : habilitada")
    print(f"{'─'*62}")

    log_every = max(1, n // 10)
    warned_missing_mask = False

    # ── Aquecimento antes de cronometrar ──
    # Sem isto, o PRIMEIRO modelo avaliado absorve a inicialização do contexto
    # CUDA, a alocação do caching allocator e o autotune do cuDNN — e a latência
    # passa a depender da ORDEM em que os modelos aparecem no comando. Medido
    # aqui: 113,98 ms contra 36,56 ms para a MESMA arquitetura e os MESMOS pesos,
    # só por ser avaliada primeiro.
    if pairs:
        _warm = load_rgb(pairs[0][0], h, w)
        for _ in range(3):
            try:
                predict_fn(_warm)
            except Exception:                                     # noqa: BLE001
                break                                             # o loop real reporta
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        del _warm

    for i, (rgb_path, depth_path) in enumerate(pairs):
        rgb = load_rgb(rgb_path, h, w)
        gt = load_depth_gt(depth_path, h, w, depth_fmt)
        if gt is None:
            skipped += 1
            continue

        if mask_lookup is not None:
            mp = mask_lookup.get(rgb_path.stem) or mask_lookup.get(depth_path.stem)
            if mp is None:
                if not warned_missing_mask:
                    print(f"  [warn] Máscara não encontrada para: {rgb_path.stem}")
                    warned_missing_mask = True
                skipped += 1
                continue
            m = load_mask_binary(mp, h, w)
            if m is None:
                skipped += 1
                continue
            gt = gt.copy()
            gt[~m] = np.nan

        t0 = time.perf_counter()
        try:
            pred = predict_fn(rgb)
        except Exception as e:
            print(f"  [ERRO] {model_name} falhou em {rgb_path.name}: {e}")
            skipped += 1
            continue
        lat = time.perf_counter() - t0
        latencies.append(lat)

        if pred.shape != (h, w):
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)

        pred_aligned = align_prediction(pred, gt, min_depth, max_depth, align_method)
        m = compute_depth_metrics_gt(pred_aligned, gt, min_depth, max_depth)

        # Métricas por FAIXA DE PROFUNDIDADE. O agregado esconde onde o modelo
        # erra: neste dataset 73% dos pontos de LiDAR estão abaixo de 6 m, então
        # um AbsRel global descreve sobretudo o campo próximo. A faixa é definida
        # pelo GT, não pela predição — senão o modelo escolheria a própria prova.
        for lo, hi in DEPTH_BANDS:
            band = np.isfinite(gt) & (gt >= lo) & (gt < hi)
            if int(band.sum()) < 100:
                continue
            mb = compute_depth_metrics_gt(pred_aligned, gt, min_depth, max_depth,
                                          extra_mask=band)
            for k in ("AbsRel", "RMSE", "delta1"):
                m[f"{k}@{lo:g}-{hi:g}"] = mb[k]
            m[f"n_px@{lo:g}-{hi:g}"] = mb["n_valid_px"]

        m["rgb_path"] = str(rgb_path)
        m["depth_path"] = str(depth_path)
        m["lat_ms"] = lat * 1000
        all_metrics.append(m)

        if verbose and (i + 1) % log_every == 0:
            print(f"  [{i+1:3d}/{n}] {rgb_path.name:<40} "
                  f"AbsRel={m['AbsRel']:.4f}  delta1={m['delta1']:.4f}  "
                  f"valid={m['n_valid_px']}  lat={lat*1000:.1f}ms")

    if skipped:
        print(f"  [warn] {skipped} amostras puladas.")

    def safe_mean(key):
        vals = [mm[key] for mm in all_metrics if np.isfinite(mm.get(key, float("nan")))]
        return float(np.mean(vals)) if vals else float("nan")
    def safe_std(key):
        vals = [mm[key] for mm in all_metrics if np.isfinite(mm.get(key, float("nan")))]
        return float(np.std(vals)) if len(vals) > 1 else float("nan")

    band_keys = [f"{k}@{lo:g}-{hi:g}" for lo, hi in DEPTH_BANDS
                 for k in ("AbsRel", "RMSE", "delta1")] + \
                [f"n_px@{lo:g}-{hi:g}" for lo, hi in DEPTH_BANDS]
    metric_keys = ["AbsRel", "SqRel", "RMSE", "RMSElog", "SILog",
                   "delta1", "delta2", "delta3"]
    summary = {
        "model": model_name, "align": align_method,
        "n_samples": len(all_metrics), "n_skipped": skipped,
        **{k: safe_mean(k) for k in metric_keys},
        **{k: safe_mean(k) for k in band_keys},
        **{f"{k}_std": safe_std(k) for k in metric_keys},
        "mean_valid_px": safe_mean("n_valid_px"),
        "lat_mean_ms": float(np.mean(latencies) * 1000) if latencies else float("nan"),
        "lat_p95_ms": float(np.percentile(latencies, 95) * 1000) if latencies else float("nan"),
        "_per_sample": all_metrics,
    }

    print(f"\n  Resumo {model_name} (align={align_method}):")
    print(f"    AbsRel={summary['AbsRel']:.4f}±{summary['AbsRel_std']:.4f}  "
          f"RMSE={summary['RMSE']:.4f}±{summary['RMSE_std']:.4f}")
    print(f"    delta1={summary['delta1']:.4f}  delta2={summary['delta2']:.4f}  "
          f"delta3={summary['delta3']:.4f}")
    print(f"    Latência={summary['lat_mean_ms']:.1f}ms  valid_px={summary['mean_valid_px']:.0f}")
    return summary


# ══════════════════════════════════════════════════════════
# Report / save / plot
# ══════════════════════════════════════════════════════════
METRIC_INFO_GT = [
    ("AbsRel", "↓"), ("SqRel", "↓"), ("RMSE", "↓"),
    ("RMSElog", "↓"), ("SILog", "↓"),
    ("delta1", "↑"), ("delta2", "↑"), ("delta3", "↑"),
    ("lat_mean_ms", "↓"),
]

def print_report_gt(results):
    col_w = 24
    models = [r["model"] for r in results]
    header = f"{'Métrica':<14}" + "".join(f"{m:>{col_w}}" for m in models)
    sep = "═" * len(header)
    print(f"\n{sep}")
    print(f"RESULTADOS COM GT REAL (align={results[0].get('align','?')})")
    print(sep)
    print(header)
    print("─" * len(header))
    for metric, direction in METRIC_INFO_GT:
        means = [r.get(metric, float("nan")) for r in results]
        stds = [r.get(f"{metric}_std", float("nan")) for r in results]
        finite = [(i, v) for i, v in enumerate(means) if np.isfinite(v)]
        best_i = None
        if finite:
            best_i = min(finite, key=lambda x: x[1] if direction == "↓" else -x[1])[0]
        row = f"{metric + ' ' + direction:<14}"
        for i, (mean, std) in enumerate(zip(means, stds)):
            if np.isfinite(mean):
                cell = f"{mean:.4f}±{std:.4f}" if np.isfinite(std) else f"{mean:.4f}"
                mark = " ◀" if i == best_i else "  "
            else:
                cell, mark = "   n/a   ", "  "
            row += f"{cell + mark:>{col_w}}"
        print(row)
    print(sep)
    print("◀ = melhor   ↓ = menor melhor   ↑ = maior melhor")

    # ── Quebra por faixa de profundidade ──
    # O agregado acima é dominado pelo campo próximo (73% dos pontos de LiDAR
    # abaixo de 6 m). Sem esta quebra, um modelo que erra feio além de 10 m fica
    # indistinguível de um que acerta — e é justamente lá que o teacher denso é
    # pouco confiável e que a cobertura do sensor rareia.
    if any(f"AbsRel@{lo:g}-{hi:g}" in results[0] for lo, hi in DEPTH_BANDS):
        for metric in ("AbsRel", "delta1"):
            direction = "↓" if metric == "AbsRel" else "↑"
            print(f"\n{metric} por faixa de profundidade {direction}  "
                  f"(n = pontos de LiDAR por frame)")
            print(f"  {'faixa (m)':<12}{'n':>7}" +
                  "".join(f"{r['model'][:14]:>16}" for r in results))
            for lo, hi in DEPTH_BANDS:
                key = f"{metric}@{lo:g}-{hi:g}"
                vals = [r.get(key, float("nan")) for r in results]
                if not any(np.isfinite(v) for v in vals):
                    continue
                npx = results[0].get(f"n_px@{lo:g}-{hi:g}", float("nan"))
                finite = [(i, v) for i, v in enumerate(vals) if np.isfinite(v)]
                best_i = min(finite,
                             key=lambda x: x[1] if direction == "↓" else -x[1])[0]
                row = f"  {f'{lo:g}-{hi:g}':<12}{npx:>7.0f}"
                for i, v in enumerate(vals):
                    cell = f"{v:.4f}" if np.isfinite(v) else "n/a"
                    row += f"{cell + (' <' if i == best_i else '  '):>16}"
                print(row)

def save_results_gt(results, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    (out_dir / "metrics_gt.json").write_text(json.dumps(clean, indent=2))
    if clean:
        with open(out_dir / "metrics_gt_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(clean[0].keys()))
            w.writeheader()
            w.writerows(clean)
    rows = []
    for r in results:
        for m in r.get("_per_sample", []):
            row = {"model": r["model"]}
            row.update({k: v for k, v in m.items()})
            rows.append(row)
    if rows:
        with open(out_dir / "metrics_gt_per_sample.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"\n  ✅ Resultados salvos em {out_dir}/")

def plot_results_gt(results, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    metrics_plot = [
        ("AbsRel", "↓", "AbsRel"), ("RMSE", "↓", "RMSE (m)"),
        ("SILog", "↓", "SILog"), ("delta1", "↑", "δ<1.25"),
        ("delta2", "↑", "δ<1.25²"), ("delta3", "↑", "δ<1.25³"),
        ("lat_mean_ms", "↓", "Latência (ms)"),
    ]
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800",
              "#00BCD4", "#795548", "#607D8B", "#E91E63", "#3F51B5"]
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    axes = axes.ravel()
    for ax_i, (metric, direction, label) in enumerate(metrics_plot):
        ax = axes[ax_i]
        means = [r.get(metric, float("nan")) for r in results]
        stds = [r.get(f"{metric}_std", 0.0) for r in results]
        names = [r["model"] for r in results]
        cols = [colors[i % len(colors)] for i in range(len(results))]
        bars = ax.bar(names, means, yerr=stds, color=cols,
                      capsize=4, edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_title(f"{label} ({direction} melhor)", fontsize=9, fontweight="bold")
        ax.tick_params(axis="x", labelsize=5, rotation=30)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        finite = [(i, v) for i, v in enumerate(means) if np.isfinite(v)]
        if finite:
            best_i = min(finite, key=lambda x: x[1] if direction == "↓" else -x[1])[0]
            bars[best_i].set_edgecolor("#00C853")
            bars[best_i].set_linewidth(2.5)
    axes[-1].set_visible(False)
    n = results[0].get("n_samples", "?")
    align = results[0].get("align", "?")
    fig.suptitle(f"Avaliação GT Real — {n} amostras (align={align})", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "plot_gt_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot salvo: {out_dir / 'plot_gt_comparison.png'}")


# ══════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════
def main():
    all_model_keys = (
        ["student:path[:name[:encoder]]", "agridepth:path:backbone[:max_depth]"]
        + sorted(_HF_MODELS.keys())
        + sorted(_MIDAS_MODELS.keys())
        + sorted(_ZOE_TORCHHUB.keys())
        + sorted(_DA3_MODELS.keys())
    )

    ap = argparse.ArgumentParser(
        description="Avalia depth estimation com GT real (v4 — multi-model).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--dataset_dir", type=Path)
    grp.add_argument("--rgb_dir", type=Path)
    ap.add_argument("--depth_dir", type=Path, default=None)
    ap.add_argument("--rgb_subdir", type=str, default="rgb")
    ap.add_argument("--depth_subdir", type=str, default="depth")
    ap.add_argument("--depth_fmt", type=str, default="png16",
                    choices=["npz", "npy", "png16", "png8", "velodyne_uint8"])
    ap.add_argument("--min_depth", type=float, default=0.3)
    ap.add_argument("--max_depth", type=float, default=80.0)
    ap.add_argument("--n_samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split_file", type=Path, default=None,
                    help="splits.json de `python -m agridepth.splits`. Sem ele a "
                         "avaliação amostra frames que o modelo viu no treino.")
    ap.add_argument("--split", type=str, default="test",
                    choices=["train", "val", "test"],
                    help="Split avaliado quando --split_file é passado.")
    ap.add_argument("--weights", type=str, default="model", choices=["model", "ema"],
                    help="Quais pesos do checkpoint usar no student. Mantenha o mesmo "
                         "valor em avaliação, inferência e exportação.")
    ap.add_argument("--models", type=str, action="append", required=True,
                    help="Model spec (repeat). Disponíveis:\n  " + "\n  ".join(all_model_keys))
    # Default `none`: com `median` cada predição é reescalada pela mediana do GT
    # ANTES de medir, o que apaga exatamente o erro de escala que a Etapa 2 existe
    # para corrigir — métricas assim não sustentam uma alegação de profundidade
    # métrica. Use `median` só para o protocolo geométrico normalizado, e reporte
    # os dois separadamente (o campo "align" vai no JSON de resultados).
    ap.add_argument("--align", type=str, default="none", choices=["none", "median", "lsq"])
    ap.add_argument("--mask_dir", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--h", type=int, default=480)
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--no_plots", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    print(f"Device: {device}")

    if args.dataset_dir:
        rgb_dir = args.dataset_dir / args.rgb_subdir
        depth_dir = args.dataset_dir / args.depth_subdir
    else:
        rgb_dir = args.rgb_dir
        depth_dir = args.depth_dir
        if depth_dir is None:
            raise SystemExit("--depth_dir é obrigatório com --rgb_dir")

    print(f"RGB dir   : {rgb_dir}")
    print(f"Depth dir : {depth_dir}")
    print(f"Formato   : {args.depth_fmt}")
    print(f"Align     : {args.align}")

    mask_lookup = None
    if args.mask_dir is not None:
        mask_dir = args.mask_dir
        if not mask_dir.exists():
            raise SystemExit(f"--mask_dir não existe: {mask_dir}")
        mask_lookup = {p.stem: p for p in mask_dir.rglob("*")
                       if p.is_file() and p.suffix.lower() in IMG_EXTS}
        print(f"Mask dir  : {mask_dir}  (masks: {len(mask_lookup)})")

    pairs = find_pairs(rgb_dir, depth_dir, args.depth_fmt)

    if args.split_file is not None:
        pairs = filter_pairs_by_split(pairs, args.split_file, args.split)
    else:
        print("\n  [AVISO] --split_file ausente: a avaliação vai amostrar do dataset")
        print("          INTEIRO, incluindo frames usados no treino. O LiDAR que serve")
        print("          de GT aqui é o mesmo sinal que supervisiona a Etapa 2, então")
        print("          estes números medem memorização, não generalização.")
        print("          Gere um split e passe --split_file para reportar resultados.\n")

    sampled = sample_pairs(pairs, args.n_samples, args.seed)

    all_results = []
    for spec in args.models:
        try:
            name, predict_fn = load_model_from_spec(spec, device, args.h, args.w,
                                                    args.fp16, weights=args.weights)
        except Exception as e:
            print(f"\n  ✗ SKIP {spec}: {e}")
            continue

        result = evaluate_model_gt(
            name, predict_fn, sampled, args.h, args.w,
            args.depth_fmt, args.min_depth, args.max_depth,
            args.align, args.fp16,
            mask_lookup=mask_lookup,
            verbose=not args.quiet,
        )
        all_results.append(result)

        del predict_fn
        torch.cuda.empty_cache()

    # Metadados do protocolo ficam gravados junto dos números: sem eles não dá
    # para saber, meses depois, se uma tabela veio de um split limpo ou não.
    for r in all_results:
        r["split_file"] = str(args.split_file) if args.split_file else None
        r["split"] = args.split if args.split_file else "SEM_SPLIT(dataset inteiro)"
        r["student_weights"] = args.weights

    if all_results:
        print_report_gt(all_results)
        save_results_gt(all_results, args.out_dir)
        if not args.no_plots:
            plot_results_gt(all_results, args.out_dir)
    else:
        print("\n  ✗ Nenhum modelo completou a avaliação.")


if __name__ == "__main__":
    main()
