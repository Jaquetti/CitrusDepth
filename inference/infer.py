#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inferência AgriDepth — MobileNetV3UNetLogDepth
Saída: log-depth → exp() → profundidade em metros.

A arquitetura vem de `agridepth/model.py`, a mesma usada no treino e na avaliação.

  A resolução de entrada importa: rode na MESMA resolução em que o checkpoint foi
  treinado (Etapa 2 = 1280x720). Profundidade métrica é sensível ao FOV aparente,
  e inferir em 640x480 um modelo treinado em 720p desloca a escala.

Uso:
  python infer.py \
      --input /caminho/imagens/ \
      --checkpoint /dados/checkpoints_stage2/best.pt \
      --output_dir /dados/predicoes \
      --h 720 --w 1280 \
      --fp16
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agridepth.data import IMG_EXTS, pil_to_tensor_rgb01
from agridepth.model import build_model, count_parameters, load_student_weights


def list_images(input_path: Path):
    if input_path.is_file():
        return [input_path]
    files = [p for p in input_path.rglob("*")
             if p.is_file() and p.suffix.lower() in IMG_EXTS]
    files.sort()
    return files


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    vals = depth[valid]
    lo, hi = np.percentile(vals, 2), np.percentile(vals, 98)
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((depth - lo) / (hi - lo), 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)


def save_depth_png16(depth_m: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16))


def save_depth_npy(depth_m: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), depth_m.astype(np.float32))


@torch.no_grad()
def run_inference(model: nn.Module, image_path: Path, device: torch.device,
                  input_h: int, input_w: int, save_dir: Path, fp16: bool = False):
    img_pil = Image.open(image_path).convert("RGB")
    orig_w, orig_h = img_pil.size

    x = pil_to_tensor_rgb01(
        img_pil.resize((input_w, input_h), Image.BILINEAR)
    ).unsqueeze(0).to(device)

    with torch.amp.autocast("cuda", enabled=(fp16 and device.type == "cuda")):
        log_pred = model(x)
    depth_m = torch.exp(log_pred.float())[0, 0].cpu().numpy()

    depth_m_orig = cv2.resize(depth_m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    stem = image_path.stem
    save_dir.mkdir(parents=True, exist_ok=True)
    save_depth_npy(depth_m_orig, save_dir / f"{stem}.npy")
    save_depth_png16(depth_m_orig, save_dir / f"{stem}.png")
    cv2.imwrite(str(save_dir / f"{stem}_color.jpg"), colorize_depth(depth_m_orig))

    print(f"[OK] {image_path.name} -> {save_dir}  "
          f"(depth {depth_m_orig.min():.2f}–{depth_m_orig.max():.2f} m)")


def main():
    ap = argparse.ArgumentParser(description="Inferência depth monocular AgriDepth")
    ap.add_argument("--input", type=Path, required=True, help="Imagem ou pasta")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--h", type=int, default=720, help="Altura de entrada do treino")
    ap.add_argument("--w", type=int, default=1280, help="Largura de entrada do treino")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--encoder", type=str, default="mobilenetv3_large_100",
                    help="Encoder timm do checkpoint.")
    ap.add_argument("--weights", type=str, default="model", choices=["model", "ema"],
                    help="Quais pesos usar. O default 'model' é o mesmo protocolo da "
                         "avaliação — antes este script carregava 'ema' por padrão e "
                         "produzia saídas diferentes das métricas reportadas.")
    args = ap.parse_args()

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"[INFO] Device: {device}")

    model = build_model(args.encoder, pretrained=False).to(device)
    load_student_weights(model, args.checkpoint, device=device, weights=args.weights)
    print(f"[INFO] Checkpoint: {args.checkpoint} (weights={args.weights}, "
          f"{count_parameters(model) / 1e6:.2f}M params)")

    images = list_images(args.input)
    if not images:
        raise SystemExit(f"Nenhuma imagem encontrada em: {args.input}")
    print(f"[INFO] {len(images)} imagens | entrada {args.w}x{args.h}")

    for img_path in images:
        run_inference(model, img_path, device, args.h, args.w, args.output_dir, args.fp16)


if __name__ == "__main__":
    main()
