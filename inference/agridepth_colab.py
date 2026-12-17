#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AgriDepth — Inferência no Google Colab
=======================================
Como usar:
  1. Suba este arquivo + o checkpoint .pt para o Google Drive
  2. No Colab: File > Upload notebook  OU  cole o conteúdo em células
  3. Execute célula por célula (cada bloco "# ── CÉLULA" é uma célula)

Dependência extra: pip install timm

NOTA: este arquivo é standalone de propósito (roda no Colab sem o repositório),
então a arquitetura é uma CÓPIA de `agridepth/model.py`. Se o modelo mudar lá,
sincronize aqui — é a única cópia que sobrou no projeto.
"""

# ── CÉLULA 1: Instalar dependências ─────────────────────────────────────
# !pip install timm

# ── CÉLULA 2: Montar Google Drive ────────────────────────────────────────
# from google.colab import drive
# drive.mount('/content/drive')

# ── CÉLULA 3: Configuração — EDITE AQUI ─────────────────────────────────
from pathlib import Path

CHECKPOINT  = Path("/content/drive/MyDrive/Mestrado/best.pt")
INPUT       = Path("/content/drive/MyDrive/Mestrado/dados/")   # pasta ou imagem única
OUTPUT_DIR  = Path("/content/drive/MyDrive/Mestrado/outputs")

INPUT_H  = 480    # Stage 1 = 480, Stage 2 = 720
INPUT_W  = 640    # Stage 1 = 640, Stage 2 = 1280
USE_EMA  = False  # True = usa pesos EMA se disponível
SHOW_MAX = 5      # quantas imagens mostrar inline
SAVE     = True   # salva .npy + .png + _color.jpg no OUTPUT_DIR

print(f"Checkpoint : {CHECKPOINT}")
print(f"Input      : {INPUT}")
print(f"Resolucao  : {INPUT_H}x{INPUT_W}")

# ── CÉLULA 4: Imports e arquitetura ─────────────────────────────────────
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from typing import List

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, gn_groups=8):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False)
        g = min(gn_groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.gn  = nn.GroupNorm(g, out_ch)
        self.act = nn.SiLU(inplace=False)

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))


class DWSeparableGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, gn_groups=8):
        super().__init__()
        self.dw  = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        g1 = min(gn_groups, in_ch)
        while in_ch % g1 != 0 and g1 > 1:
            g1 -= 1
        self.gn1 = nn.GroupNorm(g1, in_ch)
        self.pw  = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        g2 = min(gn_groups, out_ch)
        while out_ch % g2 != 0 and g2 > 1:
            g2 -= 1
        self.gn2 = nn.GroupNorm(g2, out_ch)
        self.act = nn.SiLU(inplace=False)

    def forward(self, x):
        x = self.act(self.gn1(self.dw(x)))
        return self.act(self.gn2(self.pw(x)))


class ASPPLite(nn.Module):
    def __init__(self, in_ch, out_ch, gn_groups=8):
        super().__init__()
        def GN(ch):
            return nn.GroupNorm(gn_groups, ch) if ch % gn_groups == 0 else nn.GroupNorm(1, ch)
        self.c1   = ConvGNAct(in_ch, out_ch, k=1, s=1, p=0, gn_groups=gn_groups)
        self.d2   = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2, bias=False), GN(out_ch), nn.SiLU(False))
        self.d4   = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=4, dilation=4, bias=False), GN(out_ch), nn.SiLU(False))
        self.d6   = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=6, dilation=6, bias=False), GN(out_ch), nn.SiLU(False))
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, out_ch, 1, bias=False), GN(out_ch), nn.SiLU(False))
        self.fuse = ConvGNAct(out_ch * 5, out_ch, k=1, s=1, p=0, gn_groups=gn_groups)

    def forward(self, x):
        _, _, h, w = x.shape
        p = F.interpolate(self.pool(x), size=(h, w), mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([self.c1(x), self.d2(x), self.d4(x), self.d6(x), p], dim=1))


class UpBlockSep(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, gn_groups=8):
        super().__init__()
        self.c1 = DWSeparableGNAct(in_ch + skip_ch, out_ch, gn_groups=gn_groups)
        self.c2 = DWSeparableGNAct(out_ch, out_ch, gn_groups=gn_groups)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.c2(self.c1(torch.cat([x, skip], dim=1)))


class MobileNetV3UNetLogDepth(nn.Module):
    def __init__(self, gn_groups=8):
        super().__init__()
        self.encoder = timm.create_model(
            "mobilenetv3_large_100",
            pretrained=False,
            features_only=True,
            out_indices=(0, 1, 2, 3, 4),
        )
        chs = self.encoder.feature_info.channels()  # [16, 24, 40, 112, 960]
        for m in self.encoder.modules():
            if isinstance(m, (nn.Hardswish, nn.ReLU, nn.ReLU6, nn.SiLU, nn.Mish)):
                if hasattr(m, "inplace"):
                    m.inplace = False

        self.pre  = ConvGNAct(chs[-1], 256, k=1, s=1, p=0, gn_groups=gn_groups)
        self.aspp = ASPPLite(256, 256, gn_groups=gn_groups)
        self.up4  = UpBlockSep(256, chs[3], 192, gn_groups=gn_groups)
        self.up3  = UpBlockSep(192, chs[2], 128, gn_groups=gn_groups)
        self.up2  = UpBlockSep(128, chs[1],  96, gn_groups=gn_groups)
        self.up1  = UpBlockSep( 96, chs[0],  64, gn_groups=gn_groups)
        self.head = nn.Sequential(
            DWSeparableGNAct(64, 64, gn_groups=gn_groups),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):
        f1, f2, f3, f4, f5 = self.encoder(x)
        b  = self.aspp(self.pre(f5))
        d4 = self.up4(b,  f4)
        d3 = self.up3(d4, f3)
        d2 = self.up2(d3, f2)
        d1 = self.up1(d2, f1)
        out = self.head(d1)
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)


print("Arquitetura definida.")

# ── CÉLULA 5: Carregar checkpoint ────────────────────────────────────────

def load_checkpoint(model, ckpt_path, device, use_ema=False):
    import os
    size_mb = os.path.getsize(str(ckpt_path)) / 1e6
    print(f"[ckpt] {Path(ckpt_path).name}  ({size_mb:.1f} MB)")

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

    if isinstance(ckpt, dict):
        if use_ema and "ema" in ckpt:
            sd = ckpt["ema"]
            print("[ckpt] usando pesos EMA")
        elif "model" in ckpt:
            sd = ckpt["model"]
            print("[ckpt] usando pesos model")
        elif "state_dict" in ckpt:
            sd = ckpt["state_dict"]
            print("[ckpt] usando state_dict")
        else:
            sd = ckpt
            print("[ckpt] usando checkpoint direto")
    else:
        sd = ckpt
        print("[ckpt] checkpoint nao e dict")

    # remove prefixo DDP 'module.'
    clean = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(clean, strict=False)
    print(f"[ckpt] ausentes={len(missing)}  extras={len(unexpected)}")
    if missing:
        print("  primeiras ausentes:", list(missing)[:3])
    model.eval()
    return model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = MobileNetV3UNetLogDepth(gn_groups=8).to(device)
print(f"Parametros: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

model = load_checkpoint(model, CHECKPOINT, device, use_ema=USE_EMA)
print("Checkpoint carregado!")

# ── CÉLULA 6: Funções auxiliares ─────────────────────────────────────────

def list_images(path):
    path = Path(path)
    if path.is_file() and path.suffix.lower() in IMG_EXTS:
        return [path]
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    return files


def colorize(depth_m, cmap_name="magma"):
    d = depth_m.astype(np.float32)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    if hi - lo < 1e-6:
        lo, hi = d.min(), d.max()
    d = np.clip((d - lo) / (hi - lo + 1e-8), 0, 1)
    return (plt.get_cmap(cmap_name)(d)[:, :, :3] * 255).astype(np.uint8)


@torch.no_grad()
def infer(model, img_path, h, w, device):
    pil = Image.open(img_path).convert("RGB")
    orig_w, orig_h = pil.size
    x = torch.from_numpy(
        np.array(pil.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    ).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        depth = torch.exp(model(x))[0, 0].float().cpu().numpy()

    depth = cv2.resize(depth, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return np.array(pil, dtype=np.uint8), depth


def show(rgb, depth, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    axes[0].axis("off")
    axes[1].imshow(colorize(depth))
    axes[1].set_title(f"Depth  min={depth.min():.2f}m  max={depth.max():.2f}m  med={np.median(depth):.2f}m")
    axes[1].axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.show()


def save(img_path, depth, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(img_path).stem
    np.save(str(out_dir / f"{stem}.npy"), depth.astype(np.float32))
    cv2.imwrite(str(out_dir / f"{stem}.png"), np.clip(depth * 1000, 0, 65535).astype(np.uint16))
    cv2.imwrite(str(out_dir / f"{stem}_color.jpg"), cv2.cvtColor(colorize(depth), cv2.COLOR_RGB2BGR))


# ── CÉLULA 7: Rodar inferência ───────────────────────────────────────────

images = list_images(INPUT)
print(f"Imagens encontradas: {len(images)}")

for i, img_path in enumerate(images):
    rgb, depth = infer(model, img_path, INPUT_H, INPUT_W, device)

    if i < SHOW_MAX:
        show(rgb, depth, title=img_path.name)

    if SAVE:
        save(img_path, depth, OUTPUT_DIR)

    if (i + 1) % 10 == 0:
        print(f"  {i + 1}/{len(images)} processadas...")

print(f"\nConcluido! {len(images)} imagens.")
if SAVE:
    print(f"Resultados em: {OUTPUT_DIR}")

# ── CÉLULA 8 (opcional): Upload de imagem direto no Colab ────────────────
# from google.colab import files
# import io
#
# uploaded = files.upload()
# for filename, content in uploaded.items():
#     pil = Image.open(io.BytesIO(content))
#     tmp = Path(f"/content/{filename}")
#     pil.save(str(tmp))
#     rgb, depth = infer(model, tmp, INPUT_H, INPUT_W, device)
#     show(rgb, depth, title=filename)
#     color_path = f"/content/{tmp.stem}_color.jpg"
#     cv2.imwrite(color_path, cv2.cvtColor(colorize(depth), cv2.COLOR_RGB2BGR))
#     files.download(color_path)

# ── CÉLULA 9 (opcional): Histograma ─────────────────────────────────────
# fig, axes = plt.subplots(1, 2, figsize=(13, 4))
# axes[0].hist(depth.flatten(), bins=100, color='steelblue', edgecolor='none')
# axes[0].set_xlabel("Profundidade (m)"); axes[0].set_ylabel("Frequencia")
# axes[0].axvline(np.median(depth), color='red', linestyle='--',
#                 label=f'mediana={np.median(depth):.2f}m')
# axes[0].legend(); axes[0].set_title("Distribuicao de profundidade")
# im = axes[1].imshow(depth, cmap='magma')
# plt.colorbar(im, ax=axes[1], label='metros')
# axes[1].set_title("Depth map"); axes[1].axis("off")
# plt.tight_layout(); plt.show()
