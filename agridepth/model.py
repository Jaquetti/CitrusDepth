#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Arquitetura AgriDepth — fonte única da verdade.

MobileNetV3-Large (timm, features_only) + ASPP-lite + decoder U-Net separável.
Saída: log-depth (1 canal) → depth_m = exp(output).

GroupNorm em todo o decoder (estável com batch pequeno); BatchNorm só existe no
encoder timm e é congelada durante o treino.
"""

from pathlib import Path
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ══════════════════════════════════════════════════════════
# Blocos
# ══════════════════════════════════════════════════════════
def _gn_groups_for(ch: int, wanted: int) -> int:
    g = min(wanted, ch)
    while ch % g != 0 and g > 1:
        g -= 1
    return g


class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, gn_groups=8):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False)
        self.gn = nn.GroupNorm(_gn_groups_for(out_ch, gn_groups), out_ch)
        self.act = nn.SiLU(inplace=False)

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))


class DWSeparableGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, gn_groups=8):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.gn1 = nn.GroupNorm(_gn_groups_for(in_ch, gn_groups), in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.gn2 = nn.GroupNorm(_gn_groups_for(out_ch, gn_groups), out_ch)
        self.act = nn.SiLU(inplace=False)

    def forward(self, x):
        x = self.act(self.gn1(self.dw(x)))
        return self.act(self.gn2(self.pw(x)))


class ASPPLite(nn.Module):
    def __init__(self, in_ch, out_ch, gn_groups=8):
        super().__init__()

        def GN(ch):
            return nn.GroupNorm(gn_groups, ch) if ch % gn_groups == 0 else nn.GroupNorm(1, ch)

        self.c1 = ConvGNAct(in_ch, out_ch, k=1, s=1, p=0, gn_groups=gn_groups)
        self.d2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2, bias=False),
            GN(out_ch), nn.SiLU(inplace=False),
        )
        self.d4 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=4, dilation=4, bias=False),
            GN(out_ch), nn.SiLU(inplace=False),
        )
        self.d6 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=6, dilation=6, bias=False),
            GN(out_ch), nn.SiLU(inplace=False),
        )
        # GN entre Conv e SiLU também no ramo de pooling global — sem isso o
        # state_dict diverge dos checkpoints treinados.
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            GN(out_ch), nn.SiLU(inplace=False),
        )
        self.fuse = ConvGNAct(out_ch * 5, out_ch, k=1, s=1, p=0, gn_groups=gn_groups)

    def forward(self, x):
        _, _, h, w = x.shape
        p = F.interpolate(self.pool(x), size=(h, w), mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([self.c1(x), self.d2(x), self.d4(x), self.d6(x), p], 1))


class UpBlockSep(nn.Module):
    """Dois convs separáveis (c1 + c2) — não um só."""

    def __init__(self, in_ch, skip_ch, out_ch, gn_groups=8):
        super().__init__()
        self.c1 = DWSeparableGNAct(in_ch + skip_ch, out_ch, gn_groups=gn_groups)
        self.c2 = DWSeparableGNAct(out_ch, out_ch, gn_groups=gn_groups)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.c2(self.c1(torch.cat([x, skip], 1)))


# ══════════════════════════════════════════════════════════
# Modelo
# ══════════════════════════════════════════════════════════
class MobileNetV3UNetLogDepth(nn.Module):
    def __init__(self, gn_groups: int = 8,
                 encoder_name: str = "mobilenetv3_large_100",
                 pretrained: bool = False):
        super().__init__()
        self.encoder_name = encoder_name
        self.encoder = timm.create_model(
            encoder_name, pretrained=pretrained,
            features_only=True, out_indices=(0, 1, 2, 3, 4),
        )
        chs = self.encoder.feature_info.channels()

        # MobileNetV3 usa Hardswish/ReLU inplace=True; com AMP+DDP isso corrompe
        # o grafo de gradiente (erro de versão de tensor no backward).
        for m in self.encoder.modules():
            if isinstance(m, (nn.Hardswish, nn.ReLU, nn.ReLU6, nn.SiLU, nn.Mish)):
                if hasattr(m, "inplace"):
                    m.inplace = False

        self.pre = ConvGNAct(chs[-1], 256, k=1, s=1, p=0, gn_groups=gn_groups)
        self.aspp = ASPPLite(256, 256, gn_groups=gn_groups)
        self.up4 = UpBlockSep(256, chs[3], 192, gn_groups=gn_groups)
        self.up3 = UpBlockSep(192, chs[2], 128, gn_groups=gn_groups)
        self.up2 = UpBlockSep(128, chs[1], 96, gn_groups=gn_groups)
        self.up1 = UpBlockSep(96, chs[0], 64, gn_groups=gn_groups)
        self.head = nn.Sequential(
            DWSeparableGNAct(64, 64, gn_groups=gn_groups),
            nn.Conv2d(64, 1, 1),
        )

    def forward_features(self, x):
        """
        Devolve `(log_depth, d1)` — a saída normal mais o mapa de 64 canais que
        a alimenta, em meia resolução.

        Existe para pendurar uma segunda cabeça (segmentação) no MESMO tronco,
        sem duplicar o forward. É um método novo, não um parâmetro novo: o
        `state_dict` não muda e os checkpoints já treinados seguem carregando
        com `strict=True`.
        """
        f1, f2, f3, f4, f5 = self.encoder(x)
        b = self.aspp(self.pre(f5))
        d4 = self.up4(b, f4)
        d3 = self.up3(d4, f3)
        d2 = self.up2(d3, f2)
        d1 = self.up1(d2, f1)
        out = self.head(d1)
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear",
                             align_corners=False), d1

    def forward(self, x):
        return self.forward_features(x)[0]


SEG_HEADS = ("gn", "simples", "linear")


def build_seg_head(n_classes: int = 3, tipo: str = "gn", gn_groups: int = 8):
    """
    Cabeça de segmentação sobre o mapa `d1` (64 canais, meia resolução).

    O `tipo` existe porque a variante `gn` — idêntica em desenho à cabeça de
    profundidade — custa **+8,90 ms (+15,8%)** no Jetson AGX Xavier, apesar de
    ter só 0,09% dos parâmetros do modelo. A causa não são multiplicações: seus
    dois `GroupNorm` viram `PLUGIN_V2: InstanceNormalization` no TensorRT 8.4,
    que é plugin e não kernel nativo.

      gn       DWSeparableGNAct + 1x1  — 5.123 par., 2 plugins de norm.
               Espelha a cabeça de profundidade, então a comparação entre as
               duas tarefas não fica confundida por capacidade.

      simples  mesma topologia SEM normalização — 4.995 par., zero plugins.
               Capacidade praticamente igual à `gn` (−2,5%), então a diferença
               de qualidade isola o efeito da normalização, e a de latência
               isola o custo dos plugins.

      linear   uma única 1x1 — 195 par. É o piso absoluto de custo, e serve
               para saber quanto da qualidade vem da cabeça e quanto já estava
               pronto no `d1`.
    """
    if tipo == "gn":
        return nn.Sequential(DWSeparableGNAct(64, 64, gn_groups=gn_groups),
                             nn.Conv2d(64, n_classes, 1))
    if tipo == "simples":
        return nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=True),
            nn.SiLU(inplace=False),
            nn.Conv2d(64, 64, 1, bias=True),
            nn.SiLU(inplace=False),
            nn.Conv2d(64, n_classes, 1))
    if tipo == "linear":
        return nn.Conv2d(64, n_classes, 1)
    raise ValueError(f"tipo de cabeça desconhecido: {tipo!r} (use {SEG_HEADS})")


def build_model(encoder_name: str = "mobilenetv3_large_100",
                gn_groups: int = 8,
                pretrained: bool = False) -> MobileNetV3UNetLogDepth:
    return MobileNetV3UNetLogDepth(
        gn_groups=gn_groups, encoder_name=encoder_name, pretrained=pretrained
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ══════════════════════════════════════════════════════════
# Checkpoints
# ══════════════════════════════════════════════════════════
def merge_ema_into_state(model: nn.Module, shadow: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    O shadow do EMA guarda só tensores float — buffers int (num_batches_tracked)
    ficam de fora. Sobrepõe o shadow sobre o state_dict do modelo para obter um
    state_dict completo e carregável com strict=True.
    """
    sd = model.state_dict()
    out = {}
    for k, v in sd.items():
        out[k] = shadow[k].to(v.device, v.dtype) if k in shadow else v
    return out


def load_student_weights(model: nn.Module,
                         ckpt_path: Union[str, Path],
                         device: Optional[torch.device] = None,
                         weights: str = "model",
                         allow_partial: bool = False) -> nn.Module:
    """
    Carrega pesos do student.

    weights: "model" (default) ou "ema".
      O protocolo de avaliação do artigo usa "model" — mantenha o mesmo valor em
      treino, avaliação, inferência e exportação, senão os números não batem.

    Por padrão carrega com strict=True: um decoder faltando vira erro em vez de
    virar um modelo com decoder aleatório e depth map silenciosamente ruim.
    """
    if weights not in ("model", "ema"):
        raise ValueError(f"weights deve ser 'model' ou 'ema', recebi {weights!r}")

    map_location = device if device is not None else "cpu"
    ckpt = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)

    if not isinstance(ckpt, dict):
        state = ckpt
    elif weights == "ema":
        if "ema" not in ckpt:
            raise KeyError(f"--weights ema mas o checkpoint {ckpt_path} não tem chave 'ema'")
        state = merge_ema_into_state(model, ckpt["ema"])
    else:
        state = ckpt.get("model", ckpt)

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        msg = (f"Checkpoint {ckpt_path} não bate com a arquitetura:\n"
               f"  missing   ({len(missing)}): {missing[:6]}\n"
               f"  unexpected({len(unexpected)}): {unexpected[:6]}")
        if not allow_partial:
            raise RuntimeError(msg + "\nUse allow_partial=True se isso for intencional.")
        print(f"[WARN] {msg}")

    model.eval()
    return model
