#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quanto custa reduzir a resolução de entrada? — profundidade E segmentação.

O PROTOCOLO, E POR QUE ELE IMPORTA
──────────────────────────────────
A pergunta do deploy é: *"se eu alimentar 640×360 em vez de 1280×720, quanto
perco?"*. O robô consome a saída em resolução plena de qualquer forma, então a
medição correta é:

    RGB 1280×720  ->  reduz para R  ->  modelo  ->  AMPLIA de volta p/ 1280×720
                                                     ->  compara com o GT ORIGINAL

O **ground truth nunca é redimensionado**. Todas as resoluções são comparadas
contra exatamente o mesmo conjunto de pontos de LiDAR e as mesmas máscaras.

Isso NÃO é o que `eval_with_gt.py --h --w` faz: lá o GT é reamostrado junto com
a imagem (`INTER_NEAREST`), e a 320×180 os pontos esparsos do LiDAR são
dizimados — cada resolução acabaria julgada contra um conjunto de pontos
diferente, misturando a degradação do modelo com a do GT. Números obtidos assim
parecem melhores do que a realidade do deploy, porque o alvo também ficou mais
fácil.

LATÊNCIA
────────
Medida com aquecimento e `cuda.synchronize()`, no mesmo processo e em sequência,
para que as resoluções sejam comparáveis entre si. **Não é número de Jetson** —
serve para achar o joelho da curva, onde reduzir mais para de acelerar porque a
GPU já está subocupada e o custo passa a ser fixo (lançamento de kernel,
memória).

Uso:
  python deployment/sweep_resolucao.py \\
      --ckpt runs/stage2_mnv3l/best.pt --seg_ckpt runs/v2_tudo_prof/best.pt \\
      --n 400 --out runs/sweep_resolucao.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CLASSES = ("ceu", "solo", "arvore")
IGNORE = 255
# 16:9 sempre — mudar a proporção introduz uma variável a mais (distorção
# geométrica) num experimento que quer medir só o efeito da resolução.
RESOLUCOES = [(720, 1280), (540, 960), (360, 640), (270, 480),
              (216, 384), (180, 320), (144, 256)]


def build_argparser():
    p = argparse.ArgumentParser(
        description="Custo de reduzir a resolução de entrada",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--encoder", type=str, default="mobilenetv3_large_100")
    p.add_argument("--seg_ckpt", type=Path, default=None,
                   help="Sem isto, mede só profundidade.")
    p.add_argument("--rgb_dir", type=Path, default=Path("depth_dataset/rgb"))
    p.add_argument("--depth_dir", type=Path, default=Path("depth_dataset/depth"))
    p.add_argument("--mascaras", type=Path, default=Path("sky_masks_m2f2"))
    p.add_argument("--split_file", type=Path, default=Path("depth_dataset/splits.json"))
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min_depth", type=float, default=0.3)
    p.add_argument("--max_depth", type=float, default=80.0)
    p.add_argument("--out", type=Path, default=Path("runs/sweep_resolucao.json"))
    return p


def metricas_prof(pred, gt, a):
    """AbsRel, RMSE e δ1 por IMAGEM — a convenção do resto do projeto."""
    m = (np.isfinite(gt) & (gt > a.min_depth) & (gt < a.max_depth)
         & np.isfinite(pred) & (pred > 0.01))
    if int(m.sum()) < 10:
        return None
    p, g = pred[m], gt[m]
    r = np.maximum(p / g, g / p)
    return (float((np.abs(p - g) / g).mean()),
            float(np.sqrt(((p - g) ** 2).mean())),
            float((r < 1.25).mean()), int(m.sum()))


def main():
    a = build_argparser().parse_args()
    import cv2
    import torch
    import torch.nn as nn
    from PIL import Image
    from agridepth.model import DWSeparableGNAct, build_model
    from agridepth.splits import load_splits

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    base = build_model(a.encoder, pretrained=False)
    base.load_state_dict(blob.get("model", blob.get("state_dict", blob)), strict=True)
    base = base.to(dev).eval()

    cabeca = None
    if a.seg_ckpt is not None:
        sb = torch.load(a.seg_ckpt, map_location="cpu", weights_only=False)
        cabeca = nn.Sequential(DWSeparableGNAct(64, 64),
                               nn.Conv2d(64, len(CLASSES), 1))
        cabeca.load_state_dict(sb["head"])
        cabeca = cabeca.to(dev).eval()

    stems = sorted(load_splits(a.split_file).stems(a.split))
    rng = np.random.RandomState(a.seed)
    stems = [stems[i] for i in rng.choice(len(stems), min(a.n, len(stems)), replace=False)]
    dirs = {"ceu": a.mascaras,
            "solo": a.mascaras.parent / f"{a.mascaras.name}_solo",
            "arvore": a.mascaras.parent / f"{a.mascaras.name}_arvore"}

    # Carrega TUDO em resolução plena, uma vez. O GT não é tocado depois disso.
    print(f"\n  carregando {len(stems)} amostras em 1280x720 ...")
    dados = []
    for st in stems:
        rp, dp = a.rgb_dir / f"{st}.png", a.depth_dir / f"{st}.png"
        if not (rp.exists() and dp.exists()):
            continue
        rgb = np.asarray(Image.open(rp).convert("RGB").resize((1280, 720), Image.BILINEAR))
        gt = np.array(Image.open(dp), dtype=np.uint16).astype(np.float32) / 1000.0
        if gt.shape != (720, 1280):
            gt = cv2.resize(gt, (1280, 720), interpolation=cv2.INTER_NEAREST)
        lab = None
        if cabeca is not None:
            lab = np.full((720, 1280), IGNORE, np.uint8)
            ok = True
            for i, k in ((2, "arvore"), (1, "solo"), (0, "ceu")):
                m = cv2.imread(str(dirs[k] / f"{st}.png"), cv2.IMREAD_UNCHANGED)
                if m is None:
                    ok = False
                    break
                if m.ndim == 3:
                    m = m[:, :, 0]
                if m.shape != (720, 1280):
                    m = cv2.resize(m, (1280, 720), interpolation=cv2.INTER_NEAREST)
                lab[m > 127] = i
            if not ok:
                lab = None
        dados.append((rgb, gt, lab))
    print(f"  {len(dados)} amostras | GT mantido em 1280x720 para TODAS as resoluções\n")

    print(f"  {'entrada':<12}{'Mpx':>6}{'AbsRel':>9}{'δ1':>8}{'RMSE':>8}"
          f"{'mIoU':>8}{'ms':>8}{'FPS':>7}")
    saida = []
    for (H, W) in RESOLUCOES:
        t_in = torch.empty(1, 3, H, W, device=dev)
        # aquecimento: sem isto a primeira resolução absorve a inicialização
        with torch.no_grad():
            for _ in range(5):
                base(torch.rand_like(t_in))
        if dev.type == "cuda":
            torch.cuda.synchronize()

        ar, rm, d1s, conf, ts = [], [], [], np.zeros((3, 3), np.int64), []
        for rgb, gt, lab in dados:
            x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            x = x.to(dev)
            if (H, W) != (720, 1280):
                x = torch.nn.functional.interpolate(
                    x, size=(H, W), mode="bilinear", align_corners=False)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                log_d, feat = base.forward_features(x)
                cls = cabeca(feat) if cabeca is not None else None
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)

            # AMPLIA a predição de volta e compara com o GT original
            pred = torch.exp(torch.nn.functional.interpolate(
                log_d, size=(720, 1280), mode="bilinear", align_corners=False))
            pred = pred[0, 0].float().cpu().numpy()
            r = metricas_prof(pred, gt, a)
            if r:
                ar.append(r[0]); rm.append(r[1]); d1s.append(r[2])
            if cls is not None and lab is not None:
                cl = torch.nn.functional.interpolate(
                    cls, size=(720, 1280), mode="bilinear",
                    align_corners=False).argmax(1)[0].cpu().numpy()
                v = lab != IGNORE
                conf += np.bincount(lab[v].astype(np.int64) * 3 + cl[v],
                                    minlength=9).reshape(3, 3)

        inter = np.diag(conf).astype(float)
        iou = inter / np.maximum(conf.sum(0) + conf.sum(1) - inter, 1)
        miou = float(iou.mean()) if conf.sum() else float("nan")
        lat = float(np.median(ts))
        linha = dict(h=H, w=W, mpx=round(H * W / 1e6, 3),
                     absrel=float(np.mean(ar)), rmse=float(np.mean(rm)),
                     delta1=float(np.mean(d1s)), miou=miou, ms=lat,
                     iou={n: float(iou[i]) for i, n in enumerate(CLASSES)})
        saida.append(linha)
        print(f"  {W}x{H:<7}{linha['mpx']:>6.2f}{linha['absrel']:>9.4f}"
              f"{linha['delta1']:>8.4f}{linha['rmse']:>8.3f}"
              f"{miou:>8.4f}{lat:>8.2f}{1000/lat:>7.0f}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(
        ckpt=str(a.ckpt), seg_ckpt=str(a.seg_ckpt), n=len(dados),
        protocolo="GT em 1280x720 para todas; so a ENTRADA e reduzida",
        resultados=saida), indent=2), encoding="utf-8")

    b = saida[0]
    print(f"\n  degradação relativa a {b['w']}x{b['h']}:")
    print(f"  {'entrada':<12}{'AbsRel':>10}{'δ1':>10}{'mIoU':>10}{'latência':>11}")
    for s in saida[1:]:
        mi = (f"{100*(s['miou']-b['miou'])/b['miou']:+9.1f}%"
              if np.isfinite(s["miou"]) else f"{'—':>10}")
        print(f"  {s['w']}x{s['h']:<7}"
              f"{100*(s['absrel']-b['absrel'])/b['absrel']:+9.1f}%"
              f"{100*(s['delta1']-b['delta1'])/b['delta1']:+9.1f}%"
              f"{mi}{100*(s['ms']-b['ms'])/b['ms']:+10.1f}%")
    print(f"\n  -> {a.out}")
    print("  Latência é de desktop; serve para achar o JOELHO da curva, não para\n"
          "  publicar. O número publicável é o do Jetson.")


if __name__ == "__main__":
    main()
