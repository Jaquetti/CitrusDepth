#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compara dois checkpoints da Etapa 1 na ablação da máscara de céu.

POR QUE ESTE SCRIPT EXISTE
──────────────────────────
`val_loss` NÃO compara os dois braços. Ligar `--sky_mask_dir` remove ~25% dos
pixels do denominador de toda loss mascarada — e justamente os mais difíceis (o
céu tem erro 1,51x maior que a cena). O braço com máscara sai com `val_loss`
menor por aritmética, não por qualidade.

As duas comparações honestas na Etapa 1 são:

  1. erro contra o teacher restrito aos pixels de CENA (mesma região, mesmo
     denominador, para os dois modelos);
  2. o que cada um prevê no CÉU — que nenhuma métrica captura, porque o LiDAR
     não retorna céu, mas que decide se o mapa é utilizável.

A (2) é o motivo de `--w_sky_floor` existir: mascarar sem piso fez o céu colapsar
para 3,12 m, três vezes mais PERTO que a cena.

Uso:
  cd /caminho/para/agridepth
  python evaluation/compare_sky_ablation.py \
      --rgb_dir      depth_dataset/rgb \
      --cache_dir    da3_cache_480x640_fp16 \
      --split_file   depth_dataset/splits.json \
      --sky_mask_dir sky_masks \
      --ckpt base:runs/stage1_mnv4_base/best.pt \
      --ckpt sky:runs/stage1_mnv4_sky/best.pt \
      --n 200
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agridepth.data import DepthDataset
from agridepth.model import build_model


def build_argparser():
    p = argparse.ArgumentParser(
        description="Ablação da máscara de céu: erro na cena + comportamento no céu",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--rgb_dir", type=Path, required=True)
    p.add_argument("--cache_dir", type=Path, required=True,
                   help="MESMO cache para os dois, senão a comparação não vale.")
    p.add_argument("--split_file", type=Path, required=True)
    p.add_argument("--sky_mask_dir", type=Path, required=True,
                   help="Necessária mesmo para o braço SEM máscara: aqui ela serve\n"
                        "para RECORTAR as regiões na hora de medir, não para treinar.")
    p.add_argument("--ckpt", action="append", required=True, metavar="NOME:CAMINHO",
                   help="Repita para cada braço. Ex: --ckpt base:runs/a/best.pt")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=200, help="Frames avaliados.")
    p.add_argument("--h", type=int, default=480)
    p.add_argument("--w", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--min_depth", type=float, default=0.3)
    p.add_argument("--max_depth", type=float, default=80.0)
    p.add_argument("--seed", type=int, default=0,
                   help="Semente da amostragem estratificada.")
    return p


def main():
    args = build_argparser().parse_args()

    manifest = json.loads(args.split_file.read_text(encoding="utf-8"))
    all_stems = manifest["splits"][args.split]

    # Amostra ESTRATIFICADA por sequência. Um `all_stems[:n]` pega os primeiros
    # stems em ordem alfabética, que são uma sequência inteira: com n=300 neste
    # dataset saíam 285 frames de uma bag e 15 de outra, de 11 disponíveis. A
    # comparação virava "qual braço é melhor nesta rua", não no split.
    by_seq = {}
    for st in all_stems:
        m = re.match(r"(.+)_frame_\d+$", st)
        by_seq.setdefault(m.group(1) if m else st, []).append(st)
    seq_names = sorted(by_seq)
    per_seq = max(1, args.n // len(seq_names))
    rs = np.random.RandomState(args.seed)
    stems, seq_of = [], []
    for sq in seq_names:
        items = sorted(by_seq[sq])
        idx = rs.choice(len(items), size=min(per_seq, len(items)), replace=False)
        for i in sorted(idx):
            stems.append(items[i])
            seq_of.append(sq)
    seq_of = np.array(seq_of)

    paths = [args.rgb_dir / f"{s}.png" for s in stems]
    missing = [p for p in paths[:5] if not p.exists()]
    if missing:
        raise SystemExit(f"RGB não encontrado: {missing[0]}\n"
                         f"Rode do mesmo diretório usado no treino.")

    ds = DepthDataset(paths, args.cache_dir, args.h, args.w,
                      sky_mask_dir=args.sky_mask_dir, augment=False)
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.num_workers, shuffle=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n  {len(paths)} frames de {args.split} ({per_seq} por sequência x "
          f"{len(seq_names)} sequências) | {args.w}x{args.h} | cache {args.cache_dir}")
    print(f"  Céu recortado por {args.sky_mask_dir} (só para medir)\n")

    rows, per_image = [], {}
    for spec in args.ckpt:
        if ":" not in spec:
            raise SystemExit(f"--ckpt precisa ser NOME:CAMINHO, recebi {spec!r}")
        name, ck = spec.split(":", 1)

        blob = torch.load(ck, map_location="cpu", weights_only=False)
        enc = blob.get("config", {}).get("encoder_name", "mobilenetv4_conv_medium")
        model = build_model(enc, pretrained=False)
        model.load_state_dict(blob.get("model", blob.get("state_dict", blob)), strict=True)
        model = model.to(dev).eval()

        scene_err, sky_pred, scene_pred = [], [], []
        with torch.no_grad():
            for b in dl:
                log_pred = model(b["rgb"].to(dev)).float().cpu().numpy()
                pred_m = np.exp(log_pred)
                tdepth = b["teacher_depth"].numpy()
                sky = b["sky_mask"].numpy() > 0.5

                scene = ((~sky) & np.isfinite(tdepth)
                         & (tdepth > args.min_depth) & (tdepth < args.max_depth))
                err = np.abs(log_pred - np.log(np.clip(tdepth, 1e-4, None)))

                for i in range(pred_m.shape[0]):
                    # Um valor POR IMAGEM, não um balde de pixels. Agregar por pixel
                    # dá peso maior aos frames com mais pixels válidos e produz
                    # diferenças entre braços que somem no teste pareado — foi o que
                    # aconteceu aqui: 4,2% por pixel viraram 51% dos frames (t=0,20).
                    if scene[i].any():
                        scene_err.append(float(err[i][scene[i]].mean()))
                        scene_pred.append(float(np.median(pred_m[i][scene[i]])))
                    if sky[i].any():
                        sky_pred.append(float(np.median(pred_m[i][sky[i]])))

        e = np.array(scene_err)
        sky_med = float(np.median(sky_pred)) if sky_pred else float("nan")
        sc_med = float(np.median(scene_pred))
        rows.append((name, e.mean(), float(np.median(e)), float(np.percentile(e, 90)),
                     sky_med, sc_med, sky_med / max(sc_med, 1e-9), e.size))
        per_image[name] = e
        del model

    print("  ERRO EM LOG-SPACE CONTRA O TEACHER — só pixels de CENA")
    print(f"  {'braço':<14}{'médio':>10}{'mediana':>10}{'p90':>10}{'n (img)':>10}")
    for r in rows:
        print(f"  {r[0]:<14}{r[1]:>10.4f}{r[2]:>10.4f}{r[3]:>10.4f}{r[7]:>10d}")

    # Teste PAREADO: a média agregada esconde se a diferença é consistente ou se
    # vem de poucos frames. Com os mesmos frames nos dois braços, o pareamento é
    # muito mais sensível que comparar duas médias.
    if len(rows) == 2:
        a, b = rows[0][0], rows[1][0]
        d = per_image[b] - per_image[a]

        # O teste é por SEQUÊNCIA, não por frame. Frames vizinhos a 10-30 Hz são
        # quase cópias: tratá-los como amostras independentes é pseudo-replicação
        # e infla o t por ~sqrt(frames_por_sequencia). Aqui isso transformava um
        # empate (51% dos frames, t=0.20) num falso t=-2.85.
        seqs = sorted(set(seq_of))
        ds = np.array([d[seq_of == sq].mean() for sq in seqs])
        n = len(ds)
        t = ds.mean() / (ds.std(ddof=1) / np.sqrt(n)) if n > 1 and ds.std(ddof=1) > 0 else 0.0
        print(f"\n  PAREADO POR SEQUÊNCIA ({b} vs {a}, n={n} sequências)")
        print(f"    {b} melhor em {int((ds < 0).sum())}/{n} sequências")
        print(f"    por frame: {int((d < 0).sum())}/{len(d)} ({100 * (d < 0).mean():.0f}%)")
        print(f"    diferença média = {ds.mean():+.5f}   t = {t:+.2f}")
        if abs(t) < 2.0:
            print(f"    |t| < 2 — NAO distinguivel de ruido. Com um run por braço, o\n"
                  f"    piso de ruido e a variancia entre SEMENTES, que nao foi medida:\n"
                  f"    afirmar um efeito exigiria repetir cada braço com varias sementes.")

    print("\n  O QUE CADA UM PREVÊ NO CÉU (invisível para AbsRel/RMSE/δ)")
    print(f"  {'braço':<14}{'céu (m)':>12}{'cena (m)':>12}{'razão':>10}   veredito")
    for r in rows:
        ok = "céu mais longe" if r[6] > 1.0 else "*** CÉU MAIS PERTO QUE A CENA ***"
        print(f"  {r[0]:<14}{r[4]:>12.2f}{r[5]:>12.2f}{r[6]:>9.2f}x   {ok}")

    print("\n  A razão precisa ser >> 1. Céu previsto mais perto que a cena é uma\n"
          "  parede fantasma no mapa — use --w_sky_floor no treino.\n")


if __name__ == "__main__":
    main()
