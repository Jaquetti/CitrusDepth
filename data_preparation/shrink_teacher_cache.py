#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reduz o cache do teacher para a resolução de treino, em float16.

Motivo
──────
O cache do DA3 é gravado em 720p float32 (~2.4 MB por frame), mas a Etapa 1
treina em 480x640 — o `DepthDataset` reduz cada mapa logo após carregá-lo. Cada
época transferia ~34 GB pela rede para usar um terço dos pixels, e o treino ficava
limitado por I/O (a época media ~16 min, exatamente o tempo de ler 34 GB no NFS).

Medido neste dataset (20.562 frames):

    720p    fp32 (original)   2.40 MB/frame   34.1 GB/época   42.0 GB total
    480x640 fp32              0.81 MB/frame   11.9 GB/época   16.6 GB total
    480x640 fp16              0.17 MB/frame    2.5 GB/época    3.4 GB total

O fp16 comprime desproporcionalmente melhor porque o ruído de mantissa do fp32 é
incompressível; truncá-lo deixa muito mais redundância para o compressor achar.

Isto NÃO altera a numérica do treino: o redimensionamento usa exatamente o mesmo
`resize_depth_np` (F.interpolate bilinear) que o dataset já aplicava a cada
leitura — a diferença é fazê-lo uma vez, e não 14.757 vezes por época. O único
efeito novo é a quantização fp16, medida em erro máximo de 7,8 mm (mediana
0,8 mm) sobre profundidades de 1,4 a 18,3 m — uma ordem de grandeza abaixo da
precisão do LiDAR usado como referência.

  ATENÇÃO AO DIRETÓRIO DE TRABALHO
  A chave do cache é `sha1(str(caminho_do_rgb))` — a STRING do caminho. O cache
  original foi gerado com caminho relativo (`depth_dataset/rgb/...`), a partir de
  `projetos/agridepth`. Rode este script do MESMO diretório e com a MESMA forma de
  caminho, senão nenhuma entrada é encontrada. O script aborta se não achar nada,
  em vez de gerar um cache vazio silenciosamente.

Uso:
  cd <pasta de onde o cache original foi gerado>
  python .../data_preparation/shrink_teacher_cache.py \
      --rgb_dir   depth_dataset/rgb \
      --cache_dir da3_cache_720p \
      --out_dir   da3_cache_480x640_fp16 \
      --h 480 --w 640 --workers 8

Depois, na Etapa 1: `--cache_dir da3_cache_480x640_fp16`.
A Etapa 2 continua usando o cache alinhado de 720p — é a resolução em que treina.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Reusa as funções do pacote em vez de reimplementá-las: a chave sha1 e o
# redimensionamento TÊM de ser idênticos aos que o dataset usa em tempo de treino.
from agridepth.data import (atomic_save_npz_compressed, list_images,
                            resize_depth_np, safe_load_depth_npz, sha1_of_path)


def build_argparser():
    p = argparse.ArgumentParser(
        description="Reduz o cache do teacher para a resolução de treino em fp16",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--rgb_dir", type=Path, required=True,
                   help="MESMA forma de caminho usada ao gerar o cache (relativa!).")
    p.add_argument("--cache_dir", type=Path, required=True, help="Cache de origem.")
    p.add_argument("--out_dir", type=Path, required=True, help="Cache reduzido.")
    p.add_argument("--h", type=int, default=480)
    p.add_argument("--w", type=int, default=640)
    p.add_argument("--dtype", type=str, default="float16",
                   choices=["float16", "float32"],
                   help="float16 é ~5x menor que float32 e perde <8 mm.")
    p.add_argument("--workers", type=int, default=8,
                   help="Threads. Satura em ~8 no NFS (16 rende so +5%%).")
    p.add_argument("--overwrite", action="store_true",
                   help="Reconverte arquivos que já existem no destino.")
    p.add_argument("--limit", type=int, default=0,
                   help="Converte só os N primeiros (teste rápido). 0 = todos.")
    p.add_argument("--verify", type=int, default=8,
                   help="Relê N arquivos convertidos e compara com o original.")
    return p


def main():
    args = build_argparser().parse_args()
    dtype = np.float16 if args.dtype == "float16" else np.float32

    rgb_paths = list_images(args.rgb_dir)
    if not rgb_paths:
        raise SystemExit(f"Nenhuma imagem em {args.rgb_dir}")
    if args.limit:
        rgb_paths = rgb_paths[:args.limit]

    # Falha cedo se o cwd/forma de caminho estiver errado, em vez de produzir um
    # cache vazio que só daria erro no primeiro batch do treino.
    amostra = rgb_paths[:: max(1, len(rgb_paths) // 50)][:50]
    achados = sum((args.cache_dir / f"{sha1_of_path(p)}.npz").exists() for p in amostra)
    if achados == 0:
        raise SystemExit(
            f"\nNenhuma das {len(amostra)} amostras foi encontrada em {args.cache_dir}.\n"
            f"A chave é sha1 da STRING do caminho. Exemplo procurado:\n"
            f"  {rgb_paths[0]}\n  -> {sha1_of_path(rgb_paths[0])}.npz\n"
            f"Rode do mesmo diretório e com a mesma forma de caminho usada ao gerar\n"
            f"o cache (provavelmente `cd projetos/agridepth` e --rgb_dir depth_dataset/rgb)."
        )
    if achados < len(amostra):
        print(f"[AVISO] só {achados}/{len(amostra)} amostras têm cache. "
              f"Os frames sem cache serão pulados.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Origem  : {args.cache_dir}")
    print(f"  Destino : {args.out_dir}")
    print(f"  Alvo    : {args.w}x{args.h}  {args.dtype}")
    print(f"  Frames  : {len(rgb_paths)}  |  {args.workers} threads\n")

    lock = Lock()
    stats = {"ok": 0, "pulado": 0, "sem_cache": 0, "erro": 0,
             "bytes_in": 0, "bytes_out": 0}
    t0 = time.time()

    def converte(rgb_path: Path):
        src = args.cache_dir / f"{sha1_of_path(rgb_path)}.npz"
        dst = args.out_dir / f"{sha1_of_path(rgb_path)}.npz"

        if not src.exists():
            with lock:
                stats["sem_cache"] += 1
            return
        if dst.exists() and not args.overwrite:
            with lock:
                stats["pulado"] += 1
            return

        try:
            n_in = src.stat().st_size
            depth = safe_load_depth_npz(src)                 # -> float32
            small = resize_depth_np(depth, args.h, args.w)   # mesmo interpolate do dataset
            atomic_save_npz_compressed(dst, depth=small.astype(dtype))
            n_out = dst.stat().st_size
        except Exception as e:                                # noqa: BLE001
            with lock:
                stats["erro"] += 1
            print(f"  [erro] {src.name}: {type(e).__name__}: {e}")
            return

        with lock:
            stats["ok"] += 1
            stats["bytes_in"] += n_in
            stats["bytes_out"] += n_out
            feitos = stats["ok"] + stats["pulado"] + stats["sem_cache"]
            if feitos % 500 == 0:
                dt = time.time() - t0
                taxa = feitos / max(dt, 1e-6)
                falta = (len(rgb_paths) - feitos) / max(taxa, 1e-6)
                print(f"  {feitos:6d}/{len(rgb_paths)}  {taxa:5.1f} arq/s  "
                      f"faltam ~{falta / 60:.1f} min")

    if args.workers > 1:
        with ThreadPoolExecutor(args.workers) as ex:
            list(ex.map(converte, rgb_paths))
    else:
        for p in rgb_paths:
            converte(p)

    dt = time.time() - t0
    gi, go = stats["bytes_in"] / 1e9, stats["bytes_out"] / 1e9
    print(f"\n  {'-' * 54}")
    print(f"  Convertidos : {stats['ok']}")
    print(f"  Pulados     : {stats['pulado']} (já existiam)")
    print(f"  Sem cache   : {stats['sem_cache']}")
    print(f"  Erros       : {stats['erro']}")
    print(f"  Tempo       : {dt / 60:.1f} min")
    if stats["ok"]:
        print(f"  Tamanho     : {gi:.1f} GB -> {go:.2f} GB  "
              f"({100 * go / max(gi, 1e-9):.0f}% do original, "
              f"{gi / max(go, 1e-9):.1f}x menor)")

    (args.out_dir / "cache_meta.json").write_text(json.dumps({
        "source_cache": str(args.cache_dir),
        "rgb_dir": str(args.rgb_dir),
        "h": args.h, "w": args.w, "dtype": args.dtype,
        "n_frames": stats["ok"] + stats["pulado"],
        # Deriva do argumento em vez de citar um nome fixo: a versão anterior
        # dizia "da3_cache_720p" sempre, contradizendo o campo source_cache
        # quando o script era usado sobre o cache alinhado.
        "note": f"Reduzido de {args.cache_dir}. Chaves sha1 preservadas. "
                f"Resize identico ao resize_depth_np do dataset.",
    }, indent=2), encoding="utf-8")

    # ── Verificação: relê e compara com o original ──
    if args.verify and stats["ok"]:
        print(f"\n  Verificando {args.verify} arquivos contra o original...")
        conferidos = [p for p in rgb_paths
                      if (args.out_dir / f"{sha1_of_path(p)}.npz").exists()]
        passo = max(1, len(conferidos) // args.verify)
        pior = 0.0
        for p in conferidos[::passo][:args.verify]:
            orig = resize_depth_np(
                safe_load_depth_npz(args.cache_dir / f"{sha1_of_path(p)}.npz"),
                args.h, args.w)
            novo = safe_load_depth_npz(args.out_dir / f"{sha1_of_path(p)}.npz")
            if novo.shape != (args.h, args.w):
                raise SystemExit(f"  FALHOU: {p.name} tem shape {novo.shape}")
            pior = max(pior, float(np.abs(novo - orig).max()))
        print(f"  OK — erro máximo vs. original redimensionado: {pior * 1000:.2f} mm")

    print(f"\n  Use na Etapa 1:  --cache_dir {args.out_dir}")
    print(f"  A Etapa 2 continua com o cache alinhado de 720p.\n")


if __name__ == "__main__":
    main()
