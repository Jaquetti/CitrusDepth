#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
align_cache_with_lidar.py
─────────────────────────
Alinha o cache do teacher DA3 Metric com a escala real do LiDAR.

Para cada frame:
  1. Carrega DA3 depth (denso) do cache
  2. Carrega LiDAR depth (esparso) do dataset
  3. Nos pixels onde LiDAR é válido, calcula:
       scale = median(lidar) / median(da3_nos_mesmos_pixels)
  4. Salva: da3_aligned = da3 * scale

Resultado: cache alinhado onde teacher e LiDAR concordam na escala.
Isso elimina o conflito entre as duas losses no treino.

Uso:
  python align_cache_with_lidar.py \
      --cache_dir     /dados/da3_cache_720p \
      --rgb_dir       /dados/citrus_lidar_dataset/rgb \
      --lidar_depth_dir /dados/citrus_lidar_dataset/depth \
      --output_cache_dir /dados/da3_cache_720p_aligned \
      --h 720 --w 1280 \
      --min_depth 0.3 --max_depth 80.0

Diagnóstico (sem salvar, só mostra estatísticas):
  python align_cache_with_lidar.py \
      --cache_dir     /dados/da3_cache_720p \
      --rgb_dir       /dados/citrus_lidar_dataset/rgb \
      --lidar_depth_dir /dados/citrus_lidar_dataset/depth \
      --output_cache_dir /dados/da3_cache_720p_aligned \
      --h 720 --w 1280 \
      --dry_run
"""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def sha1_of_path(p: Path) -> str:
    h = hashlib.sha1()
    h.update(str(p).encode("utf-8"))
    return h.hexdigest()


def list_images(rgb_dir: Path) -> List[Path]:
    files = [p for p in rgb_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    files.sort()
    return files


def load_lidar_depth(path: Path, h: int, w: int,
                     min_depth: float, max_depth: float
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Carrega LiDAR PNG uint16 (mm → metros). Retorna (depth, mask)."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=bool)

    if raw.ndim == 3:
        raw = raw[:, :, 0]

    if raw.shape != (h, w):
        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)

    depth_m = raw.astype(np.float32) / 1000.0
    mask = (depth_m > min_depth) & (depth_m < max_depth) & np.isfinite(depth_m)
    return depth_m, mask


def atomic_save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp").with_suffix(".npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def resize_bilinear(depth: np.ndarray, h: int, w: int) -> np.ndarray:
    """Mesmo interpolate bilinear que `agridepth.data.resize_depth_np` usa."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(depth)[None, None]
    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
    return t[0, 0].numpy()


def run_pool(fn, items, workers: int, desc: str):
    """
    `fn` sobre `items`, em ordem, com `workers` threads.

    Ambas as fases são limitadas por leitura no NFS, não por CPU — as threads
    esperam I/O e o GIL não estorva. `ex.map` devolve na ordem de entrada, então
    quem chama pode tabular em série e o resultado independe do paralelismo.
    """
    if workers <= 1:
        return [fn(x) for x in tqdm(items, desc=desc)]
    with ThreadPoolExecutor(workers) as ex:
        return list(tqdm(ex.map(fn, items), total=len(items), desc=desc))


def compute_alignment(da3_depth: np.ndarray, lidar_depth: np.ndarray,
                      lidar_mask: np.ndarray, method: str = "median"
                      ) -> Tuple[Optional[float], Optional[float], int]:
    """
    Calcula alinhamento de escala entre DA3 e LiDAR.

    Retorna: (scale, shift, n_valid_pixels)
      - median: da3_aligned = da3 * scale  (shift=0)
      - lsq:    da3_aligned = da3 * scale + shift
    """
    valid = lidar_mask & (da3_depth > 0.01) & np.isfinite(da3_depth)
    n_valid = valid.sum()

    if n_valid < 10:
        return None, None, int(n_valid)

    da3_v = da3_depth[valid]
    lidar_v = lidar_depth[valid]

    if method == "median":
        med_lidar = np.median(lidar_v)
        med_da3 = np.median(da3_v)
        if med_da3 < 1e-6:
            return None, None, int(n_valid)
        scale = float(med_lidar / med_da3)
        return scale, 0.0, int(n_valid)

    elif method == "lsq":
        # Least squares: lidar = scale * da3 + shift
        A = np.stack([da3_v, np.ones_like(da3_v)], axis=1)
        res = np.linalg.lstsq(A, lidar_v, rcond=None)[0]
        scale, shift = float(res[0]), float(res[1])
        return scale, shift, int(n_valid)

    else:
        raise ValueError(f"Método desconhecido: {method}")


def main():
    ap = argparse.ArgumentParser(
        description="Alinha cache DA3 com escala real do LiDAR",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("--cache_dir", type=Path, required=True,
                    help="Cache original do DA3 (npz com 'depth')")
    ap.add_argument("--rgb_dir", type=Path, required=True,
                    help="Pasta RGB (para match de stems)")
    ap.add_argument("--lidar_depth_dir", type=Path, required=True,
                    help="Pasta com depth LiDAR PNG uint16 (mm)")
    ap.add_argument("--output_cache_dir", type=Path, required=True,
                    help="Onde salvar o cache alinhado")
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--min_depth", type=float, default=0.3)
    ap.add_argument("--max_depth", type=float, default=80.0)
    ap.add_argument("--method", type=str, default="median",
                    choices=["median", "lsq"],
                    help="Estimador de scale por frame (default: median).\n"
                         "Medido neste dataset (AbsRel do teacher vs LiDAR):\n"
                         "  median  0,129 total | 0,070 em 2-4 m | 0,744 em 20-80 m\n"
                         "  lsq     0,319 total | 0,197 em 2-4 m | 0,361 em 20-80 m\n"
                         "O lsq compra o campo distante destruindo o próximo (piora 3x\n"
                         "em 2-4 m e 4x em 0,3-2 m). Num pomar, com a copa a 2-6 m, é\n"
                         "um mau negócio. Mantenha `median` a menos que a sua aplicação\n"
                         "viva no campo distante.")
    ap.add_argument("--scope", type=str, default="frame",
                    choices=["global", "frame"],
                    help="O que APLICAR ao cache:\n"
                         "  frame (default) — scale próprio de cada frame.\n"
                         "  global — um único scale (mediana dos scales de treino) para\n"
                         "    todos os frames; a escala por frame passa a ser tarefa da\n"
                         "    loss lidar_scale na Etapa 2, que precisa de peso > 0.\n"
                         "\n"
                         "O default era `global`, sob a hipótese de que o erro de escala\n"
                         "do DA3 fosse um viés fixo do domínio e que a variação entre\n"
                         "frames fosse ruído do estimador. MEDIDO NESTE DATASET, é o\n"
                         "contrário:\n"
                         "  - o estimador é quase perfeito: estimar a escala com as\n"
                         "    colunas pares vs ímpares do MESMO frame concorda em 0,77%\n"
                         "    (r=0,996), então o CV de 36,8% entre frames é real;\n"
                         "  - o lado instável é o DA3, não o LiDAR: em 80 frames\n"
                         "    consecutivos da mesma rua, a mediana do LiDAR salta 2,6%\n"
                         "    entre frames vizinhos e a do DA3 salta 7,6%, varrendo de\n"
                         "    5,0 a 25,0 m;\n"
                         "  - por frame o teacher fica 2x melhor: AbsRel 0,150 contra\n"
                         "    0,288 do global, e 3x melhor na faixa de 2-6 m, onde\n"
                         "    está a copa.\n"
                         "Se for rodar noutro domínio, refaça essa medição antes de\n"
                         "confiar no default — a resposta depende de quão estável o\n"
                         "teacher é naquelas imagens.")
    ap.add_argument("--workers", type=int, default=8,
                    help="Threads de I/O. As duas fases são limitadas por leitura no\n"
                         "NFS, não por CPU: serial rende ~0,56 GB/min e 8 threads\n"
                         "rendem ~2,6 GB/min. Satura em ~8. Use 1 para serial.")
    ap.add_argument("--dry_run", action="store_true",
                    help="Só mostra estatísticas, não salva")
    ap.add_argument("--clip_scale", type=float, nargs=2, default=[0.2, 5.0],
                    help="Range válido para scale (default: 0.2 5.0). "
                         "Frames fora desse range usam scale global.")
    ap.add_argument("--split_file", type=Path, default=None,
                    help="splits.json de `python -m agridepth.splits`.\n"
                         "O scale global de fallback passa a ser estimado APENAS com\n"
                         "frames de treino — senão estatísticas do LiDAR de teste\n"
                         "vazam para o alvo denso usado no treino.")
    args = ap.parse_args()

    # ── Coleta RGB paths e build lookups ──
    rgb_paths = list_images(args.rgb_dir)
    print(f"RGB images: {len(rgb_paths)}")

    train_stems = None
    if args.split_file is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from agridepth.splits import load_splits
        manifest = load_splits(args.split_file)
        train_stems = set(manifest.stems("train"))
        print(f"Split      : {args.split_file} (mode={manifest.mode}) — "
              f"scale global estimado com {len(train_stems)} frames de treino")
    else:
        print("[AVISO] sem --split_file: o scale global de fallback usa TODOS os "
              "frames,\n        incluindo os de teste. Pequeno vazamento de escala.")

    # LiDAR lookup por stem
    lidar_lookup = {}
    for p in args.lidar_depth_dir.rglob("*.png"):
        lidar_lookup[p.stem] = p
    print(f"LiDAR files: {len(lidar_lookup)}")

    # ── Fase 1: calcular scale por frame ──
    print(f"\n{'═'*60}")
    print(f"Fase 1: Calculando alignment por frame ({args.method})")
    print(f"{'═'*60}")

    scales = []
    shifts = []
    stats = {
        "total": 0,
        "matched": 0,
        "aligned": 0,
        "no_lidar": 0,
        "too_few_pixels": 0,
        "scale_outlier": 0,
    }

    # Uma função pura por frame, sem estado compartilhado: o `ex.map` preserva a
    # ordem de entrada, então a tabulação acontece depois, em série. Sem locks, e o
    # resultado independe de quantas threads rodaram.
    def scale_of(rgb_path: Path):
        """→ (rgb_path, cache_path, scale, shift, n_valid, status)"""
        cache_path = args.cache_dir / f"{sha1_of_path(rgb_path)}.npz"

        if not cache_path.exists():
            return rgb_path, cache_path, None, None, 0, "no_cache"

        if rgb_path.stem not in lidar_lookup:
            return rgb_path, cache_path, None, None, 0, "no_lidar"

        try:
            with np.load(cache_path) as z:
                da3_depth = z["depth"].astype(np.float32)
        except Exception as e:                                    # noqa: BLE001
            print(f"  [warn] Cache corrompido: {cache_path}: {e}")
            return rgb_path, cache_path, None, None, 0, "corrupt"

        if da3_depth.shape != (args.h, args.w):
            da3_depth = resize_bilinear(da3_depth, args.h, args.w)

        lidar_depth, lidar_mask = load_lidar_depth(
            lidar_lookup[rgb_path.stem], args.h, args.w,
            args.min_depth, args.max_depth,
        )
        scale, shift, n_valid = compute_alignment(
            da3_depth, lidar_depth, lidar_mask, method=args.method,
        )

        if scale is None:
            return rgb_path, cache_path, None, None, n_valid, "too_few"
        if scale < args.clip_scale[0] or scale > args.clip_scale[1]:
            return rgb_path, cache_path, None, None, n_valid, "outlier"
        return rgb_path, cache_path, scale, shift, n_valid, "ok"

    results = run_pool(scale_of, rgb_paths, args.workers, "Computing scales")

    per_frame_info = []  # (rgb_path, cache_path, scale, shift, n_valid)
    for rgb_path, cache_path, scale, shift, n_valid, status in results:
        stats["total"] += 1
        if status in ("no_lidar",):
            stats["no_lidar"] += 1
        if status not in ("no_cache", "no_lidar"):
            stats["matched"] += 1
        if status == "too_few":
            stats["too_few_pixels"] += 1
        elif status == "outlier":
            stats["scale_outlier"] += 1
        elif status == "ok":
            stats["aligned"] += 1
            # O scale por frame é sempre aplicado; só as ESTATÍSTICAS agregadas
            # (que viram o fallback global) ficam restritas ao treino.
            if train_stems is None or rgb_path.stem in train_stems:
                scales.append(scale)
                shifts.append(shift)
        per_frame_info.append((rgb_path, cache_path, scale, shift, n_valid))

    # ── Estatísticas ──
    print(f"\n{'─'*60}")
    print(f"Estatísticas de alinhamento:")
    print(f"  Total frames:      {stats['total']}")
    print(f"  Com LiDAR match:   {stats['matched']}")
    print(f"  Alinhados OK:      {stats['aligned']}")
    print(f"  Sem LiDAR:         {stats['no_lidar']}")
    print(f"  Poucos pixels:     {stats['too_few_pixels']}")
    print(f"  Scale outlier:     {stats['scale_outlier']}")

    if scales:
        scales_arr = np.array(scales)
        print(f"\n  Scale stats:")
        print(f"    mean   = {scales_arr.mean():.4f}")
        print(f"    median = {np.median(scales_arr):.4f}")
        print(f"    std    = {scales_arr.std():.4f}")
        print(f"    min    = {scales_arr.min():.4f}")
        print(f"    max    = {scales_arr.max():.4f}")
        print(f"    p5     = {np.percentile(scales_arr, 5):.4f}")
        print(f"    p95    = {np.percentile(scales_arr, 95):.4f}")

        med_scale = np.median(scales_arr)
        if med_scale > 1.0:
            print(f"\n  Interpretação: DA3 subestima depth em {(med_scale-1)*100:.1f}% vs LiDAR")
            print(f"    (DA3 prediz mais perto que o real)")
        else:
            print(f"\n  Interpretação: DA3 superestima depth em {(1-med_scale)*100:.1f}% vs LiDAR")
            print(f"    (DA3 prediz mais longe que o real)")

        global_scale = float(np.median(scales_arr))
    else:
        print("\n  [ERRO] Nenhum frame alinhado! Verifique os dados.")
        return

    if args.dry_run:
        print(f"\n  [dry_run] Nenhum arquivo salvo.")
        return

    # ── Fase 2: aplicar alignment e salvar ──
    print(f"\n{'═'*60}")
    print(f"Fase 2: Aplicando alignment e salvando")
    print(f"  Output: {args.output_cache_dir}")
    print(f"  Scope : {args.scope}")
    if args.scope == "global":
        print(f"  Scale único aplicado a todos os frames: {global_scale:.4f}")
    else:
        print(f"  Scale por frame; fallback global: {global_scale:.4f}")
    print(f"{'═'*60}")

    args.output_cache_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    fallback_used = 0

    def save_one(entry):
        """→ (salvou?, usou_fallback?)"""
        rgb_path, cache_path, scale, shift, _ = entry
        if not cache_path.exists():
            return False, False

        try:
            with np.load(cache_path) as z:
                da3_depth = z["depth"].astype(np.float32)
        except Exception:                                         # noqa: BLE001
            return False, False

        if da3_depth.shape != (args.h, args.w):
            da3_depth = resize_bilinear(da3_depth, args.h, args.w)

        used_fallback = False
        if args.scope == "global":
            aligned = da3_depth * global_scale
        elif scale is not None:
            aligned = da3_depth * scale
            if shift and args.method == "lsq":
                aligned = aligned + shift
        else:
            # Fallback: frames sem alinhamento próprio usam o scale global
            aligned = da3_depth * global_scale
            used_fallback = True

        aligned = np.clip(aligned, 0.0, args.max_depth * 1.5)

        # Mesmo hash da origem, para o dataset encontrar pela mesma chave
        out_path = args.output_cache_dir / f"{sha1_of_path(rgb_path)}.npz"
        atomic_save_npz(out_path, depth=aligned.astype(np.float32))
        return True, used_fallback

    for did_save, did_fallback in run_pool(save_one, per_frame_info,
                                           args.workers, "Saving aligned"):
        saved += int(did_save)
        fallback_used += int(did_fallback)

    # Salva metadata
    meta = {
        "source_cache": str(args.cache_dir),
        "lidar_depth_dir": str(args.lidar_depth_dir),
        "method": args.method,
        "scope": args.scope,
        "split_file": str(args.split_file) if args.split_file else None,
        "global_scale": global_scale,
        "n_aligned": stats["aligned"],
        "n_fallback": fallback_used,
        "n_total": saved,
        "h": args.h, "w": args.w,
        "scale_stats": {
            "mean": float(np.mean(scales)),
            "median": float(np.median(scales)),
            "std": float(np.std(scales)),
            "min": float(np.min(scales)),
            "max": float(np.max(scales)),
        }
    }
    (args.output_cache_dir / "alignment_meta.json").write_text(
        json.dumps(meta, indent=2))

    print(f"\n  ✅ Cache alinhado salvo:")
    print(f"     Total salvo:    {saved}")
    print(f"     Com scale/frame: {saved - fallback_used}")
    print(f"     Com scale global: {fallback_used}")
    print(f"     Global scale:   {global_scale:.4f}")
    print(f"     Output:         {args.output_cache_dir}")
    print(f"\n  Próximo passo — treinar com cache alinhado:")
    print(f"  torchrun --nproc_per_node=2 stage2_lidar_finetune/train_stage2.py train \\")
    print(f"    --rgb_dir {args.rgb_dir} \\")
    print(f"    --cache_dir {args.output_cache_dir} \\")
    print(f"    --lidar_depth_dir {args.lidar_depth_dir} \\")
    print(f"    --out_dir runs/stage2 \\")
    print(f"    --h {args.h} --w {args.w} \\")
    print(f"    --epochs 10 --batch 8 --fp16 --freeze_bn \\")
    print(f"    --w_lidar 1.0 --w_lidar_grad 0.1 --w_lidar_scale 0.5 \\")
    print(f"    --min_depth {args.min_depth} --max_depth {args.max_depth}")


if __name__ == "__main__":
    main()
