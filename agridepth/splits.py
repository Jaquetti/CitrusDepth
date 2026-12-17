#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Split train/val/test sem vazamento temporal.

Problema que isto resolve
─────────────────────────
Os frames vêm de bags ROS a ~10-30 Hz. Frames vizinhos são quase idênticos, então
um split aleatório por frame coloca cópias praticamente iguais em treino e teste:
a métrica de teste vira métrica de treino. Pior, no AgriDepth o LiDAR usado como
GT de avaliação é o MESMO sinal usado como supervisão na Etapa 2 (direto na
lidar_anchor_loss, e indireto no cache do teacher realinhado por frame). Sem
split, `align=none` mede "modelo calibrado nestes frames vs modelos zero-shot".

Modos
─────
  temporal (default) : dentro de cada sequência, blocos CONTÍGUOS
                       [train | gap | val | gap | test], com `gap` frames
                       descartados nas fronteiras. Funciona mesmo com 1 bag só.
  group              : sequências (bags) inteiras vão para um split só. É o mais
                       rigoroso; exige >= 3 sequências.
  random             : split aleatório por frame. NÃO USE para reportar
                       resultados — existe para a ablação que mede o quanto o
                       vazamento infla as métricas.

Nome de arquivo esperado: `{bag_stem}_frame_{NNNNNN}.png` (create_dataset.py).
Formatos fora desse padrão caem num fallback razoável (ver `sequence_key`).

Uso:
  python -m agridepth.splits \
      --rgb_dir /dados/citrus_lidar_dataset/rgb \
      --out     /dados/citrus_lidar_dataset/splits.json \
      --mode temporal --ratios 0.7 0.15 0.15 --gap 30
"""

import argparse
import json
import random
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

_FRAME_RE = re.compile(r"^(?P<seq>.*?)[_-]?frame[_-](?P<idx>\d+)$", re.IGNORECASE)
_TRAILING_NUM_RE = re.compile(r"^(?P<seq>.*?)[_-](?P<idx>\d+)$")

SPLIT_NAMES = ("train", "val", "test")


def sequence_key(stem: str) -> Tuple[str, int]:
    """
    Extrai (sequência, índice do frame) do stem do arquivo.

    'base_2023-07-18_frame_000123' -> ('base_2023-07-18', 123)
    'seq01_000042'                 -> ('seq01', 42)
    'foto_qualquer'                -> ('foto_qualquer', 0)
    """
    m = _FRAME_RE.match(stem)
    if m:
        return m.group("seq").rstrip("_-"), int(m.group("idx"))
    m = _TRAILING_NUM_RE.match(stem)
    if m:
        return m.group("seq").rstrip("_-"), int(m.group("idx"))
    return stem, 0


def list_stems(rgb_dir: Path) -> List[str]:
    stems = [p.stem for p in rgb_dir.rglob("*")
             if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not stems:
        raise RuntimeError(f"Nenhuma imagem em {rgb_dir}")
    return sorted(set(stems))


def group_by_sequence(stems: Sequence[str]) -> Dict[str, List[str]]:
    groups: Dict[str, List[Tuple[int, str]]] = {}
    for s in stems:
        seq, idx = sequence_key(s)
        groups.setdefault(seq, []).append((idx, s))
    return {seq: [s for _, s in sorted(items)] for seq, items in sorted(groups.items())}


@dataclass
class SplitManifest:
    mode: str
    ratios: List[float]
    gap: int
    seed: int
    rgb_dir: str
    sequences: List[str]
    counts: Dict[str, int]
    splits: Dict[str, List[str]]

    def stems(self, split: str) -> List[str]:
        if split not in self.splits:
            raise KeyError(f"split {split!r} inexistente; disponíveis: {list(self.splits)}")
        return self.splits[split]

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def load_splits(path: Path) -> SplitManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return SplitManifest(**data)


def filter_paths_by_split(paths: Sequence[Path], manifest: SplitManifest,
                          split: str) -> List[Path]:
    """Filtra uma lista de caminhos de imagem pelos stems do split pedido."""
    wanted = set(manifest.stems(split))
    out = [p for p in paths if p.stem in wanted]
    if not out:
        raise RuntimeError(
            f"Split {split!r} não casou com nenhuma imagem. "
            f"O manifesto tem {len(wanted)} stems (ex: {sorted(wanted)[:3]}); "
            f"a pasta tem {len(paths)} imagens (ex: {[p.stem for p in paths[:3]]})."
        )
    return out


# ══════════════════════════════════════════════════════════
# Construção dos splits
# ══════════════════════════════════════════════════════════
def _temporal_blocks(items: List[str], ratios: Sequence[float], gap: int
                     ) -> Dict[str, List[str]]:
    """
    Blocos contíguos [train | gap | val | gap | test] dentro de uma sequência.
    Os `gap` frames em cada fronteira são DESCARTADOS: são os vizinhos temporais
    que, se ficassem, apareceriam quase idênticos dos dois lados do split.
    """
    n = len(items)
    out = {k: [] for k in SPLIT_NAMES}
    if n == 0:
        return out

    # Com poucos frames, um gap grande consumiria a sequência inteira.
    eff_gap = min(gap, max(0, (n - len(SPLIT_NAMES)) // 2))

    usable = n - 2 * eff_gap
    if usable < len(SPLIT_NAMES):
        out["train"] = list(items)  # sequência curta demais para dividir
        return out

    n_train = int(round(usable * ratios[0]))
    n_val = int(round(usable * ratios[1]))
    n_train = max(1, min(n_train, usable - 2))
    n_val = max(1, min(n_val, usable - n_train - 1))

    a = n_train
    b = a + eff_gap
    c = b + n_val
    d = c + eff_gap

    out["train"] = items[:a]
    out["val"] = items[b:c]
    out["test"] = items[d:]
    return out


def _group_holdout(groups: Dict[str, List[str]], ratios: Sequence[float],
                   seed: int) -> Dict[str, List[str]]:
    """
    Holdout de sequências inteiras. Um ratio 0.0 deixa aquele split vazio em vez
    de receber uma sequência à força — é o caso de quem tem um conjunto de teste
    externo e só quer train/val aqui (`--ratios 0.85 0.15 0`).
    """
    seqs = sorted(groups.keys())
    wanted = [k for k, r in zip(SPLIT_NAMES, ratios) if r > 0]
    if len(seqs) < len(wanted):
        raise RuntimeError(
            f"mode='group' com ratios {list(ratios)} exige >= {len(wanted)} sequências "
            f"({'/'.join(wanted)}), encontrei {len(seqs)}: {seqs}. Use --mode temporal."
        )
    rng = random.Random(seed)
    shuffled = seqs[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, int(round(n * ratios[0]))) if ratios[0] > 0 else 0
    n_val = max(1, int(round(n * ratios[1]))) if ratios[1] > 0 else 0

    if ratios[2] > 0:
        # Sobra pelo menos uma sequência para o teste, encolhendo o treino se preciso.
        if n_train + n_val >= n:
            n_val = min(n_val, max(1, n - 2))
            n_train = max(1, n - n_val - 1)
    else:
        # Sem teste pedido: as sequências restantes ficam no treino.
        n_train = n - n_val

    assign = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }
    return {k: sorted(s for seq in v for s in groups[seq]) for k, v in assign.items()}


def _random_split(stems: Sequence[str], ratios: Sequence[float], seed: int
                  ) -> Dict[str, List[str]]:
    rng = random.Random(seed)
    shuffled = list(stems)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train:n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val:]),
    }


def make_splits(stems: Sequence[str],
                mode: str = "temporal",
                ratios: Sequence[float] = (0.7, 0.15, 0.15),
                gap: int = 30,
                seed: int = 42,
                rgb_dir: str = "") -> SplitManifest:
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios deve somar 1.0, recebi {ratios} (soma={sum(ratios)})")
    if mode not in ("temporal", "group", "random"):
        raise ValueError(f"mode desconhecido: {mode}")

    groups = group_by_sequence(stems)

    if mode == "temporal":
        splits = {k: [] for k in SPLIT_NAMES}
        for seq, items in groups.items():
            per_seq = _temporal_blocks(items, ratios, gap)
            for k in SPLIT_NAMES:
                splits[k].extend(per_seq[k])
        splits = {k: sorted(v) for k, v in splits.items()}
    elif mode == "group":
        splits = _group_holdout(groups, ratios, seed)
    else:
        splits = _random_split(stems, ratios, seed)

    # Garantia dura: nenhum stem em dois splits.
    seen = set()
    for k in SPLIT_NAMES:
        dup = seen & set(splits[k])
        if dup:
            raise AssertionError(f"stems em mais de um split: {sorted(dup)[:5]}")
        seen |= set(splits[k])

    return SplitManifest(
        mode=mode,
        ratios=list(ratios),
        gap=gap,
        seed=seed,
        rgb_dir=str(rgb_dir),
        sequences=sorted(groups.keys()),
        counts={k: len(splits[k]) for k in SPLIT_NAMES},
        splits=splits,
    )


# ══════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Gera splits train/val/test sem vazamento temporal")
    ap.add_argument("--rgb_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", type=str, default="temporal",
                    choices=["temporal", "group", "random"])
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15],
                    metavar=("TRAIN", "VAL", "TEST"),
                    help="Devem somar 1.0. Em mode=group, um ratio 0 deixa o split "
                         "vazio — use '0.85 0.15 0' quando o teste vem de outro dataset.")
    ap.add_argument("--gap", type=int, default=30,
                    help="Frames descartados em cada fronteira (mode=temporal). "
                         "Regra prática: >= 1 segundo de captura.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    stems = list_stems(args.rgb_dir)
    manifest = make_splits(stems, mode=args.mode, ratios=args.ratios,
                           gap=args.gap, seed=args.seed, rgb_dir=str(args.rgb_dir))
    manifest.save(args.out)

    total = sum(manifest.counts.values())
    print(f"\n  Modo        : {manifest.mode}")
    print(f"  Sequências  : {len(manifest.sequences)} -> {manifest.sequences}")
    print(f"  Frames      : {len(stems)} (usados: {total}, descartados no gap: {len(stems) - total})")
    for k in SPLIT_NAMES:
        c = manifest.counts[k]
        pct = 100.0 * c / max(1, total)
        print(f"    {k:<6}: {c:>6}  ({pct:5.1f}%)")
    print(f"\n  Salvo em: {args.out}")

    if manifest.mode == "random":
        print("\n  [AVISO] mode=random vaza frames vizinhos entre splits. "
              "Não reporte estes números como resultado principal.")


if __name__ == "__main__":
    main()
