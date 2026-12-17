#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Etapa 1 — Destilação geométrica densa (DA3 Metric Large → MobileNetV3-Large).

Transfere a geometria densa do teacher (335M params) para o student (5.66M) em
640x480. Sem LiDAR: aqui só interessa a estrutura, a escala métrica é calibrada
na Etapa 2.

A arquitetura, as losses e o loop de treino vivem em `agridepth/` — este arquivo
é só a CLI da etapa.

Uso:
  # 0. Gerar os splits (UMA VEZ, antes de qualquer treino)
  python -m agridepth.splits \
      --rgb_dir /dados/citrus_lidar_dataset/rgb \
      --out     /dados/citrus_lidar_dataset/splits.json \
      --mode temporal --ratios 0.7 0.15 0.15 --gap 30

  # 1a. Cache do teacher
  torchrun --nproc_per_node=2 train_stage1.py cache-teacher \
      --rgb_dir   /dados/citrus_lidar_dataset/rgb \
      --cache_dir /dados/da3_cache_720p \
      --h 720 --w 1280 \
      --teacher_variant large_metric --teacher_batch 8

  # 1b. Treinar o student
  torchrun --nproc_per_node=2 train_stage1.py train \
      --rgb_dir    /dados/citrus_lidar_dataset/rgb \
      --cache_dir  /dados/da3_cache_720p \
      --split_file /dados/citrus_lidar_dataset/splits.json \
      --out_dir    /dados/checkpoints_stage1 \
      --h 480 --w 640 --epochs 100 --batch 16 --lr 3e-4 \
      --fp16 --freeze_bn --encoder_freeze_epochs 10 \
      --w_log_l1 1.0 --w_silog 3.5 --w_grad 0.35
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agridepth.teacher import cache_teacher_ddp
from agridepth.trainer import TrainConfig, train_ddp


def build_argparser():
    p = argparse.ArgumentParser(
        description="AgriDepth Etapa 1 — destilação geométrica densa",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # formatter_class NÃO é herdado por subparsers — sem repassar,
    # o --help do `train` não mostra nenhum default.
    fmt = argparse.ArgumentDefaultsHelpFormatter
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("cache-teacher", formatter_class=fmt, help="Gera o cache de predições do DA3")
    pc.add_argument("--rgb_dir", type=Path, required=True)
    pc.add_argument("--cache_dir", type=Path, required=True)
    pc.add_argument("--h", type=int, default=480)
    pc.add_argument("--w", type=int, default=640)
    pc.add_argument("--teacher_variant", type=str, default="large_metric")
    pc.add_argument("--teacher_batch", type=int, default=16)

    pt = sub.add_parser("train", formatter_class=fmt, help="Treina o student")
    pt.add_argument("--rgb_dir", type=Path, required=True)
    pt.add_argument("--cache_dir", type=Path, required=True)
    pt.add_argument("--out_dir", type=Path, required=True)
    pt.add_argument("--split_file", type=Path, default=None,
                    help="splits.json de `python -m agridepth.splits`. "
                         "Sem ele não há validação e o treino usa todos os frames.")
    pt.add_argument("--sky_mask_dir", type=Path, default=None,
                    help="Máscaras de céu em PNG uint8 (255 = céu), match por stem.\n"
                         "Os pixels marcados saem da supervisão do teacher. Sem isto o\n"
                         "céu é supervisionado a peso total: o DA3 lhe atribui um platô\n"
                         "de valor constante sobre 25%% de cada imagem, com mediana de\n"
                         "31,8 m — dentro da faixa de cena real, de modo que --max_depth\n"
                         "não serve para separá-los (o padrão de 80 m captura só 1,45%%\n"
                         "dos pixels de céu neste dataset).")
    pt.add_argument("--h", type=int, default=480)
    pt.add_argument("--w", type=int, default=640)
    pt.add_argument("--epochs", type=int, default=100)
    pt.add_argument("--batch", type=int, default=16)
    pt.add_argument("--val_batch", type=int, default=0, help="0 = igual a --batch")
    pt.add_argument("--val_every", type=int, default=1)
    pt.add_argument("--best_by", type=str, default="val_loss",
                    help="Métrica de seleção do best.pt (Etapa 1 não tem GT LiDAR).")
    pt.add_argument("--lr", type=float, default=3e-4)
    pt.add_argument("--weight_decay", type=float, default=1e-2)
    pt.add_argument("--num_workers", type=int, default=8)
    pt.add_argument("--fp16", action="store_true")
    pt.add_argument("--log_every", type=int, default=50)
    pt.add_argument("--warmup_steps", type=int, default=500)
    pt.add_argument("--ema_decay", type=float, default=0.999)
    pt.add_argument("--grad_clip", type=float, default=1.0)
    pt.add_argument("--freeze_bn", action="store_true",
                    help="Congela BatchNorm do encoder (RECOMENDADO).")
    pt.add_argument("--encoder_freeze_epochs", type=int, default=10,
                    help="Congela o encoder por N épocas. 0 = nunca congelar.")
    pt.add_argument("--rewarmup_steps", type=int, default=500,
                    help="Rampa de LR aplicada ao descongelar o encoder. Sem ela o\n"
                         "encoder salta de LR zero para o LR cheio do cosseno num\n"
                         "step só e o treino diverge para NaN. 0 desativa.")
    pt.add_argument("--encoder", type=str, default="mobilenetv3_large_100")
    pt.add_argument("--vis_every", type=int, default=1)
    pt.add_argument("--vis_num", type=int, default=4)
    pt.add_argument("--seed", type=int, default=1337)
    pt.add_argument("--resume", type=Path, default=None)
    pt.add_argument("--min_depth", type=float, default=0.3,
                    help="Limite inferior da máscara de supervisão do teacher.")
    pt.add_argument("--max_depth", type=float, default=80.0,
                    help="Limite SUPERIOR da máscara do teacher. O DA3 não emite NaN "
                         "no céu, emite valor grande e finito; sem esse corte o céu era "
                         "supervisionado como geometria real e depois excluído da avaliação.")

    pt.add_argument("--w_log_l1", type=float, default=1.0)
    pt.add_argument("--w_silog", type=float, default=3.5,
                    help="Peso REAL do SILog. Era 0.35 com um x10 embutido na função: "
                         "mesma loss, número honesto.")
    pt.add_argument("--logl1_w_full", type=float, default=1.0,
                    help="Peso da resolucao cheia no logL1 multiescala; o resto\n"
                         "vai para a meia resolucao. 1.0 (default) = uma escala\n"
                         "so. Os checkpoints reportados usaram 0.7.")
    pt.add_argument("--w_grad", type=float, default=0.35)
    pt.add_argument("--w_sky_floor", type=float, default=0.1,
                    help="Piso unilateral de profundidade no ceu. So age com\n"
                         "--sky_mask_dir: a mascara tira o ceu da supervisao, e sem\n"
                         "gradiente a regiao colapsa (medido: 3,12 m, TRES VEZES mais\n"
                         "perto que a cena, quando a verdade e infinito). Isso nao\n"
                         "aparece em metrica nenhuma -- o LiDAR nao retorna ceu -- mas\n"
                         "vira uma parede fantasma no mapa. O termo zera assim que o\n"
                         "ceu passa de --sky_floor_m, entao custa quase nada. 0 desativa.")
    pt.add_argument("--sky_floor_m", type=float, default=30.0,
                    help="Piso em metros. Acima da cena real (p95 do teacher fora do\n"
                         "ceu e 8,0 m aqui) e dentro do dominio do teacher.")
    pt.add_argument("--lidar_balance", type=float, default=0.0,
                    help="Pondera a loss de LiDAR pela densidade da faixa de\n"
                         "profundidade. 0 = uniforme (comportamento antigo);\n"
                         "1 = equaliza as faixas.\n"
                         "Motivo: 73%% dos pontos ficam abaixo de 6 m, entao o campo\n"
                         "proximo domina o gradiente ~10x e o modelo otimiza onde ja\n"
                         "acerta. Medido no stage2_base: o vies vai de 1,17x (preve\n"
                         "longe demais a 0,3-2 m) a 0,49x (perto demais acima de 20 m)\n"
                         "-- compressao herdada do teacher. Os pontos distantes tem a\n"
                         "informacao para corrigir, mas nao tem peso.")
    pt.add_argument("--teacher_max_depth", type=float, default=0.0,
                    help="Teto PROPRIO da mascara do teacher, em metros. 0 = usa\n"
                         "--max_depth. Existe porque --max_depth e compartilhado com o\n"
                         "carregamento do LiDAR: baixa-lo descartaria pontos de GT\n"
                         "validos junto. No cache alinhado o teacher erra 40%% a\n"
                         "10-20 m e 74%% acima de 20 m, e o ceu cai em 6-18 m -- um\n"
                         "teto de ~8 m corta os dois sem tocar no LiDAR.")
    pt.add_argument("--aug_photo", type=float, default=0.0,
                    help="Amplitude do jitter fotometrico: 0.3 = +-30%% em brilho,\n"
                         "contraste e saturacao. 0 desativa.\n"
                         "\n"
                         "ATENCAO: ate esta versao NAO HAVIA jitter nenhum no treino.\n"
                         "O augment_rgb_pil so era chamado para a vista de\n"
                         "consistencia do termo `cons`, que esta zerado por default --\n"
                         "a imagem que o modelo via passava so pelo flip horizontal.\n"
                         "O dataset cobre 5h de variacao de angulo solar (14h27 as\n"
                         "19h22) e o gap val/treino medido e de 2,85x.")
    pt.add_argument("--aug_erase", type=float, default=0.0,
                    help="Probabilidade de apagar um retangulo do RGB, com o ALVO\n"
                         "intacto. Forca inferencia por contexto em vez de decorar\n"
                         "textura local. Seguro para profundidade: nao mexe na\n"
                         "geometria do alvo. Sugestao: 0.25.")
    pt.add_argument("--grad_scales", type=int, default=4,
                    help="Níveis do gradient matching multi-escala. 1 = comportamento antigo.")
    pt.add_argument("--w_smooth", type=float, default=0.0,
                    help="Suavidade guiada por bordas. Zerada: preenche buracos de\n"
                         "supervisão e o teacher é denso. Mantida para ablação.")
    pt.add_argument("--w_cons", type=float, default=0.0,
                    help="Consistência fotométrica. Zerada: custa ~33%% de compute\n"
                         "(um forward extra por step) por uma invariância que o flip\n"
                         "da augmentation já fornece. Mantida para ablação.")
    return p


def main():
    args = build_argparser().parse_args()

    if args.cmd == "cache-teacher":
        cache_teacher_ddp(args.rgb_dir, args.cache_dir, args.h, args.w,
                          args.teacher_variant, args.teacher_batch)
        return

    cfg = TrainConfig(
        stage="stage1",
        rgb_dir=args.rgb_dir, cache_dir=args.cache_dir, out_dir=args.out_dir,
        split_file=args.split_file, sky_mask_dir=args.sky_mask_dir,
        h=args.h, w=args.w, epochs=args.epochs, batch=args.batch, lr=args.lr,
        val_batch=args.val_batch, val_every=args.val_every, best_by=args.best_by,
        weight_decay=args.weight_decay, num_workers=args.num_workers, fp16=args.fp16,
        log_every=args.log_every, warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay, grad_clip=args.grad_clip,
        freeze_bn=args.freeze_bn, encoder_freeze_epochs=args.encoder_freeze_epochs,
        rewarmup_steps=args.rewarmup_steps,
        encoder_name=args.encoder, pretrained_encoder=True,
        vis_every=args.vis_every, vis_num=args.vis_num, seed=args.seed,
        resume=args.resume,
        min_depth=args.min_depth, max_depth=args.max_depth,
        w_log_l1=args.w_log_l1, w_silog=args.w_silog, w_grad=args.w_grad,
        logl1_w_full=args.logl1_w_full,
        grad_scales=args.grad_scales,
        w_smooth=args.w_smooth, w_cons=args.w_cons,
        w_sky_floor=args.w_sky_floor, sky_floor_m=args.sky_floor_m,
        lidar_balance=args.lidar_balance,
        aug_photo=args.aug_photo, aug_erase=args.aug_erase,
        teacher_max_depth=args.teacher_max_depth,
        w_lidar=0.0, w_lidar_grad=0.0, w_lidar_scale=0.0,
    )
    train_ddp(cfg)


if __name__ == "__main__":
    main()
