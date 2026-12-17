#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Etapa 2 — Refinamento métrico com LiDAR esparso.

Combina dois sinais de supervisão:
  1. Teacher DA3 alinhado (denso, ~100% dos pixels)   → estrutura e detalhe
  2. LiDAR projetado      (esparso, ~2-5% dos pixels) → escala métrica real

Retoma do best.pt da Etapa 1 e roda em 1280x720 com LR baixo. As losses do
teacher preservam a geometria enquanto as três losses LiDAR ancoram a escala.
As losses LiDAR são calculadas só em resolução plena: reduzir a resolução
destrói os pixels esparsos.

  ATENÇÃO METODOLÓGICA
  O LiDAR usado aqui como supervisão é o MESMO sinal usado como GT na avaliação.
  Sem `--split_file` os frames de teste entram no treino e `align=none` deixa de
  medir generalização. O split é obrigatório para reportar resultados.

A arquitetura, as losses e o loop de treino vivem em `agridepth/` — este arquivo
é só a CLI da etapa.

Uso:
  torchrun --nproc_per_node=2 train_stage2.py train \
      --rgb_dir         /dados/citrus_lidar_dataset/rgb \
      --cache_dir       /dados/da3_cache_720p_aligned \
      --lidar_depth_dir /dados/citrus_lidar_dataset/depth_lidar \
      --lidar_mask_dir  /dados/citrus_lidar_dataset/mask_valid_lidar \
      --split_file      /dados/citrus_lidar_dataset/splits.json \
      --out_dir         /dados/checkpoints_stage2 \
      --h 720 --w 1280 --epochs 10 --batch 8 --lr 3e-5 \
      --fp16 --freeze_bn --encoder_freeze_epochs 0 \
      --resume /dados/checkpoints_stage1/best.pt \
      --best_by val_AbsRel \
      --w_log_l1 1.0 --w_grad 0.35 \
      --w_lidar 1.0 --w_lidar_scale 0.5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agridepth.teacher import cache_teacher_ddp
from agridepth.trainer import TrainConfig, train_ddp


def build_argparser():
    p = argparse.ArgumentParser(
        description="AgriDepth Etapa 2 — refinamento métrico com LiDAR",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # formatter_class NÃO é herdado por subparsers — sem repassar,
    # o --help do `train` não mostra nenhum default.
    fmt = argparse.ArgumentDefaultsHelpFormatter
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("cache-teacher", formatter_class=fmt, help="Gera o cache de predições do DA3")
    pc.add_argument("--rgb_dir", type=Path, required=True)
    pc.add_argument("--cache_dir", type=Path, required=True)
    pc.add_argument("--h", type=int, default=720)
    pc.add_argument("--w", type=int, default=1280)
    pc.add_argument("--teacher_variant", type=str, default="large_metric")
    pc.add_argument("--teacher_batch", type=int, default=8)

    pt = sub.add_parser("train", formatter_class=fmt, help="Refina o student com âncora LiDAR")
    pt.add_argument("--rgb_dir", type=Path, required=True)
    pt.add_argument("--cache_dir", type=Path, required=True)
    pt.add_argument("--out_dir", type=Path, required=True)

    pt.add_argument("--lidar_depth_dir", type=Path, default=None,
                    help="Depth LiDAR em PNG uint16 mm (create_dataset.py -> depth_lidar/). "
                         "Match por stem com rgb_dir.")
    pt.add_argument("--lidar_mask_dir", type=Path, default=None,
                    help="Máscara de validade (create_dataset.py -> mask_valid_lidar/). "
                         "Se omitida, a validade vem só da faixa [min_depth, max_depth].")
    pt.add_argument("--sky_mask_dir", type=Path, default=None,
                    help="Máscaras de céu em PNG uint8 (255 = céu), match por stem.\n"
                         "Os pixels marcados saem da supervisão do TEACHER (as losses\n"
                         "LiDAR não são afetadas — o LiDAR já não retorna céu). Use a\n"
                         "mesma pasta da Etapa 1.")
    pt.add_argument("--split_file", type=Path, default=None,
                    help="splits.json de `python -m agridepth.splits`. OBRIGATÓRIO para "
                         "reportar resultados: o LiDAR de treino é o mesmo GT da avaliação.")
    pt.add_argument("--min_depth", type=float, default=0.3)
    pt.add_argument("--max_depth", type=float, default=80.0)

    pt.add_argument("--h", type=int, default=720)
    pt.add_argument("--w", type=int, default=1280)
    pt.add_argument("--epochs", type=int, default=10)
    pt.add_argument("--batch", type=int, default=8)
    pt.add_argument("--val_batch", type=int, default=0, help="0 = igual a --batch")
    pt.add_argument("--val_every", type=int, default=1)
    pt.add_argument("--lr", type=float, default=3e-5)
    pt.add_argument("--weight_decay", type=float, default=1e-2)
    pt.add_argument("--num_workers", type=int, default=8)
    pt.add_argument("--fp16", action="store_true")
    pt.add_argument("--log_every", type=int, default=50)
    pt.add_argument("--warmup_steps", type=int, default=200)
    pt.add_argument("--ema_decay", type=float, default=0.999)
    pt.add_argument("--grad_clip", type=float, default=1.0)

    pt.add_argument("--freeze_bn", action="store_true")
    pt.add_argument("--encoder_freeze_epochs", type=int, default=0)
    pt.add_argument("--encoder", type=str, default="mobilenetv3_large_100",
                    help="Deve ser IGUAL ao encoder do checkpoint de --resume.")

    pt.add_argument("--vis_every", type=int, default=1)
    pt.add_argument("--vis_num", type=int, default=4)
    pt.add_argument("--seed", type=int, default=1337)

    pt.add_argument("--w_log_l1", type=float, default=1.0)
    pt.add_argument("--w_silog", type=float, default=0.0)
    pt.add_argument("--w_grad", type=float, default=0.35)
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
                    help="Zerada: o teacher é denso, não há buraco para preencher.")
    pt.add_argument("--w_cons", type=float, default=0.0)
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
    pt.add_argument("--w_lidar", type=float, default=1.0,
                    help="Peso da LiDAR anchor loss (Huber em log-space). 0 desativa.")
    pt.add_argument("--w_lidar_grad", type=float, default=0.0,
                    help="Zerado: a máscara LiDAR é feita de scanlines horizontais,\n"
                         "então NENHUM par de pixels verticalmente adjacente é válido e\n"
                         "metade do termo é identicamente zero. Mantido para ablação.")
    pt.add_argument("--w_lidar_scale", type=float, default=0.5,
                    help="Peso da penalidade de bias global de escala (média em log-space).")

    pt.add_argument("--best_by", type=str, default="val_AbsRel",
                    help="Métrica de seleção: val_AbsRel | val_RMSE | val_delta1 |\n"
                         "val_loss | val_lidar\n"
                         "\n"
                         "NAO use val_loss nesta etapa. Medido no run stage2_base:\n"
                         "  70,6%% do val_loss e fidelidade ao TEACHER (logL1+grad),\n"
                         "  so 29,3%% e concordancia com o LiDAR — e o teacher alinhado\n"
                         "  erra 40-74%% alem de 10 m. Minimizar val_loss otimiza o alvo\n"
                         "  errado: ele escolheria a epoca 6 (AbsRel 0,1778) em vez da\n"
                         "  epoca 1 (0,1705), custando +4,2%%. E e quase cego — varia 1,8%%\n"
                         "  entre as epocas 2 e 10 enquanto o AbsRel varia 8%%.")
    pt.add_argument("--best_by_lidar", action="store_true",
                    help="[legado] equivale a --best_by val_lidar. Prefira uma métrica "
                         "de profundidade (val_AbsRel) à loss de treino.")

    pt.add_argument("--resume", type=Path, default=None,
                    help="best.pt da Etapa 1. Carrega pesos do modelo e shadow do EMA; "
                         "optimizer e schedule recomeçam do zero.")
    return p


def main():
    args = build_argparser().parse_args()

    if args.cmd == "cache-teacher":
        cache_teacher_ddp(args.rgb_dir, args.cache_dir, args.h, args.w,
                          args.teacher_variant, args.teacher_batch)
        return

    best_by = "val_lidar" if args.best_by_lidar else args.best_by

    cfg = TrainConfig(
        stage="stage2",
        rgb_dir=args.rgb_dir, cache_dir=args.cache_dir, out_dir=args.out_dir,
        lidar_depth_dir=args.lidar_depth_dir, lidar_mask_dir=args.lidar_mask_dir,
        sky_mask_dir=args.sky_mask_dir,
        split_file=args.split_file, resume=args.resume,
        h=args.h, w=args.w, epochs=args.epochs, batch=args.batch, lr=args.lr,
        val_batch=args.val_batch, val_every=args.val_every, best_by=best_by,
        weight_decay=args.weight_decay, num_workers=args.num_workers, fp16=args.fp16,
        log_every=args.log_every, warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay, grad_clip=args.grad_clip,
        freeze_bn=args.freeze_bn, encoder_freeze_epochs=args.encoder_freeze_epochs,
        encoder_name=args.encoder,
        # Os pesos vêm do --resume da Etapa 1; baixar os do ImageNet seria
        # trabalho jogado fora (e sobrescrito logo em seguida).
        pretrained_encoder=(args.resume is None),
        vis_every=args.vis_every, vis_num=args.vis_num, seed=args.seed,
        min_depth=args.min_depth, max_depth=args.max_depth,
        w_log_l1=args.w_log_l1, w_silog=args.w_silog, w_grad=args.w_grad,
        grad_scales=args.grad_scales,
        w_smooth=args.w_smooth, w_cons=args.w_cons,
        w_sky_floor=args.w_sky_floor, sky_floor_m=args.sky_floor_m,
        lidar_balance=args.lidar_balance,
        aug_photo=args.aug_photo, aug_erase=args.aug_erase,
        teacher_max_depth=args.teacher_max_depth,
        w_lidar=args.w_lidar, w_lidar_grad=args.w_lidar_grad,
        w_lidar_scale=args.w_lidar_scale,
    )
    train_ddp(cfg)


if __name__ == "__main__":
    main()
