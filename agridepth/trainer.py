#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Loop de treino do AgriDepth — compartilhado pelas duas etapas.

Etapa 1 = sem LiDAR, encoder congelado nas primeiras épocas, LR alto.
Etapa 2 = com LiDAR, retomando da Etapa 1, LR baixo.
São o mesmo loop com pesos e flags diferentes.
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler

from .data import DepthDataset, list_images
from .ema import EMA
from .losses import compute_losses, safe_log_depth, teacher_valid_mask
from .model import (build_model, count_parameters, load_student_weights,
                    merge_ema_into_state)
from .splits import filter_paths_by_split, load_splits
from .train_utils import (append_csv_row, ddp_all_reduce_sum, ddp_barrier, ddp_init,
                          ensure_dir, freeze_batchnorm_, initial_best, is_better,
                          is_main, plot_curves, set_requires_grad_, validate,
                          WarmupCosine)
from .viz import save_vis_batch

LOSS_TERMS = ["logL1", "silog", "grad", "smooth", "cons", "sky_floor",
              "lidar", "lidar_grad", "lidar_scale"]


@dataclass
class TrainConfig:
    rgb_dir: Path
    cache_dir: Path
    out_dir: Path
    h: int
    w: int
    epochs: int
    batch: int
    lr: float

    split_file: Optional[Path] = None
    lidar_depth_dir: Optional[Path] = None
    lidar_mask_dir: Optional[Path] = None
    sky_mask_dir: Optional[Path] = None
    resume: Optional[Path] = None

    weight_decay: float = 1e-2
    num_workers: int = 8
    fp16: bool = False
    log_every: int = 50
    warmup_steps: int = 500
    ema_decay: float = 0.999
    grad_clip: float = 1.0

    freeze_bn: bool = True
    encoder_freeze_epochs: int = 0
    rewarmup_steps: int = 500   # rampa de LR ao descongelar o encoder
    encoder_name: str = "mobilenetv3_large_100"
    pretrained_encoder: bool = True

    vis_every: int = 1
    vis_num: int = 4

    min_depth: float = 0.3
    max_depth: float = 80.0

    val_batch: int = 0          # 0 → usa `batch`
    val_every: int = 1
    best_by: str = "val_loss"   # val_loss | val_AbsRel | val_RMSE | val_delta1 | ...

    # Pesos das losses. Os defaults refletem o conjunto enxuto: cinco termos com
    # função distinta. `smooth`, `cons` e `lidar_grad` continuam disponíveis por
    # flag para a tabela de ablação, mas saem zerados —
    #   smooth     : preenche buracos de supervisão; o teacher é denso, não há buracos
    #   cons       : ~33% de compute por invariância que o flip da augmentation já dá
    #   lidar_grad : os pares verticais da máscara LiDAR são sempre 0 (scanlines
    #                separadas por muitas linhas), então metade do termo é morta
    w_log_l1: float = 1.0
    w_silog: float = 3.5        # antes 0.35 com x10 embutido na função (idêntico)
    w_grad: float = 0.35
    # 1.0 desliga o termo de meia resolucao. Era 0.7 nos checkpoints
    # reportados; ver `multiscale_log_l1` para a ablacao que motivou a troca.
    logl1_w_full: float = 1.0
    w_smooth: float = 0.0
    w_cons: float = 0.0
    w_sky_floor: float = 0.1    # só age com --sky_mask_dir; ver sky_floor_loss
    w_lidar: float = 0.0
    w_lidar_grad: float = 0.0
    w_lidar_scale: float = 0.0

    grad_scales: int = 4        # níveis do gradient matching multi-escala
    sky_floor_m: float = 30.0   # piso de profundidade imposto ao céu, em metros
    lidar_balance: float = 0.0  # 0 = peso uniforme; 1 = equaliza faixas
    aug_photo: float = 0.0      # amplitude do jitter fotometrico (0.3 = +-30%)
    aug_erase: float = 0.0      # probabilidade de random erasing no RGB
    teacher_max_depth: float = 0.0  # 0 = usa max_depth

    seed: int = 1337
    stage: str = "stage1"

    def loss_weights(self) -> Dict[str, float]:
        return {
            "log_l1": self.w_log_l1, "silog": self.w_silog, "grad": self.w_grad,
            "smooth": self.w_smooth, "cons": self.w_cons,
            "sky_floor": self.w_sky_floor, "lidar": self.w_lidar,
            "lidar_grad": self.w_lidar_grad, "lidar_scale": self.w_lidar_scale,
        }


def _build_loaders(cfg: TrainConfig, rank: int, world: int):
    all_paths = list_images(cfg.rgb_dir)
    if not all_paths:
        raise RuntimeError(f"Nenhuma imagem em {cfg.rgb_dir}")

    if cfg.split_file is not None:
        manifest = load_splits(Path(cfg.split_file))
        train_paths = filter_paths_by_split(all_paths, manifest, "train")
        val_paths = filter_paths_by_split(all_paths, manifest, "val")
        if is_main(rank):
            print(f"  Split       : {cfg.split_file} (mode={manifest.mode}, gap={manifest.gap})")
            print(f"    train={len(train_paths)}  val={len(val_paths)}  "
                  f"test={manifest.counts.get('test', 0)} (test não é tocado no treino)")
            if manifest.mode == "random":
                print("    [AVISO] split mode=random vaza frames vizinhos entre treino e teste.")
    else:
        train_paths, val_paths = all_paths, []
        if is_main(rank):
            print("  [AVISO] --split_file ausente: treinando em TODAS as imagens, sem validação.")
            print("          O 'best' vira a menor loss de TREINO e a avaliação posterior")
            print("          usará frames já vistos. Gere um split com:")
            print("            python -m agridepth.splits --rgb_dir ... --out splits.json")

    need_aug_view = cfg.w_cons != 0.0

    train_ds = DepthDataset(
        train_paths, cfg.cache_dir, cfg.h, cfg.w,
        lidar_depth_dir=cfg.lidar_depth_dir, lidar_mask_dir=cfg.lidar_mask_dir,
        sky_mask_dir=cfg.sky_mask_dir,
        augment=True, need_aug_view=need_aug_view,
        min_depth=cfg.min_depth, max_depth=cfg.max_depth, seed=cfg.seed,
        aug_photo=cfg.aug_photo, aug_erase=cfg.aug_erase,
    )

    if cfg.sky_mask_dir is not None and is_main(rank):
        cov = train_ds.sky_coverage()
        if cov == 0.0:
            print(f"  [AVISO] --sky_mask_dir {cfg.sky_mask_dir} não casou com NENHUM "
                  f"frame de treino.\n          O match é por stem; verifique o caminho. "
                  f"Treinando COM o céu supervisionado.")
        else:
            print(f"  Sky mask    : {cfg.sky_mask_dir} ({cov * 100:.1f}% dos frames de treino)")
            if cov < 0.99:
                print(f"    [AVISO] {(1 - cov) * 100:.1f}% dos frames sem máscara — "
                      f"nesses o céu segue supervisionado.")
    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank,
                                       shuffle=True, drop_last=True)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch, sampler=train_sampler,
                          num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
                          persistent_workers=False)  # workers reiniciam => set_epoch propaga

    val_dl, val_ds = None, None
    if val_paths:
        val_ds = DepthDataset(
            val_paths, cfg.cache_dir, cfg.h, cfg.w,
            lidar_depth_dir=cfg.lidar_depth_dir, lidar_mask_dir=cfg.lidar_mask_dir,
            sky_mask_dir=cfg.sky_mask_dir,
            augment=False, need_aug_view=False,
            min_depth=cfg.min_depth, max_depth=cfg.max_depth, seed=cfg.seed,
        )
        val_sampler = DistributedSampler(val_ds, num_replicas=world, rank=rank,
                                         shuffle=False, drop_last=False)
        val_dl = DataLoader(val_ds, batch_size=cfg.val_batch or cfg.batch,
                            sampler=val_sampler, num_workers=max(1, cfg.num_workers // 2),
                            pin_memory=True, drop_last=False, persistent_workers=False)

    return train_ds, train_sampler, train_dl, val_ds, val_dl


def _make_optimizer(model: nn.Module, cfg: TrainConfig):
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )


def _wrap_ddp(model: nn.Module, local_rank: int, find_unused: bool):
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return model
    return nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], output_device=local_rank,
        find_unused_parameters=find_unused,
    )


def train_ddp(cfg: TrainConfig):
    rank, local_rank, world = ddp_init()
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    # `--seed` só alcançava a augmentation (random.Random por amostra) e a escolha
    # dos frames de visualização. A INICIALIZAÇÃO DO DECODER usava o gerador global
    # do torch, semeado pela entropia do SO — então dois runs com a mesma --seed
    # partiam de pesos diferentes, e comparar duas configurações confundia "mudei o
    # método" com "mudei o sorteio".
    #
    # Todos os ranks recebem a MESMA semente de propósito: os pesos iniciais têm de
    # coincidir entre eles (o DDP transmite os do rank 0 de qualquer forma, mas
    # divergir aqui esconderia erros). A augmentation continua variando por amostra
    # e por época, via `random.Random(seed, epoch, índice)` no dataset.
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    if is_main(rank):
        print(f"\n{'═' * 62}\n  AgriDepth — {cfg.stage}\n{'═' * 62}")

    train_ds, train_sampler, train_dl, val_ds, val_dl = _build_loaders(cfg, rank, world)

    use_lidar_val = bool(val_ds is not None and val_ds.has_lidar)
    best_by = cfg.best_by
    if val_dl is None:
        best_by = "train_loss"
        if is_main(rank):
            print(f"  [AVISO] sem val set: best_by cai para 'train_loss'.")
    elif best_by != "val_loss" and not use_lidar_val:
        if is_main(rank):
            print(f"  [AVISO] best_by={best_by} exige LiDAR no val set; caindo para 'val_loss'.")
        best_by = "val_loss"

    # ── Modelo ──
    model = build_model(cfg.encoder_name, pretrained=cfg.pretrained_encoder).to(device)
    if cfg.resume is not None:
        if is_main(rank):
            print(f"  Resume      : {cfg.resume}")
        load_student_weights(model, cfg.resume, device=device, weights="model")
        model.train()

    if is_main(rank):
        print(f"  Parâmetros  : {count_parameters(model) / 1e6:.2f}M")
        print(f"  Resolução   : {cfg.w}x{cfg.h}  |  batch {cfg.batch} x {world} GPU(s)")
        print(f"  best_by     : {best_by}")

    if cfg.freeze_bn:
        freeze_batchnorm_(model.encoder)
        model.encoder.eval()

    encoder_frozen = cfg.encoder_freeze_epochs > 0
    if encoder_frozen:
        set_requires_grad_(model.encoder, False)

    ddp_model = _wrap_ddp(model, local_rank, find_unused=encoder_frozen)
    opt = _make_optimizer(ddp_model, cfg)
    amp_enabled = cfg.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    total_steps = max(1, len(train_dl) * cfg.epochs)
    sched = WarmupCosine(opt, base_lr=cfg.lr, warmup_steps=cfg.warmup_steps,
                         total_steps=total_steps, min_lr=cfg.lr * 0.05)

    ema = EMA(model, decay=cfg.ema_decay)
    if cfg.resume is not None:
        ckpt = torch.load(str(cfg.resume), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "ema" in ckpt:
            ema.load_shadow(ckpt["ema"], device=device)
            if is_main(rank):
                print("  EMA         : inicializado a partir do checkpoint")
        del ckpt

    # ── Logging ──
    ensure_dir(cfg.out_dir)
    if is_main(rank):
        (cfg.out_dir / "config.json").write_text(
            json.dumps(asdict(cfg), indent=2, default=str), encoding="utf-8")

    csv_path = cfg.out_dir / "train_log.csv"
    val_csv_path = cfg.out_dir / "val_log.csv"
    csv_header = ["time", "epoch", "step", "lr", "loss"] + LOSS_TERMS
    history: Dict[str, List[float]] = {k: [] for k in ["epoch", "loss"] + LOSS_TERMS}

    weights = cfg.loss_weights()
    need_aug_view = cfg.w_cons != 0.0
    t0 = time.time()
    global_step = 0

    best_raw = initial_best(best_by)
    best_ema = initial_best(best_by)
    val_header: List[str] = []

    for epoch in range(1, cfg.epochs + 1):
        train_sampler.set_epoch(epoch)
        train_ds.set_epoch(epoch)          # augmentation varia entre épocas
        ddp_model.train()

        if cfg.freeze_bn:
            freeze_batchnorm_(model.encoder)
            model.encoder.eval()

        # ── Descongelamento do encoder ──
        if cfg.encoder_freeze_epochs > 0 and encoder_frozen and epoch > cfg.encoder_freeze_epochs:
            set_requires_grad_(model.encoder, True)
            encoder_frozen = False
            if cfg.freeze_bn:
                freeze_batchnorm_(model.encoder)
                model.encoder.eval()
            ddp_model = _wrap_ddp(model, local_rank, find_unused=False)
            opt = _make_optimizer(ddp_model, cfg)
            # CRÍTICO: reapontar o scheduler para o novo optimizer. Sem isso o
            # cosine seguia atualizando o optimizer descartado e o treino rodava
            # com LR constante até o fim.
            # O re-warmup evita o salto de LR zero -> LR cheio no encoder: sem ele
            # o treino divergia para NaN poucos steps depois do descongelamento.
            sched.set_optimizer(opt, rewarmup_steps=cfg.rewarmup_steps)
            if is_main(rank):
                print(f"[epoch {epoch}] Encoder descongelado; optimizer recriado, "
                      f"scheduler reapontado com re-warmup de {cfg.rewarmup_steps} "
                      f"steps (lr={opt.param_groups[0]['lr']:.2e}).")

        sums = {k: torch.zeros((), device=device) for k in ["loss"] + LOSS_TERMS}
        n_steps = torch.zeros((), device=device)

        for batch in train_dl:
            rgb = batch["rgb"].to(device, non_blocking=True)
            tdepth = batch["teacher_depth"].to(device, non_blocking=True)
            lidar_d = batch["lidar_depth"].to(device, non_blocking=True)
            lidar_m = batch["lidar_mask"].to(device, non_blocking=True)

            sky = batch["sky_mask"].to(device, non_blocking=True)

            # Teto PRÓPRIO do teacher: `max_depth` é compartilhado com o
            # carregamento do LiDAR, e baixá-lo descartaria pontos de GT válidos.
            t_max = cfg.teacher_max_depth if cfg.teacher_max_depth > 0 else cfg.max_depth
            tmask = teacher_valid_mask(tdepth, cfg.min_depth, t_max, sky_mask=sky)
            log_t = safe_log_depth(tdepth)

            opt.zero_grad(set_to_none=True)

            # Forward da vista aumentada só quando a consistency é usada.
            # Com w_cons=0 (Etapa 2) isto era um forward inteiro a 720p por step,
            # jogado fora.
            log_pred_aug = None
            if need_aug_view:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_enabled):
                    log_pred_aug = ddp_model(batch["rgb_aug"].to(device, non_blocking=True))

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                log_pred = ddp_model(rgb)
                loss, terms = compute_losses(
                    log_pred=log_pred, rgb=rgb, log_teacher=log_t, teacher_mask=tmask,
                    weights=weights, log_pred_aug=log_pred_aug,
                    lidar_depth=lidar_d, lidar_mask=lidar_m,
                    sky_mask=sky if cfg.sky_mask_dir is not None else None,
                    grad_scales=cfg.grad_scales, sky_floor_m=cfg.sky_floor_m,
                    lidar_balance=cfg.lidar_balance,
                    logl1_w_full=cfg.logl1_w_full,
                )

            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()

            global_step += 1
            ema.update(model)

            sums["loss"] += loss.detach()
            for k in LOSS_TERMS:
                sums[k] += terms[k].detach()
            n_steps += 1.0

            if cfg.log_every > 0 and global_step % cfg.log_every == 0 and is_main(rank):
                lr_now = opt.param_groups[0]["lr"]
                shown = " ".join(f"{k}={terms[k].item():.4f}"
                                 for k in LOSS_TERMS if weights.get(
                                     {"logL1": "log_l1"}.get(k, k), 0.0) != 0.0)
                print(f"[ep {epoch:03d} step {global_step:06d}] "
                      f"loss={loss.item():.5f} {shown} lr={lr_now:.2e}")
                append_csv_row(csv_path, csv_header, {
                    "time": round(time.time() - t0, 2), "epoch": epoch,
                    "step": global_step, "lr": lr_now, "loss": float(loss.item()),
                    **{k: float(terms[k].item()) for k in LOSS_TERMS},
                })

        for k in sums:
            ddp_all_reduce_sum(sums[k])
        ddp_all_reduce_sum(n_steps)
        denom = n_steps.clamp_min(1.0)
        ep = {k: (v / denom).item() for k, v in sums.items()}

        # ── Validação ──
        val_raw: Dict[str, float] = {}
        val_ema: Dict[str, float] = {}
        do_val = val_dl is not None and (epoch % max(1, cfg.val_every) == 0 or epoch == cfg.epochs)
        if do_val:
            val_raw = validate(ddp_model, val_dl, device, weights, use_lidar_val,
                               fp16=amp_enabled, min_depth=cfg.min_depth, max_depth=cfg.max_depth,
                               grad_scales=cfg.grad_scales, sky_floor_m=cfg.sky_floor_m,
                               logl1_w_full=cfg.logl1_w_full)
            with ema.applied_to(model):
                val_ema = validate(ddp_model, val_dl, device, weights, use_lidar_val,
                                   fp16=amp_enabled, min_depth=cfg.min_depth, max_depth=cfg.max_depth,
                                   grad_scales=cfg.grad_scales, sky_floor_m=cfg.sky_floor_m,
                               logl1_w_full=cfg.logl1_w_full)

        if is_main(rank):
            line = f"==> Epoch {epoch}/{cfg.epochs}: train_loss={ep['loss']:.6f}"
            if val_raw:
                line += f" | val_loss={val_raw['val_loss']:.6f}"
                if use_lidar_val:
                    line += (f" val_AbsRel={val_raw['val_AbsRel']:.4f}"
                             f" val_RMSE={val_raw['val_RMSE']:.3f}"
                             f" val_d1={val_raw['val_delta1']:.4f}")
                line += f" | ema_loss={val_ema['val_loss']:.6f}"
                if use_lidar_val:
                    line += f" ema_AbsRel={val_ema['val_AbsRel']:.4f}"
            print(line)

            history["epoch"].append(epoch)
            history["loss"].append(ep["loss"])
            for k in LOSS_TERMS:
                history[k].append(ep[k])
            for k, v in val_raw.items():
                history.setdefault(k, []).append(v)
            for k, v in val_ema.items():
                history.setdefault(f"ema_{k}", []).append(v)

            if val_raw:
                if not val_header:
                    val_header = (["epoch", "train_loss"] + sorted(val_raw)
                                  + [f"ema_{k}" for k in sorted(val_ema)])
                append_csv_row(val_csv_path, val_header, {
                    "epoch": epoch, "train_loss": ep["loss"],
                    **val_raw, **{f"ema_{k}": v for k, v in val_ema.items()},
                })

            active = [k for k in LOSS_TERMS
                      if weights.get({"logL1": "log_l1"}.get(k, k), 0.0) != 0.0]
            # O painel de validação usa o MESMO filtro do de treino. Sem isso ele
            # plotava os 8 termos sempre: os desligados por peso e os termos LiDAR
            # (ausentes na Etapa 1) retornam zero, não NaN, então escapavam do
            # descarte de séries vazias e viravam retas em 0 — 18 curvas para 8
            # com informação, e cores repetidas, já que o ciclo padrão tem 10.
            # `rsplit` mapeia val_logL1 e ema_val_logL1 ao mesmo termo; val_loss e
            # as métricas de profundidade (val_AbsRel, ...) não são termos de loss
            # e passam intactas.
            inactive = {k for k in LOSS_TERMS if k not in active}
            plot_curves(cfg.out_dir, history, loss_keys=["loss"] + active,
                        val_keys=[k for k in history
                                  if k.startswith(("val_", "ema_val_"))
                                  and not k.endswith("n_px")
                                  and k.rsplit("val_", 1)[-1] not in inactive])

            if cfg.vis_every > 0 and epoch % cfg.vis_every == 0:
                save_vis_batch(cfg.out_dir, epoch, global_step, model,
                               val_ds or train_ds, device, n=cfg.vis_num,
                               show_lidar=use_lidar_val)

            pack = {
                "model": model.state_dict(),
                "ema": ema.cpu_state(),
                "optim": opt.state_dict(),
                "epoch": epoch,
                "cfg": asdict(cfg),
                "best_by": best_by,
                "metrics": {"train_loss": ep["loss"], **val_raw,
                            **{f"ema_{k}": v for k, v in val_ema.items()}},
            }
            torch.save(pack, str(cfg.out_dir / "last.pt"))

            # `best.pt` guarda os pesos crus; `best_ema.pt` guarda os pesos EMA
            # promovidos para a chave "model" — cada um selecionado pela SUA
            # própria métrica de validação, não pela loss de treino.
            score_raw = val_raw.get(best_by, ep["loss"] if best_by == "train_loss" else float("nan"))
            score_ema = val_ema.get(best_by, float("nan"))

            if is_better(best_by, score_raw, best_raw):
                best_raw = score_raw
                pack["best"] = best_raw
                torch.save(pack, str(cfg.out_dir / "best.pt"))
                print(f"  ✅ best.pt      ({best_by}={best_raw:.6f})")

            if is_better(best_by, score_ema, best_ema):
                best_ema = score_ema
                ema_pack = dict(pack)
                # merge_ema_into_state completa o shadow (só floats) com os
                # buffers int do modelo — assim best_ema.pt carrega com
                # strict=True como qualquer outro checkpoint.
                ema_pack["model"] = merge_ema_into_state(model, ema.shadow)
                ema_pack["best"] = best_ema
                ema_pack["weights_source"] = "ema"
                torch.save(ema_pack, str(cfg.out_dir / "best_ema.pt"))
                print(f"  ✅ best_ema.pt  ({best_by}={best_ema:.6f})")

        ddp_barrier()

    if is_main(rank):
        print(f"\n  Treino concluído. best({best_by}): raw={best_raw:.6f} ema={best_ema:.6f}")
        print(f"  Checkpoints em {cfg.out_dir}")
