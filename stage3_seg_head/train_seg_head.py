#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Etapa 3 — segmentação sobre a backbone de profundidade CONGELADA.

A PERGUNTA
──────────
O modelo de profundidade já viu 20 mil imagens de pomar. Para prever que uma
copa está a 4 m e o céu ao fundo, ele precisou aprender ONDE está a copa e onde
está o céu — mas essa informação nunca é lida, só a profundidade sai.

A pergunta é se ela ainda está lá, recuperável sem retreinar a backbone.

DUAS PERGUNTAS, NÃO UMA — `--congelar`
──────────────────────────────────────
  `--congelar encoder` (padrão)
      Encoder preso, DECODER de segmentação próprio e treinável. Os dois
      modelos compartilham a backbone e diferem no decoder.
      Pergunta: **a backbone carrega a semântica?**

  `--congelar tudo`
      Encoder E decoder presos; só uma cabeça de ~5 mil parâmetros sobre o mapa
      `d1`. Muito mais barato no Jetson — um único forward serve às duas
      tarefas.
      Pergunta: **a semântica SOBREVIVE ao decoder de profundidade?**

A distinção não é cosmética. Um resultado ruim com `tudo` é ambíguo: pode ser a
backbone não ter a informação, ou o decoder de profundidade tê-la descartado a
caminho do `d1`. Só o PAR de execuções separa as duas hipóteses — e se as duas
empatarem, a versão barata é a que vai para o robô.

O QUE É PRECISO PARA A RESPOSTA VALER
─────────────────────────────────────
Uma mIoU de 0,85 sozinha não diz nada, porque a cena é fortemente estruturada:
céu em cima, solo embaixo. Duas referências acompanham todo resultado:

  `--baseline`  PRIOR POSICIONAL — a classe mais frequente de cada pixel no
                treino, sem olhar a imagem. Mede quanto da tarefa é só "céu fica
                em cima". Medido neste dataset: **mIoU 0,738**, com solo em
                0,955. É um piso alto, e ignorá-lo tornaria qualquer número
                abaixo dele indistinguível de um bom resultado.

  `--tronco imagenet`  o MESMO desenho sobre um tronco que nunca viu
                profundidade. A diferença entre os dois troncos isola o que o
                treino de profundidade acrescentou — sem isso, um bom resultado
                poderia vir só do encoder ImageNet, e a conclusão sobre a
                representação de profundidade não se sustentaria.

Em `--congelar tudo`, a cabeça repete exatamente o desenho da cabeça de
profundidade (`DWSeparableGNAct(64,64)` + `1x1`), trocando só os canais de
saída, para que a comparação entre as tarefas não fique confundida por
capacidade.

RÓTULOS
───────
Vêm do Mask2Former Swin-L (ADE20K) — ver `analysis/gerar_mascaras_ceu.py`. Não
são verdade de campo, são destilação: o teto desta etapa é o teacher, e o valor
está em transferi-lo para um modelo que roda na Jetson.

Pixels que o teacher não atribuiu a nenhuma das três classes (postes, pessoas,
estruturas) entram como IGNORE, não como uma quarta classe. "Não rotulado" não
é uma categoria do mundo — é incerteza do teacher, e treinar a cabeça a
reproduzi-la seria ensinar ruído.

São poucos e muito mal distribuídos. Medido sobre as 20.562 máscaras: 0,26% dos
pixels em média, ZERO no frame mediano, 3,8% no p99 e 23,1% no pior frame. Este
bloco dizia "~3%", que é o percentil 99 e não a média — errado por um fator de
~12. A distribuição é de cauda, então a média sozinha também engana; use os
quantis.

Uso:
  # desenho principal: backbone congelada, decoder de segmentação proprio
  python stage3_seg_head/train_seg_head.py \\
      --ckpt runs/stage2_mnv3l/best.pt --encoder mobilenetv3_large_100 \\
      --congelar encoder --mascaras sky_masks_m2f2 --out runs/seg_dec

  # variante barata: tudo congelado, cabeca de 5k parametros sobre d1
  python stage3_seg_head/train_seg_head.py --congelar tudo ... --out runs/seg_prof

  # piso: prior posicional (nao treina nada, nao usa GPU)
  python stage3_seg_head/train_seg_head.py --baseline --out runs/seg_baseline

  # controle: mesmo desenho, tronco que nunca viu profundidade
  python stage3_seg_head/train_seg_head.py --tronco imagenet ...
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

# --classe_outros: em vez de descartar os pixels que o teacher poe fora dos tres
# grupos, eles viram a classe 3. Global porque `SegDataset` e instanciado em cinco
# lugares e `len(CLASSES)` aparece em vinte; um parametro exigiria tocar todos.
MODO_OUTROS = False


def build_argparser():
    p = argparse.ArgumentParser(
        description="Cabeça de segmentação sobre tronco de profundidade congelado",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--rgb_dir", type=Path, default=Path("depth_dataset/rgb"))
    p.add_argument("--mascaras", type=Path, default=Path("sky_masks_m2f2"),
                   help="Pasta do CÉU. As de solo e árvore são deduzidas somando\n"
                        "os sufixos _solo e _arvore, como as gera o script do teacher.")
    p.add_argument("--split_file", type=Path, default=Path("depth_dataset/splits.json"),
                   help="O MESMO split do treino de profundidade (group, gap=30).\n"
                        "Reaproveitar é obrigatório: um split novo poria em validação\n"
                        "frames que o tronco viu no treino, e a IoU mediria memória.")
    p.add_argument("--ckpt", type=Path, default=None,
                   help="Checkpoint de profundidade cujo tronco será congelado.")
    p.add_argument("--encoder", type=str, default="mobilenetv3_small_100")
    p.add_argument("--tronco", choices=["profundidade", "imagenet"],
                   default="profundidade",
                   help="imagenet = controle; encoder ImageNet + decoder aleatório,\n"
                        "igualmente congelados. Isola o efeito do treino de profundidade.")
    p.add_argument("--congelar", choices=["tudo", "encoder"], default="encoder",
                   help="O QUE fica congelado — muda a pergunta que o experimento responde.\n"
                        "\n"
                        "encoder  ENCODER congelado, DECODER de segmentação próprio e\n"
                        "         treinável. Os dois modelos compartilham a backbone e\n"
                        "         diferem no decoder. Pergunta: a backbone tem a semântica?\n"
                        "\n"
                        "tudo     encoder E decoder congelados, só uma cabeça de ~5k\n"
                        "         parâmetros sobre o mapa `d1`. Mais barato no Jetson —\n"
                        "         um único forward serve às duas tarefas — mas responde\n"
                        "         outra coisa: se a semântica SOBREVIVE ao decoder de\n"
                        "         profundidade. Um resultado ruim aqui é ambíguo: pode ser\n"
                        "         a backbone não ter a informação, ou o decoder tê-la\n"
                        "         descartado. Só o par de execuções separa as duas.")
    p.add_argument("--cabeca", choices=["gn", "simples", "linear"], default="gn",
                   help="Desenho da cabeça — ver `agridepth.model.build_seg_head`.\n"
                        "`gn` espelha a cabeça de profundidade mas custa +8,90 ms no\n"
                        "Jetson por causa dos plugins de norm; `simples` tem a mesma\n"
                        "topologia sem normalização; `linear` é uma 1x1 só.")
    p.add_argument("--decoder_init", choices=["profundidade", "aleatorio"],
                   default="profundidade",
                   help="`profundidade` parte dos pesos\n"
                        "do decoder já treinado (converge muito antes); `aleatorio` mede\n"
                        "a backbone sem qualquer herança do decoder de profundidade.")
    p.add_argument("--out", type=Path, default=Path("runs/seg_head"))
    p.add_argument("--h", type=int, default=720)
    p.add_argument("--w", type=int, default=1280)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epocas", type=int, default=8)
    p.add_argument("--lr", type=float, default=None,
                   help="Padrão depende de --congelar: 3e-3 com `tudo` (a cabeça é\n"
                        "minúscula e aguenta passo grande), 3e-4 com `encoder` (o\n"
                        "decoder tem ~1,4M parâmetros e 3e-3 o desestabiliza).")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--passo", type=int, default=3,
                   help="1 frame a cada N no treino. A 9,9 Hz os vizinhos são quase\n"
                        "idênticos; 3 corta o custo por época sem perder cobertura.")
    p.add_argument("--baseline", action="store_true",
                   help="Só mede o prior posicional e sai. Não carrega modelo.")
    p.add_argument("--avaliar", type=Path, default=None,
                   help="Avalia um best.pt ja treinado em vez de treinar. Serve para\n"
                        "medir no CONJUNTO INDEPENDENTE (test_depth_dataset), de bags\n"
                        "diferentes — a validacao compartilha as sessoes de gravacao\n"
                        "com o treino, entao a IoU dela superestima a generalizacao.\n"
                        "\n"
                        "  --avaliar runs/seg_dec/best.pt --rgb_dir test_depth_dataset/rgb\n"
                        "  --mascaras test_sky_masks_m2f2 --split_file '' ")
    p.add_argument("--classe_outros", action="store_true",
                   help="Treina com QUATRO classes: os pixels que o teacher poe fora\n"
                        "dos tres grupos viram `outros` em vez de ignore.\n"
                        "\n"
                        "Existe por seguranca, nao por qualidade. Com tres classes a\n"
                        "cabeca NAO consegue dizer `nao sei`: um poste e obrigado a\n"
                        "sair como ceu, solo ou arvore, e se sair como solo o robo le\n"
                        "obstaculo solido como caminho livre. A quarta classe e o\n"
                        "unico mecanismo pelo qual ele poderia ser sinalizado.\n"
                        "\n"
                        "ATENCAO NA COMPARACAO: mIoU sobre quatro classes NAO se\n"
                        "compara com mIoU sobre tres, os denominadores diferem. Use\n"
                        "`analysis/seg_outros_comparar.py`, que confronta as tres\n"
                        "classes originais uma a uma e mede o recall de `outros`\n"
                        "separadamente.")
    p.add_argument("--split_avaliar", choices=["val", "test"], default="val",
                   help="QUAL porcao do --split_file vai para avaliacao. O padrao\n"
                        "`val` e o usado no treino. `test` existe para reportar no\n"
                        "conjunto retido do proprio split de profundidade, que sao\n"
                        "frames novos das MESMAS sessoes de gravacao — mais facil\n"
                        "que as bags disjuntas, e a diferenca entre os dois mede\n"
                        "quanto do resultado depende de similaridade de sessao.")
    p.add_argument("--limite_val", type=int, default=600,
                   help="Frames de validação. 600 já estabiliza a IoU na 3ª casa.")
    return p


# ══════════════════════════════════════════════════════════
# Dados
# ══════════════════════════════════════════════════════════
class SegDataset:
    """RGB -> rótulo em {0:ceu, 1:solo, 2:arvore, 255:ignore}."""

    def __init__(self, stems, rgb_dir, dirs, h, w, treino):
        self.stems, self.rgb_dir, self.dirs = stems, rgb_dir, dirs
        self.h, self.w, self.treino = h, w, treino

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        import cv2
        import torch
        from PIL import Image
        st = self.stems[i]
        rgb = np.asarray(Image.open(self.rgb_dir / f"{st}.png").convert("RGB")
                         .resize((self.w, self.h), Image.BILINEAR))
        lab = np.full((self.h, self.w), 3 if MODO_OUTROS else IGNORE,
                     dtype=np.uint8)
        # Ordem inversa à prioridade: o céu é escrito por último e não é
        # sobrescrito. As três são disjuntas por construção (vêm de um argmax),
        # então a ordem não deveria importar — mas se um dia deixarem de ser,
        # é melhor que a falha seja determinística que silenciosa.
        for idx, nome in ((2, "arvore"), (1, "solo"), (0, "ceu")):
            m = cv2.imread(str(self.dirs[nome] / f"{st}.png"), cv2.IMREAD_UNCHANGED)
            if m is None:
                continue
            if m.ndim == 3:
                m = m[:, :, 0]
            if m.shape != (self.h, self.w):
                m = cv2.resize(m, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
            lab[m > 127] = idx

        if self.treino and np.random.rand() < 0.5:
            rgb, lab = rgb[:, ::-1].copy(), lab[:, ::-1].copy()
        return (torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1),
                torch.from_numpy(lab.astype(np.int64)))


def carrega_stems(a):
    dirs = {"ceu": a.mascaras,
            "solo": a.mascaras.parent / f"{a.mascaras.name}_solo",
            "arvore": a.mascaras.parent / f"{a.mascaras.name}_arvore"}
    faltando = [k for k, d in dirs.items() if not d.exists()]
    if faltando:
        raise SystemExit(f"Pastas de máscara ausentes: "
                         f"{ {k: str(dirs[k]) for k in faltando} }")
    tem = {p.stem for p in dirs["ceu"].glob("*.png")}
    for k in ("solo", "arvore"):
        tem &= {p.stem for p in dirs[k].glob("*.png")}
    if str(a.split_file) in ("", "."):
        # Conjunto independente: bags diferentes, entao nao ha o que separar —
        # todos os frames vao para avaliacao.
        tr, va = [], sorted(tem)
    else:
        from agridepth.splits import load_splits
        man = load_splits(a.split_file)
        tr = sorted(s for s in man.stems("train") if s in tem)[::a.passo]
        va = sorted(s for s in man.stems(a.split_avaliar) if s in tem)
    if len(va) > a.limite_val:                       # uniforme, não os primeiros:
        va = va[:: max(1, len(va) // a.limite_val)][:a.limite_val]  # cobre as sequências
    if not va or (not tr and a.avaliar is None and not a.baseline):
        raise SystemExit(f"Split vazio após cruzar com as máscaras "
                         f"(treino={len(tr)}, val={len(va)}, máscaras={len(tem)})")
    return tr, va, dirs


# ══════════════════════════════════════════════════════════
# Métrica
# ══════════════════════════════════════════════════════════
def acumula_confusao(pred, alvo, conf):
    """Confusão 3x3 sobre pixels rotulados. IoU sai dela sem segunda passada."""
    import torch
    v = alvo != IGNORE
    if not bool(v.any()):
        return conf
    k = alvo[v] * len(CLASSES) + pred[v]
    return conf + torch.bincount(k, minlength=len(CLASSES) ** 2).reshape(
        len(CLASSES), len(CLASSES))


def relata(conf, titulo):
    c = conf.double()
    inter = c.diag()
    uniao = c.sum(0) + c.sum(1) - inter
    iou = (inter / uniao.clamp_min(1)).cpu().numpy()
    acc = float(inter.sum() / c.sum().clamp_min(1))
    print(f"\n  {titulo}")
    print(f"    {'classe':<10}{'IoU':>8}{'% pixels':>11}")
    freq = (c.sum(1) / c.sum().clamp_min(1)).cpu().numpy()
    for i, n in enumerate(CLASSES):
        print(f"    {n:<10}{iou[i]:>8.4f}{100*freq[i]:>10.1f}%")
    print(f"    {'mIoU':<10}{iou.mean():>8.4f}")
    print(f"    {'acurácia':<10}{acc:>8.4f}")
    return dict(iou={n: float(iou[i]) for i, n in enumerate(CLASSES)},
                miou=float(iou.mean()), acc=acc)


def prior_posicional(a, tr, va, dirs):
    """
    Piso: a classe mais frequente de CADA PIXEL no treino, ignorando a imagem.

    Num pomar isto já acerta muito — céu em cima, solo embaixo, copa na faixa do
    meio. É exatamente por isso que precisa ser medido: sem este número, não dá
    para saber se a cabeça aprendeu a cena ou só a geometria do enquadramento.
    """
    import torch
    n_amostra = min(len(tr), 2000)
    amostra = tr[:: max(1, len(tr) // n_amostra)][:n_amostra]
    print(f"\n  prior posicional a partir de {len(amostra)} frames de treino")
    cont = torch.zeros(len(CLASSES), a.h, a.w, dtype=torch.float32)
    ds = SegDataset(amostra, a.rgb_dir, dirs, a.h, a.w, treino=False)
    t0 = time.time()
    for i in range(len(ds)):
        _, lab = ds[i]
        for c in range(len(CLASSES)):
            cont[c] += (lab == c).float()
        if (i + 1) % 400 == 0:
            print(f"    {i+1}/{len(ds)}  {(i+1)/(time.time()-t0):.0f} img/s")
    mapa = cont.argmax(0)

    conf = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    dv = SegDataset(va, a.rgb_dir, dirs, a.h, a.w, treino=False)
    for i in range(len(dv)):
        _, lab = dv[i]
        conf = acumula_confusao(mapa.reshape(-1), lab.reshape(-1), conf)
    return relata(conf, f"PRIOR POSICIONAL — piso, {len(va)} frames de validação")


def tipo_da_cabeca(blob):
    """
    Deduz o desenho da cabeça pelas CHAVES do state_dict quando o checkpoint não
    o registra. Checkpoints gravados antes de `--cabeca` existir não têm o campo,
    e assumir `gn` fazia o carregamento explodir com uma lista de chaves faltando
    em vez de dizer o que estava errado.
    """
    if blob.get("cabeca"):
        return blob["cabeca"]
    ks = set(blob["head"].keys())
    if any(k.startswith("0.gn") for k in ks):
        return "gn"
    if ks == {"weight", "bias"}:
        return "linear"
    return "simples"


def avalia(a, va, dirs, dev, torch, nn, DataLoader, build_model, build_seg_head):
    """Roda um checkpoint de segmentacao ja treinado sobre um conjunto qualquer."""
    blob = torch.load(a.avaliar, map_location="cpu", weights_only=False)
    global CLASSES, MODO_OUTROS
    if blob.get("classes"):          # o checkpoint manda, nao a linha de comando
        CLASSES = tuple(blob["classes"])
        MODO_OUTROS = "outros" in CLASSES
    enc, cong = blob.get("encoder", a.encoder), blob.get("congelar", "encoder")
    base = build_model(enc, pretrained=False)
    if cong == "encoder":
        base.head = nn.Sequential(DWSeparableGNAct(64, 64), nn.Conv2d(64, len(CLASSES), 1))
    if "base_state" not in blob:
        raise SystemExit(
            f"{a.avaliar} nao tem `base_state` — foi salvo por uma versao anterior, "
            "que so guardava o decoder e reconstruia o tronco a partir de --ckpt. "
            "Com --tronco imagenet nao ha ckpt, e o encoder avaliado saia ALEATORIO. "
            "Retreine este braco antes de avaliar.")
    base.load_state_dict(blob["base_state"], strict=True)
    cabeca = None
    if cong == "tudo":
        cabeca = build_seg_head(len(CLASSES), tipo_da_cabeca(blob)).to(dev).eval()
        cabeca.load_state_dict(blob["head"])
    base = base.to(dev).eval()
    print(f"  avaliando {a.avaliar} (tronco {blob.get('tronco')}, congelado {cong}, "
          f"mIoU de validacao {blob.get('miou', float('nan')):.4f})")
    print(f"  em {len(va)} frames de {a.rgb_dir}")

    dl = DataLoader(SegDataset(va, a.rgb_dir, dirs, a.h, a.w, False),
                    batch_size=a.batch, shuffle=False, num_workers=a.workers,
                    pin_memory=True)
    conf = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long, device=dev)
    with torch.no_grad():
        for rgb, lab in dl:
            rgb, lab = rgb.to(dev, non_blocking=True), lab.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                if cong == "encoder":
                    saida = base(rgb)
                else:
                    _, d1 = base.forward_features(rgb)
                    saida = torch.nn.functional.interpolate(
                        cabeca(d1.float()), size=lab.shape[-2:],
                        mode="bilinear", align_corners=False)
            conf = acumula_confusao(saida.argmax(1).reshape(-1), lab.reshape(-1), conf)
    r = relata(conf, f"{a.rgb_dir} — {len(va)} frames")
    a.out.mkdir(parents=True, exist_ok=True)
    alvo = a.out / f"avaliacao_{a.rgb_dir.parent.name}.json"
    r.update(ckpt=str(a.avaliar), n=len(va), rgb_dir=str(a.rgb_dir),
             miou_validacao=blob.get("miou"))
    alvo.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"\n  -> {alvo}")
    return r


# ══════════════════════════════════════════════════════════
def main():
    a = build_argparser().parse_args()
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    global CLASSES, MODO_OUTROS
    if a.classe_outros:
        CLASSES = CLASSES + ("outros",)
        MODO_OUTROS = True

    if a.lr is None:
        a.lr = 3e-3 if a.congelar == "tudo" else 3e-4
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    tr, va, dirs = carrega_stems(a)
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"\n  treino {len(tr)} frames (1 a cada {a.passo})  |  validação {len(va)}")
    print(f"  máscaras: {dirs['ceu']} + _solo + _arvore")

    if a.baseline:
        r = prior_posicional(a, tr, va, dirs)
        (a.out / "baseline.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f"\n  -> {a.out/'baseline.json'}")
        return

    from agridepth.model import DWSeparableGNAct, build_model, build_seg_head
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if a.avaliar is not None:
        return avalia(a, va, dirs, dev, torch, nn, DataLoader, build_model,
                      build_seg_head)

    base = build_model(a.encoder, pretrained=(a.tronco == "imagenet"))
    if a.tronco == "profundidade":
        if a.ckpt is None:
            raise SystemExit("--tronco profundidade exige --ckpt")
        blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        base.load_state_dict(blob.get("model", blob.get("state_dict", blob)), strict=True)
        print(f"  tronco: {a.ckpt} ({a.encoder}) — CONGELADO")
    else:
        print(f"  tronco: ImageNet + decoder aleatório ({a.encoder}) — CONGELADO [controle]")
    base = base.to(dev)
    for p in base.parameters():
        p.requires_grad_(False)

    if a.congelar == "tudo":
        # Só uma cabeça sobre `d1`. Mesmo desenho da cabeça de profundidade,
        # muda apenas a saída — assim a comparação entre as duas tarefas não
        # fica confundida por capacidade.
        if a.decoder_init == "aleatorio":
            # DIAGNOSTICO do confundimento do controle: em `--tronco imagenet` o
            # decoder congelado ja e aleatorio, entao os 30 pontos de diferenca
            # podiam vir do decoder aleatorio destruir a informacao, e nao das
            # features do ImageNet. Rodar o tronco de PROFUNDIDADE com decoder
            # aleatorio separa as duas causas.
            for nome in ("pre", "aspp", "up4", "up3", "up2", "up1"):
                getattr(base, nome).apply(
                    lambda m: m.reset_parameters()
                    if hasattr(m, "reset_parameters") else None)
            print("  decoder reinicializado — diagnostico do controle")
        base.eval()
        cabeca = build_seg_head(len(CLASSES), a.cabeca).to(dev)
        treinaveis = list(cabeca.parameters())
        print(f"  cabeça: tipo {a.cabeca!r}, "
              f"{sum(p.numel() for p in cabeca.parameters()):,} parâmetros")
    else:
        # Desenho pedido: MESMA backbone, decoder PRÓPRIO por tarefa. O decoder
        # inteiro (pre, aspp, up4..up1, head) treina; só o encoder fica preso.
        cabeca = None
        for nome in ("pre", "aspp", "up4", "up3", "up2", "up1", "head"):
            for p in getattr(base, nome).parameters():
                p.requires_grad_(True)
        base.head = nn.Sequential(DWSeparableGNAct(64, 64),
                                  nn.Conv2d(64, len(CLASSES), 1)).to(dev)
        if a.decoder_init == "aleatorio":
            for nome in ("pre", "aspp", "up4", "up3", "up2", "up1"):
                getattr(base, nome).apply(
                    lambda m: m.reset_parameters()
                    if hasattr(m, "reset_parameters") else None)
            print("  decoder reinicializado — sem herança do treino de profundidade")
        base.encoder.eval()          # congelado: fora do regime de treino
        treinaveis = [p for p in base.parameters() if p.requires_grad]

    n_p = sum(p.numel() for p in treinaveis)
    n_t = sum(p.numel() for p in base.parameters()) + (
        sum(p.numel() for p in cabeca.parameters()) if cabeca is not None else 0)
    print(f"  congelado: {a.congelar}  |  treináveis {n_p:,} de {n_t:,} "
          f"({100*n_p/n_t:.2f}%)")

    dl_tr = DataLoader(SegDataset(tr, a.rgb_dir, dirs, a.h, a.w, True),
                       batch_size=a.batch, shuffle=True, num_workers=a.workers,
                       pin_memory=True, drop_last=True)
    dl_va = DataLoader(SegDataset(va, a.rgb_dir, dirs, a.h, a.w, False),
                       batch_size=a.batch, shuffle=False, num_workers=a.workers,
                       pin_memory=True)

    opt = torch.optim.AdamW(treinaveis, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.epocas * len(dl_tr), pct_start=0.3)
    crit = nn.CrossEntropyLoss(ignore_index=IGNORE)
    escala = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    amp = lambda: torch.amp.autocast("cuda", enabled=dev.type == "cuda")

    def logits(rgb, hw):
        """
        A parte congelada roda sob `no_grad` nos dois modos — o gradiente não
        precisa atravessá-la, e mantê-la fora do grafo é o que torna estes
        treinos baratos.
        """
        if a.congelar == "tudo":
            with torch.no_grad(), amp():
                _, d1 = base.forward_features(rgb)
            with amp():
                saida = cabeca(d1.float())
        else:
            with torch.no_grad(), amp():
                f1, f2, f3, f4, f5 = base.encoder(rgb)
            with amp():
                # Repete o decoder de `model.forward_features` de propósito: só
                # assim o encoder fica sob `no_grad` e o decoder no grafo.
                d4 = base.up4(base.aspp(base.pre(f5)), f4)
                d3 = base.up3(d4, f3)
                d2 = base.up2(d3, f2)
                saida = base.head(base.up1(d2, f1))
        return torch.nn.functional.interpolate(
            saida.float(), size=hw, mode="bilinear", align_corners=False)

    def modo(treino):
        if a.congelar == "tudo":
            cabeca.train(treino)
        else:
            base.train(treino)
            base.encoder.eval()       # congelado: nunca entra em regime de treino

    def salva(miou, ep):
        # `base_state` guarda o tronco INTEIRO, treinado ou congelado. Sem isso o
        # braco de controle era irrecuperavel: seu encoder vem do ImageNet e seu
        # decoder congelado e aleatorio, nenhum dos dois reconstruivel de --ckpt.
        est = dict(base_state=base.state_dict(), encoder=a.encoder,
                   ckpt=str(a.ckpt), tronco=a.tronco, congelar=a.congelar,
                   cabeca=a.cabeca, classes=CLASSES, miou=miou, epoca=ep)
        if cabeca is not None:
            est["head"] = cabeca.state_dict()
        torch.save(est, a.out / "best.pt")

    melhor, hist = -1.0, []
    for ep in range(1, a.epocas + 1):
        modo(True)
        soma = n = 0
        t0 = time.time()
        for rgb, lab in dl_tr:
            rgb, lab = rgb.to(dev, non_blocking=True), lab.to(dev, non_blocking=True)
            perda = crit(logits(rgb, lab.shape[-2:]), lab)
            opt.zero_grad(set_to_none=True)
            escala.scale(perda).backward()
            escala.step(opt)
            escala.update()
            sched.step()
            soma += float(perda) * rgb.size(0)
            n += rgb.size(0)

        modo(False)
        conf = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long, device=dev)
        with torch.no_grad():
            for rgb, lab in dl_va:
                rgb, lab = rgb.to(dev, non_blocking=True), lab.to(dev, non_blocking=True)
                conf = acumula_confusao(logits(rgb, lab.shape[-2:]).argmax(1).reshape(-1),
                                        lab.reshape(-1), conf)

        c = conf.double()
        inter = c.diag()
        iou = (inter / (c.sum(0) + c.sum(1) - inter).clamp_min(1)).cpu().numpy()
        miou = float(iou.mean())
        hist.append(dict(epoca=ep, perda=soma / max(n, 1), miou=miou,
                         iou={nm: float(iou[i]) for i, nm in enumerate(CLASSES)}))
        marca = ""
        if miou > melhor:
            melhor = miou
            salva(miou, ep)
            marca = "  *"
        print(f"  ep {ep:>2}/{a.epocas}  perda {soma/max(n,1):.4f}  mIoU {miou:.4f}  "
              + "  ".join(f"{nm} {iou[i]:.3f}" for i, nm in enumerate(CLASSES))
              + f"  {time.time()-t0:.0f}s{marca}")

    relata(conf, f"FINAL — tronco {a.tronco}, congelado {a.congelar}, "
                 f"{len(va)} frames de validação")
    (a.out / "historico.json").write_text(
        json.dumps(dict(tronco=a.tronco, congelar=a.congelar,
                        decoder_init=a.decoder_init, encoder=a.encoder, ckpt=str(a.ckpt),
                        n_treino=len(tr), n_val=len(va), params_treinaveis=n_p,
                        melhor_miou=melhor, historico=hist), indent=2),
        encoding="utf-8")
    print(f"\n  melhor mIoU {melhor:.4f} -> {a.out/'best.pt'}")
    print(f"  histórico -> {a.out/'historico.json'}")
    print("\n  Compare com o piso (--baseline) e com o controle (--tronco imagenet):\n"
          "  o número sozinho não sustenta conclusão nenhuma.")


if __name__ == "__main__":
    main()
