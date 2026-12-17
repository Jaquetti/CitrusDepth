#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exporta o AgriDepth para ONNX — alvo: Jetson via TensorRT.

PRÉ-PROCESSAMENTO — LEIA ANTES DE RODAR NA JETSON
─────────────────────────────────────────────────
A entrada é RGB dividido por 255, **sem normalização ImageNet**:

    x = rgb.astype(float32) / 255.0        # RGB, não BGR
    x = x.transpose(2, 0, 1)[None]         # NCHW

Aplicar `(x - mean) / std` aqui é o erro mais provável de quem porta o modelo,
porque quase toda rede baseada em timm o exige — esta não. O treino usou
`/255.0` puro (`agridepth/data.py:46`), e as baselines do `eval_with_gt.py` é
que usam a normalização ImageNet, em função separada. Trocar as duas produz um
modelo que roda, não dá erro nenhum e devolve distâncias erradas.

O `--verificar` compara ONNX contra PyTorch e falha se divergirem — rode-o.

SAÍDA
─────
    depth_log   (1,1,H,W)   LOGARITMO da profundidade
                            profundidade em metros = exp(depth_log)

O `exp` fica FORA do grafo de propósito: em fp16 ele satura a 65504, e um
`exp(11.1)` já estoura. Mantendo-o fora, a rede opera na faixa segura e a
conversão para metros acontece em fp32 na CPU, ou em fp16 com a certeza de que
`log_d < 11`. Com `--exp_no_grafo` ele é incluído, para quem prefere uma saída
direta em metros e vai rodar em fp32.

    classes     (1,3,H,W)   com --seg_ckpt: logits de céu/solo/copa
                            classe = argmax no eixo 1  (0=céu 1=solo 2=copa)

As duas saídas vêm do MESMO forward: a cabeça de segmentação lê o `d1` de onde
sai a profundidade. Exportar as duas juntas custa 5.123 parâmetros e nenhuma
passada extra — é o que se quer medir na Jetson.

RESOLUÇÃO
─────────
Estática por padrão (720×1280), porque o TensorRT gera engine mais rápida com
shape fixo. `--dinamico` libera H e W, ao custo de perfil de otimização e, em
geral, de latência.

Uso:
  # profundidade + segmentação, o que interessa medir
  python deployment/export_onnx.py --ckpt runs/stage2_mnv3l/best.pt \\
      --seg_ckpt runs/v2_tudo_prof/best.pt --out agridepth_s_seg.onnx --verificar

  # só profundidade, para medir o custo da cabeça por diferença
  python deployment/export_onnx.py --ckpt runs/stage2_mnv3l/best.pt \\
      --out agridepth_s.onnx --verificar

  # na Jetson:
  #   trtexec --onnx=agridepth_s_seg.onnx --saveEngine=agridepth_s_seg.plan \\
  #           --fp16 --warmUp=2000 --iterations=200 --avgRuns=100
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build_argparser():
    p = argparse.ArgumentParser(
        description="Exporta o AgriDepth para ONNX (alvo: Jetson/TensorRT)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--ckpt", type=Path, required=True,
                   help="Checkpoint de profundidade. AgriDepth-S = "
                        "runs/stage2_mnv3l/best.pt")
    p.add_argument("--encoder", type=str, default=None,
                   help="Sem isto, é detectado tentando carregar o checkpoint\n"
                        "em cada encoder conhecido — errar o encoder é fácil e o\n"
                        "erro só aparece como métrica ruim.")
    p.add_argument("--seg_ckpt", type=Path, default=None,
                   help="Cabeça de segmentação (congelar=tudo). Acrescenta a saída\n"
                        "`classes` ao mesmo grafo, sem forward extra.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--h", type=int, default=720)
    p.add_argument("--w", type=int, default=1280)
    p.add_argument("--opset", type=int, default=17,
                   help="17 cobre tudo que este modelo usa e é aceito pelo\n"
                        "TensorRT 8.5+. Abaixo de 13 o GroupNorm não exporta bem.")
    p.add_argument("--dinamico", action="store_true",
                   help="Libera H e W. Custa latência no TensorRT.")
    p.add_argument("--batch_dinamico", action="store_true",
                   help="Deixa o eixo de BATCH dinâmico.\n"
                        "\n"
                        "Desligado por padrão, e isso importa: com qualquer eixo\n"
                        "dinâmico o `do_constant_folding` não colapsa a aritmética\n"
                        "de shape que o `F.interpolate(size=x.shape[-2:])` gera, e o\n"
                        "grafo carrega ~130 nós de Shape/Gather/Unsqueeze/Reshape\n"
                        "que o TensorRT precisa tunar um a um. Num Jetson isso é a\n"
                        "diferença entre minutos e dezenas de minutos de build.\n"
                        "\n"
                        "Para inferência no robô o batch é 1 e fixo — não há o que\n"
                        "ganhar deixando-o livre.")
    p.add_argument("--exp_no_grafo", action="store_true",
                   help="Inclui o exp() e devolve METROS. Não use com fp16.")
    p.add_argument("--sem_simplificar", action="store_true",
                   help="Pula o onnx-simplifier.\n"
                        "\n"
                        "Ele dobra a aritmetica de shape que os `F.interpolate`\n"
                        "internos do decoder geram: 523 -> 366 nos, com todos os 34\n"
                        "`Shape` e 109 `Constant` eliminados. Cada no sobrevivente e\n"
                        "um kernel que o TensorRT precisa tunar, e no Jetson o build\n"
                        "e o gargalo — nao a inferencia.")
    p.add_argument("--verificar", action="store_true",
                   help="Compara ONNX contra PyTorch em entradas aleatórias e\n"
                        "FALHA se divergirem. Exportar sem verificar é como\n"
                        "compilar sem rodar.")
    p.add_argument("--tol_metros", type=float, default=1e-3,
                   help="Erro RELATIVO maximo tolerado na profundidade em metros.\n"
                        "1e-3 = 0,1%%, ou 2 cm a 20 m — duas ordens de grandeza\n"
                        "abaixo do erro do proprio modelo (AbsRel 0,20).\n"
                        "\n"
                        "Comparar o valor bruto de `depth_log` seria o teste errado:\n"
                        "acumulo em fp32 numa rede de 5,7M parametros da ~4e-4 no log,\n"
                        "que parece grande e vale 9 mm a 20 m.")
    p.add_argument("--tol_classes", type=float, default=0.999,
                   help="Fracao minima de pixels com o MESMO argmax. Comparar\n"
                        "logits nao serve: eles so importam pela ordem, e dois\n"
                        "logits empatados podem diferir sem mudar a classe.")
    return p


ENCODERS = ["mobilenetv3_large_100", "mobilenetv4_conv_medium",
            "mobilenetv3_small_100", "mobilenetv4_conv_small"]


def detecta_encoder(sd, torch, build_model):
    for e in ENCODERS:
        try:
            build_model(e, pretrained=False).load_state_dict(sd, strict=True)
            return e
        except Exception:
            continue
    raise SystemExit(f"Nenhum encoder de {ENCODERS} casa com o checkpoint")


def main():
    a = build_argparser().parse_args()
    import torch
    import torch.nn as nn
    from agridepth.model import build_model, build_seg_head

    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = blob.get("model", blob.get("state_dict", blob))
    enc = a.encoder or detecta_encoder(sd, torch, build_model)
    base = build_model(enc, pretrained=False)
    base.load_state_dict(sd, strict=True)
    base.eval()
    print(f"\n  profundidade: {a.ckpt}  ({enc})")

    cabeca = None
    if a.seg_ckpt is not None:
        sb = torch.load(a.seg_ckpt, map_location="cpu", weights_only=False)
        if sb.get("congelar") != "tudo":
            raise SystemExit(
                f"{a.seg_ckpt} tem congelar={sb.get('congelar')!r}. Só a variante "
                "`tudo` compartilha o forward com a profundidade; a de decoder "
                "próprio exigiria um segundo grafo e não cabe neste export.")
        tipo = sb.get("cabeca")
        if not tipo:                       # checkpoints anteriores a --cabeca
            ks = set(sb["head"].keys())
            tipo = ("gn" if any(k.startswith("0.gn") for k in ks)
                    else "linear" if ks == {"weight", "bias"} else "simples")
        cabeca = build_seg_head(len(sb["classes"]), tipo)
        cabeca.load_state_dict(sb["head"])
        cabeca.eval()
        print(f"  segmentação: {a.seg_ckpt}  (cabeça {tipo!r}, "
              f"{sum(p.numel() for p in cabeca.parameters()):,} parâmetros, "
              f"classes {list(sb['classes'])})")

    class Exportavel(nn.Module):
        """Empacota as duas cabeças num grafo só, com um forward só."""

        def __init__(self, base, cabeca, com_exp):
            super().__init__()
            self.base, self.cabeca, self.com_exp = base, cabeca, com_exp

        def forward(self, x):
            log_d, d1 = self.base.forward_features(x)
            saida = torch.exp(log_d) if self.com_exp else log_d
            if self.cabeca is None:
                return saida
            cls = torch.nn.functional.interpolate(
                self.cabeca(d1), size=x.shape[-2:],
                mode="bilinear", align_corners=False)
            return saida, cls

    mdl = Exportavel(base, cabeca, a.exp_no_grafo).eval()
    nomes = (["depth_m"] if a.exp_no_grafo else ["depth_log"]) + \
            (["classes"] if cabeca is not None else [])
    eixos = {}
    if a.batch_dinamico:
        eixos = {k: {0: "batch"} for k in ["rgb"] + nomes}
    if a.dinamico:
        for k in ["rgb"] + nomes:
            eixos.setdefault(k, {}).update({2: "altura", 3: "largura"})

    exemplo = torch.randn(1, 3, a.h, a.w)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            mdl, exemplo, str(a.out), opset_version=a.opset,
            input_names=["rgb"], output_names=nomes,
            dynamic_axes=(eixos or None), do_constant_folding=True)

    n0 = None
    try:
        import onnx
        n0 = len(onnx.load(str(a.out)).graph.node)
        if not a.sem_simplificar:
            from onnxsim import simplify
            mo, ok = simplify(onnx.load(str(a.out)))
            if ok:
                onnx.save(mo, str(a.out))
                print(f"     grafo    {n0} -> {len(mo.graph.node)} nós (simplificado)")
                n0 = None
            else:
                print(f"     grafo    {n0} nós — onnx-simplifier NAO validou, "
                      "mantido o original")
                n0 = None
    except ImportError as e:
        pass
    if n0 is not None:
        print(f"     grafo    {n0} nós")

    n_par = sum(p.numel() for p in mdl.parameters())
    print(f"\n  -> {a.out}  ({a.out.stat().st_size/1e6:.1f} MB, "
          f"{n_par:,} parâmetros, opset {a.opset})")
    print(f"     entrada  rgb      (batch,3,{a.h},{a.w})  "
          f"{'H,W dinâmicos' if a.dinamico else 'shape fixo'}")
    for n in nomes:
        c = 3 if n == "classes" else 1
        print(f"     saída    {n:<9}(batch,{c},{a.h},{a.w})")

    if a.verificar:
        try:
            import onnxruntime as ort
        except ImportError:
            raise SystemExit(
                "onnxruntime não instalado — sem ele não dá para verificar.\n"
                "  pip install onnxruntime\n"
                "Não use o .onnx sem verificar: um export silenciosamente errado "
                "só aparece como métrica ruim depois de convertido.")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4          # sem isto o ORT tenta fixar afinidade
        so.inter_op_num_threads = 1          # de CPU e enche a saida de erro
        ses = ort.InferenceSession(str(a.out), sess_options=so,
                                   providers=["CPUExecutionProvider"])
        pior_m, pior_c, falhou = 0.0, 1.0, False
        print()
        for k in range(3):
            x = torch.rand(1, 3, a.h, a.w)          # em [0,1], como na inferência
            with torch.no_grad():
                ref = mdl(x)
            ref = [ref] if torch.is_tensor(ref) else list(ref)
            got = ses.run(None, {"rgb": x.numpy()})
            for nome, r, g in zip(nomes, ref, got):
                r = r.numpy()
                if nome == "classes":
                    # O que importa e a CLASSE, nao o logit.
                    conc = float((r.argmax(1) == g.argmax(1)).mean())
                    pior_c = min(pior_c, conc)
                    falhou |= conc < a.tol_classes
                    print(f"     [{k}] {nome:<9} argmax igual em {100*conc:.4f}% "
                          f"dos pixels")
                else:
                    # Em METROS, que e a unidade em que o erro significa algo.
                    dm = (np.exp(r) if nome == "depth_log" else r)
                    dg = (np.exp(g) if nome == "depth_log" else g)
                    rel = float((np.abs(dm - dg) / np.maximum(dm, 1e-6)).max())
                    pior_m = max(pior_m, rel)
                    falhou |= rel > a.tol_metros
                    print(f"     [{k}] {nome:<9} erro relativo máx {100*rel:.5f}% "
                          f"({1000*rel*20:.2f} mm a 20 m)")
        if falhou:
            raise SystemExit(
                f"\n  FALHOU: profundidade {100*pior_m:.4f}% "
                f"(limite {100*a.tol_metros:.2f}%)"
                + (f", classes {100*pior_c:.3f}% (limite {100*a.tol_classes:.1f}%)"
                   if cabeca is not None else ""))
        print(f"\n  verificado: profundidade dentro de {100*pior_m:.5f}% "
              f"({1000*pior_m*20:.2f} mm a 20 m)")
        if cabeca is not None:
            print(f"              classes idênticas em {100*pior_c:.4f}% dos pixels")

    print("\n  PRÉ-PROCESSAMENTO NA JETSON — rgb/255.0, SEM normalização ImageNet.")
    if not a.exp_no_grafo:
        print("  A saída é log; profundidade em metros = exp(depth_log).")
    if cabeca is not None:
        print("  classes: argmax no eixo 1 — 0=céu, 1=solo, 2=copa.")
    print(f"\n  trtexec --onnx={a.out.name} --saveEngine={a.out.stem}.plan \\\\")
    print(f"          --fp16 --warmUp=2000 --iterations=200 --avgRuns=100")


if __name__ == "__main__":
    main()
