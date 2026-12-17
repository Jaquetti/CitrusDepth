#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
O fp16 do TensorRT mudou a profundidade? — verificação sem dependências extras.

POR QUE ISTO É NECESSÁRIO
─────────────────────────
`export_onnx.py --verificar` compara ONNX contra PyTorch em **fp32, na CPU**. O
que roda no robô é um engine **fp16** do TensorRT, e nada disso foi medido. Dois
riscos específicos deste modelo:

  * A saída é LOGARITMO. Erro absoluto de 0,01 em `depth_log` vira ~1% de erro
    em metros depois do `exp` — a métrica de saída amplifica o erro de entrada.

  * As 27 `InstanceNormalization` (o GroupNorm decomposto) calculam VARIÂNCIA, e
    variância em half-precision é o caso clássico de cancelamento. Pior: no
    TensorRT elas viram `PLUGIN_V2`, fora das proteções aplicadas aos kernels
    nativos.

COMO FUNCIONA — só `trtexec`, sem pycuda nem bindings
─────────────────────────────────────────────────────
`--preparar` grava, no desktop, frames REAIS em binário puro (float32 NCHW,
que é o que `--loadInputs` espera) mais a referência do PyTorch. Você copia a
pasta para a Jetson, roda um `trtexec` por frame, copia os JSON de volta, e
`--comparar` reporta o erro em METROS e a concordância de classe.

Frames reais, não ruído: erro numérico em fp16 depende da distribuição das
ativações, e ruído uniforme não a reproduz.

Uso:
  # 1) no desktop
  python deployment/verifica_engine.py --preparar --ckpt runs/stage2_mnv3l/best.pt \\
      --seg_ckpt runs/v2_tudo_prof/best.pt --h 360 --w 640 --n 8 --dir verif_trt

  # 2) copie verif_trt/ para a Jetson e rode o que ela imprime:
  #    for i in 0 1 2 ...; do
  #      trtexec --loadEngine=agridepth.engine --loadInputs=rgb:verif_trt/rgb_$i.bin \\
  #              --exportOutput=verif_trt/saida_$i.json --iterations=1 --warmUp=0
  #    done

  # 3) de volta no desktop
  python deployment/verifica_engine.py --comparar --dir verif_trt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CLASSES = ("ceu", "solo", "arvore")


def build_argparser():
    p = argparse.ArgumentParser(
        description="Verifica um engine TensorRT fp16 contra o PyTorch",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--preparar", action="store_true")
    p.add_argument("--comparar", action="store_true")
    p.add_argument("--dir", type=Path, default=Path("verif_trt"))
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--seg_ckpt", type=Path, default=None)
    p.add_argument("--encoder", type=str, default="mobilenetv3_large_100")
    p.add_argument("--rgb_dir", type=Path, default=Path("test_depth_dataset/rgb"))
    p.add_argument("--h", type=int, default=360)
    p.add_argument("--w", type=int, default=640)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--limite_pct", type=float, default=1.0,
                   help="Erro relativo mediano tolerado, em %%. Acima disso o fp16\n"
                        "está degradando de forma relevante.\n"
                        "\n"
                        "1%% é folgado de propósito: o AbsRel do próprio modelo é\n"
                        "0,20, então 1%% de ruído numérico é 20x menor que o erro\n"
                        "do modelo e não muda conclusão nenhuma. O que este teste\n"
                        "procura é falha GROSSA — variância saturada em fp16 produz\n"
                        "dezenas de por cento, não décimos.")
    return p


def preparar(a):
    import cv2
    import torch
    import torch.nn as nn
    from PIL import Image
    from agridepth.model import DWSeparableGNAct, build_model

    if a.ckpt is None:
        raise SystemExit("--preparar exige --ckpt")
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    base = build_model(a.encoder, pretrained=False)
    base.load_state_dict(blob.get("model", blob.get("state_dict", blob)), strict=True)
    base.eval()
    cab = None
    if a.seg_ckpt is not None:
        sb = torch.load(a.seg_ckpt, map_location="cpu", weights_only=False)
        cab = nn.Sequential(DWSeparableGNAct(64, 64), nn.Conv2d(64, len(CLASSES), 1))
        cab.load_state_dict(sb["head"])
        cab.eval()

    fs = sorted(a.rgb_dir.glob("*.png"))
    if not fs:
        raise SystemExit(f"Nenhum PNG em {a.rgb_dir}")
    fs = fs[:: max(1, len(fs) // a.n)][:a.n]          # espalhados pela sequência
    a.dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, f in enumerate(fs):
        rgb = np.asarray(Image.open(f).convert("RGB")
                         .resize((a.w, a.h), Image.BILINEAR))
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        # float32 NCHW cru: é o formato que `trtexec --loadInputs` espera
        np.ascontiguousarray(x).tofile(a.dir / f"rgb_{i}.bin")
        with torch.no_grad():
            log_d, d1 = base.forward_features(torch.from_numpy(x))
            ref = dict(depth=np.exp(log_d.numpy())[0, 0])
            if cab is not None:
                ref["classe"] = cab(d1).numpy()[0].argmax(0).astype(np.uint8)
        np.savez_compressed(a.dir / f"ref_{i}.npz", **ref)
        meta.append(dict(i=i, frame=f.stem,
                         d_med=float(np.median(ref["depth"]))))
        print(f"  [{i}] {f.stem}  mediana {meta[-1]['d_med']:.2f} m")

    (a.dir / "meta.json").write_text(json.dumps(
        dict(h=a.h, w=a.w, com_seg=cab is not None, frames=meta), indent=2))
    print(f"\n  {len(fs)} frames -> {a.dir}/  (copie a pasta inteira para a Jetson)\n")
    print("  Na Jetson, rode um por frame:\n")
    print(f"    for i in $(seq 0 {len(fs)-1}); do")
    print(f"      trtexec --loadEngine=agridepth.engine \\")
    print(f"              --loadInputs=rgb:{a.dir.name}/rgb_$i.bin \\")
    print(f"              --exportOutput={a.dir.name}/saida_$i.json \\")
    print(f"              --iterations=1 --warmUp=0 --avgRuns=1")
    print(f"    done\n")
    print(f"  Depois traga a pasta de volta e rode:")
    print(f"    python deployment/verifica_engine.py --comparar --dir {a.dir}")


def comparar(a):
    meta = json.loads((a.dir / "meta.json").read_text())
    H, W = meta["h"], meta["w"]
    achou = 0
    err_med, err_p99, conc = [], [], []
    for fr in meta["frames"]:
        i = fr["i"]
        sj = a.dir / f"saida_{i}.json"
        if not sj.exists():
            continue
        achou += 1
        ref = np.load(a.dir / f"ref_{i}.npz")
        saidas = {o["name"]: np.array(o["values"], dtype=np.float32)
                  for o in json.loads(sj.read_text())}
        k = next((n for n in saidas if "depth" in n.lower()), None)
        if k is None:
            raise SystemExit(f"{sj} não tem saída de profundidade: {list(saidas)}")
        trt = np.exp(saidas[k].reshape(H, W))          # o engine devolve o LOG
        rel = np.abs(trt - ref["depth"]) / np.maximum(ref["depth"], 1e-6)
        err_med.append(float(np.median(rel)))
        err_p99.append(float(np.percentile(rel, 99)))
        linha = (f"  [{i}] {fr['frame'][:34]:36s} "
                 f"erro mediano {100*err_med[-1]:6.3f}%  p99 {100*err_p99[-1]:6.3f}%")
        kc = next((n for n in saidas if "class" in n.lower()), None)
        if kc is not None and "classe" in ref:
            cl = saidas[kc].reshape(len(CLASSES), H, W).argmax(0)
            conc.append(float((cl == ref["classe"]).mean()))
            linha += f"  classes iguais {100*conc[-1]:6.3f}%"
        print(linha)

    if not achou:
        raise SystemExit(f"Nenhum saida_*.json em {a.dir} — rode o trtexec na Jetson")
    m = float(np.median(err_med))
    print(f"\n  {achou} frames comparados")
    print(f"  erro relativo em METROS: mediana {100*m:.3f}%  "
          f"p99 {100*np.median(err_p99):.3f}%")
    print(f"    -> {1000*m*20:.1f} mm a 20 m")
    if conc:
        print(f"  classes idênticas: {100*np.median(conc):.3f}% dos pixels")
    if m * 100 > a.limite_pct:
        print(f"\n  ATENÇÃO: {100*m:.3f}% acima do limite de {a.limite_pct}%.")
        print("  Suspeite das InstanceNormalization em fp16 (variância satura).")
        print("  Teste: rebuilde SEM --fp16 e compare. Se o erro sumir, está achado,")
        print("  e a saída é forçar fp32 só nessas camadas com --layerPrecisions.")
    else:
        print(f"\n  fp16 OK — {100*m:.3f}% é {0.20/max(m,1e-9):.0f}x menor que o")
        print(f"  AbsRel do próprio modelo (0,20). Não muda conclusão nenhuma.")


def main():
    a = build_argparser().parse_args()
    if a.preparar:
        return preparar(a)
    if a.comparar:
        return comparar(a)
    raise SystemExit("Escolha --preparar (desktop) ou --comparar (depois da Jetson)")


if __name__ == "__main__":
    main()
