#!/usr/bin/env python3
"""
Exporta um checkpoint AgriDepth para ONNX.

A arquitetura vem de `agridepth/model.py` — a mesma do treino e da avaliação.

Uso:
  # log-depth (recomendado para Jetson)
  python export_onnx.py --checkpoint best.pt --out agridepth_720p.onnx \
      --h 720 --w 1280

  # depth métrico em metros diretamente
  python export_onnx.py --checkpoint best.pt --out agridepth_720p_metric.onnx \
      --h 720 --w 1280 --metric --simplify

Por padrão a saída é log-depth: depth_m = exp(output).

Latência medida (Jetson Xavier NX, entrada 360×640):
  FP32: ~27.5 ms/frame (~36 FPS)
  FP16: ~24.1 ms/frame (~41 FPS)
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agridepth.model import build_model, count_parameters, load_student_weights


class AgriDepthMetric(nn.Module):
    """Envolve o modelo para emitir profundidade em metros em vez de log-depth."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.exp(self.model(x))


def main():
    ap = argparse.ArgumentParser(description="Exporta AgriDepth para ONNX")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Caminho do best.pt")
    ap.add_argument("--out", type=Path, default=None, help="Saída .onnx")
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--metric", action="store_true",
                    help="Saída em metros em vez de log-depth")
    ap.add_argument("--simplify", action="store_true",
                    help="Roda o onnx-simplifier (pip install onnxsim)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--dynamic", action="store_true", help="Eixos H/W dinâmicos")
    ap.add_argument("--encoder", type=str, default="mobilenetv3_large_100",
                    help="Encoder timm do checkpoint.")
    ap.add_argument("--weights", type=str, default="model", choices=["model", "ema"],
                    help="Quais pesos exportar. Use o mesmo valor da avaliação.")
    args = ap.parse_args()

    out_path = args.out or args.checkpoint.with_suffix(".onnx")
    device = torch.device("cpu")

    print(f"Carregando checkpoint: {args.checkpoint} (weights={args.weights})")
    model = build_model(args.encoder, pretrained=False)
    load_student_weights(model, args.checkpoint, device=device, weights=args.weights)

    if args.metric:
        model = AgriDepthMetric(model)
        print("  → Saída: profundidade métrica (metros)")
    else:
        print("  → Saída: log-depth (use exp() para metros)")
    model.eval()

    print(f"  → Parâmetros: {count_parameters(model) / 1e6:.2f}M")

    dummy = torch.randn(1, 3, args.h, args.w)
    with torch.no_grad():
        out = model(dummy)
    print(f"  → Entrada: {list(dummy.shape)}")
    print(f"  → Saída:   {list(out.shape)}")

    dynamic_axes = None
    if args.dynamic:
        dynamic_axes = {
            "image": {0: "batch", 2: "height", 3: "width"},
            "depth": {0: "batch", 2: "height", 3: "width"},
        }

    print(f"Exportando ONNX (opset {args.opset})...")
    torch.onnx.export(
        model, dummy, str(out_path),
        opset_version=args.opset,
        input_names=["image"], output_names=["depth"],
        dynamic_axes=dynamic_axes, do_constant_folding=True,
    )
    print(f"  → Salvo: {out_path}")

    if args.simplify:
        try:
            import onnx
            from onnxsim import simplify
            print("Simplificando...")
            model_simplified, ok = simplify(onnx.load(str(out_path)))
            if ok:
                onnx.save(model_simplified, str(out_path))
                print(f"  → Simplificado: {out_path}")
            else:
                print("  ⚠ Simplificação falhou, mantendo o original")
        except ImportError:
            print("  ⚠ onnxsim não instalado (pip install onnxsim)")

    print(f"  → Tamanho: {out_path.stat().st_size / (1024 * 1024):.1f} MB")
    print("✅ Concluído.")


if __name__ == "__main__":
    main()
