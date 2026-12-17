import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from agridepth.metrics import (METRIC_NAMES, accumulate_image_stats,
                               compute_depth_metrics, metrics_from_image_stats)

g = torch.Generator().manual_seed(0)
B, H, W = 7, 48, 64
gt = torch.rand(B, 1, H, W, generator=g) * 18 + 0.5
pred = gt * torch.exp(torch.randn(B, 1, H, W, generator=g) * 0.25)
mask = torch.rand(B, 1, H, W, generator=g) < 0.35
mask[3] = False
mask[3, 0, 0, :5] = True          # imagem com <10 validos -> deve ser pulada

st = accumulate_image_stats(pred, gt, mask)
novo = metrics_from_image_stats(st)

per = []
for i in range(B):
    gt_i = np.where(mask[i, 0].numpy(), gt[i, 0].numpy(), np.nan)
    m = compute_depth_metrics(pred[i, 0].numpy(), gt_i, min_depth=0.0, max_depth=1e9)
    if np.isfinite(m["AbsRel"]):
        per.append(m)
ref = {k: float(np.mean([p[k] for p in per])) for k in METRIC_NAMES}

print("imagens contadas: novo=%d  eval=%d  (de %d, uma com <10 px validos)"
      % (int(st[0]), len(per), B))
print("%-10s%18s%16s%12s" % ("metrica", "validate (novo)", "eval_with_gt", "delta"))
ok = True
for k in METRIC_NAMES:
    d = abs(novo[k] - ref[k])
    ok = ok and d < 1e-9
    print("%-10s%18.10f%16.10f%12.2e" % (k, novo[k], ref[k], d))
print("\nIDENTICAS" if ok else "\nDIVERGEM")
