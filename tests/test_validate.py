import json
import sys
from pathlib import Path

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader

from agridepth.data import DepthDataset
from agridepth.metrics import compute_depth_metrics, METRIC_NAMES
from agridepth.model import build_model
from agridepth.train_utils import validate

sp = json.load(open("depth_dataset/splits.json"))
val = [Path("depth_dataset/rgb") / f"{s}.png" for s in sp["splits"]["val"][:24]]
ds = DepthDataset(val, Path("da3_cache_720p_aligned"), 480, 640,
                  lidar_depth_dir=Path("depth_dataset/depth"),
                  lidar_mask_dir=Path("depth_dataset/mask"),
                  sky_mask_dir=Path("sky_masks"), augment=False)
dl = DataLoader(ds, batch_size=4, num_workers=4, shuffle=False)

dev = torch.device("cuda")
model = build_model("mobilenetv4_conv_medium", pretrained=False).to(dev).eval()
w = {"log_l1": 1.0, "silog": 0.0, "grad": 0.35, "smooth": 0.0, "cons": 0.0,
     "lidar": 1.0, "lidar_grad": 0.0, "lidar_scale": 0.5}

out = validate(model, dl, dev, w, min_depth=0.3, max_depth=80.0,
               use_lidar=True, fp16=False, grad_scales=4)
print("validate() devolveu:")
for k in sorted(out):
    print("  %-16s %.6f" % (k, out[k]))

# referencia independente: metrica por imagem + media, como eval_with_gt.py
per = []
with torch.no_grad():
    for b in dl:
        pred = torch.exp(model(b["rgb"].to(dev))).float().cpu().numpy()
        ld = b["lidar_depth"].numpy()
        lm = b["lidar_mask"].numpy()
        for i in range(pred.shape[0]):
            gt = np.where(lm[i, 0] > 0.5, ld[i, 0], np.nan)
            m = compute_depth_metrics(pred[i, 0], gt, min_depth=0.3, max_depth=80.0)
            if np.isfinite(m["AbsRel"]):
                per.append(m)
ref = {k: float(np.mean([p[k] for p in per])) for k in METRIC_NAMES}
print("\nreferencia por imagem (n=%d imagens, validate contou %d):"
      % (len(per), int(out["val_n_img"])))
ok = True
for k in METRIC_NAMES:
    d = abs(out["val_" + k] - ref[k])
    ok = ok and d < 1e-6
    print("  %-10s validate=%14.8f  ref=%14.8f  delta=%.2e" % (k, out["val_" + k], ref[k], d))
print("\nCONFEREM" if ok else "\nDIVERGEM")
