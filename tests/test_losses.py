import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import torch
from agridepth.losses import (gradient_loss_log, lidar_gradient_loss,
                              multiscale_log_l1, silog_loss_from_log)

g = torch.Generator().manual_seed(1)
B, H, W = 2, 64, 96
log_t = torch.randn(B, 1, H, W, generator=g) * 0.4 + 1.0
log_p = log_t + torch.randn(B, 1, H, W, generator=g) * 0.1

# ── 1. vazamento de ceu no half-res ──
mask = torch.ones(B, 1, H, W)
mask[:, :, :20, :] = 0.0                      # "ceu" no topo
log_t_sky = log_t.clone()
base = multiscale_log_l1(log_p, log_t_sky, mask).item()
log_t_sky[:, :, :20, :] += 5.0                # perturba SO o ceu
pert = multiscale_log_l1(log_p, log_t_sky, mask).item()
print("1. perturbar so o ceu (+5 em log) muda a logL1 em: %.3e" % abs(pert - base))
print("   (com o limiar antigo de 0.5 isto era nao-nulo)")

# ── 2. gradiente do silog quando var == 0 ──
lp = torch.full((1, 1, 8, 8), 2.0, requires_grad=True)
lt = torch.full((1, 1, 8, 8), 1.0)
m = torch.ones(1, 1, 8, 8)
loss = silog_loss_from_log(lp, lt, m)          # erro constante -> var == 0
loss.backward()
gr = lp.grad
print("2. silog com erro constante: forward=%.3e  grad finito=%s  max|grad|=%.3e"
      % (loss.item(), bool(torch.isfinite(gr).all()), gr.abs().max().item()))

# ── 3. escala do lidar_grad vs grad denso ──
lid = torch.exp(log_t)
lm = (torch.rand(B, 1, H, W, generator=g) < 0.5).float()
dense = gradient_loss_log(log_p, log_t, lm).item()
sparse = lidar_gradient_loss(log_p, lid, lm).item()
print("3. grad denso=%.6f  lidar_grad=%.6f  razao=%.4f  (antes era ~2.0)"
      % (dense, sparse, sparse / dense))
