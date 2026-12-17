import sys, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from agridepth.losses import lidar_band_weights, lidar_anchor_loss, teacher_valid_mask

d = torch.tensor([[[[1.0, 3.0, 5.0, 8.0, 15.0, 40.0]]]])
for b in (0.0, 0.5, 1.0):
    w = lidar_band_weights(d, b)[0, 0, 0]
    print("balance=%.1f  pesos: %s" % (b, " ".join(f"{x:5.2f}" for x in w)))
print("  (faixas:      1m    3m    5m    8m   15m   40m)")

g = torch.Generator().manual_seed(0)
lp = torch.randn(1, 1, 8, 8, generator=g) * 0.2 + 1.0
ld = torch.rand(1, 1, 8, 8, generator=g) * 30 + 0.5
lm = torch.ones(1, 1, 8, 8)
print("\nloss uniforme  : %.5f" % lidar_anchor_loss(lp, ld, lm, balance=0.0).item())
print("loss balanceada: %.5f" % lidar_anchor_loss(lp, ld, lm, balance=1.0).item())
print("  (escalas comparaveis: a normalizacao usa a soma dos PESOS)")

t = torch.tensor([[[[2.0, 5.0, 9.0, 18.0, 40.0]]]])
for tm in (80.0, 8.0):
    m = teacher_valid_mask(t, 0.3, tm)[0, 0, 0]
    print("\nteacher_max_depth=%4.0f -> mascara %s (mantem %d/5)"
          % (tm, m.tolist(), int(m.sum())))
