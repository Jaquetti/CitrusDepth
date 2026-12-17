import math, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import torch
from agridepth.losses import compute_losses, sky_floor_loss

sky = torch.zeros(1, 1, 16, 16); sky[:, :, :4, :] = 1.0     # 25% de ceu
for d in [3.12, 10.0, 29.9, 30.0, 60.0]:
    lp = torch.full((1, 1, 16, 16), math.log(d), requires_grad=True)
    L = sky_floor_loss(lp, sky, floor_m=30.0)
    L.backward()
    g = lp.grad
    n_grad = int((g.abs() > 0).sum())
    print("ceu a %5.1f m -> loss=%.5f  pixels com gradiente=%3d/%d  (so os de ceu=%d)"
          % (d, L.item(), n_grad, g.numel(), int(sky.sum())))

# sem mascara de ceu o termo tem de ser exatamente zero
lp = torch.full((1, 1, 16, 16), math.log(1.0))
print("\nsky_mask=None -> %.1f (tem de ser 0.0)" % sky_floor_loss(lp, None).item())

# integracao: aparece em compute_losses e respeita o peso
lt = torch.zeros(1, 1, 16, 16)
m = torch.ones(1, 1, 16, 16)
lp = torch.full((1, 1, 16, 16), math.log(2.0), requires_grad=True)
w = {"log_l1": 1.0, "silog": 0.0, "grad": 0.0, "sky_floor": 0.1}
tot, terms = compute_losses(lp, torch.zeros(1, 3, 16, 16), lt, m, w, sky_mask=sky)
print("compute_losses: termo sky_floor=%.5f  contribuicao=%.5f (peso 0.1)"
      % (terms["sky_floor"].item(), 0.1 * terms["sky_floor"].item()))
w0 = dict(w, sky_floor=0.0)
_, t0 = compute_losses(lp, torch.zeros(1, 3, 16, 16), lt, m, w0, sky_mask=sky)
print("com peso 0        : termo=%.1f (nao deve nem ser calculado)" % t0["sky_floor"].item())
