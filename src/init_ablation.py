"""Initialisation-scale ablation for both problems.

Backs the two numbers quoted in the report: the oscillator needs a wide
first layer to pick up the oscillation, while the same trick hurts the
three-layer heat network. Everything except the initialisation is held
fixed within each half.
"""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinn_manual import init_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data"); os.makedirs(DATA, exist_ok=True)

rows = []

# --- Oscillator: first-layer scale, strong physics -------------------------
import task2_5_train_manual as osc

print("oscillator, strong physics, seed 1, 30000 epochs")
for label, w1s, b1s in (("(1, 1)", 1.0, 1.0), ("(30, 10)", 30.0, 10.0)):
    p0 = init_params(H=osc.H, seed=osc.SEED, w1_scale=w1s, b1_scale=b1s)
    p, _, _ = osc.adam_manual(p0, osc.LAM_STRONG, osc.LAM_IC,
                              record_every=10 ** 9)
    _, r_in, r_out = osc.evaluate(p)
    print(f"  (sd W1, sd b1) = {label}: RMSE in = {r_in:.4f}  "
          f"RMSE (0.5,1) = {r_out:.4f}")
    rows.append(("oscillator", f"W1_sd_{w1s:g}_b1_sd_{b1s:g}", r_out))

# --- Heat equation, mode 5: default init against frequency-scaled ---------
import task3_heat as heat

def train_mode5(freq_init):
    """One heat run for n=5. freq_init scales the first layer to the mode
    frequency, which is what helped the shallow oscillator network."""
    torch.manual_seed(heat.SEED)
    net = heat.make_net()
    if freq_init:
        with torch.no_grad():
            first = net[0]
            first.weight.normal_(0.0, 5 * np.pi)   # sd = 5*pi
            first.bias.normal_(0.0, 1.0)           # sd = 1
    coll, ic, xi, bc0, bcL = heat.build_points()
    opt = torch.optim.Adam(net.parameters(), lr=heat.LR)
    ic_target = torch.sin(5 * np.pi * xi / heat.L)
    g = coll.clone().requires_grad_(True)
    for _ in range(heat.EPOCHS):
        opt.zero_grad()
        u = net(g)
        du = torch.autograd.grad(u, g, torch.ones_like(u), create_graph=True)[0]
        u_x, u_t = du[:, 0:1], du[:, 1:2]
        u_xx = torch.autograd.grad(u_x, g, torch.ones_like(u_x),
                                   create_graph=True)[0][:, 0:1]
        loss = (((u_t - heat.ALPHA * u_xx) ** 2).mean()
                + ((net(ic) - ic_target) ** 2).mean()
                + (net(bc0) ** 2).mean() + (net(bcL) ** 2).mean())
        loss.backward()
        opt.step()
    return heat.evaluate(net, 5)[0]

print("\nheat equation, mode 5, seed 0, 4000 epochs")
for label, flag in (("pytorch_default", False),
                    ("W1_sd_5pi_b1_sd_1", True)):
    rel = train_mode5(flag)
    print(f"  {label}: relative L2 = {rel:.4e}")
    rows.append(("heat_n5", label, rel))

with open(os.path.join(DATA, "init_ablation.csv"), "w") as f:
    f.write("experiment,initialisation,error\n")
    for a, b, c in rows:
        f.write(f"{a},{b},{c:.6e}\n")
print("\nsaved: data/init_ablation.csv")
