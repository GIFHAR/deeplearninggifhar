"""The same training again with torch autograd, so the two implementations can
be compared from the same starting point."""

import os
import sys
import time
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinn_manual import init_params, loss_and_grads, forward

torch.set_default_dtype(torch.float64)          # match numpy float64

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "figures"); os.makedirs(FIGS, exist_ok=True)
DATA = os.path.join(ROOT, "data");    os.makedirs(DATA, exist_ok=True)

# Identical problem setup
delta = 2.5
omega = np.sqrt(500.0 - delta**2)
def x_exact(t):
    return np.exp(-delta * t) * (np.cos(omega * t) + (delta / omega) * np.sin(omega * t))

t_data = np.linspace(0.0, 0.5, 12)[1:-1]
x_data = x_exact(t_data)
t_coll = np.linspace(0.0, 1.0, 200)
t_ref  = np.linspace(0.0, 1.0, 600)
x_ref  = x_exact(t_ref)

H, SEED = 64, 1
EPOCHS, LR = 30000, 1e-3
LAM_PHYS, LAM_IC = 1e-5, 1.0
C1, C0 = 5.0, 500.0

# the SAME initialisation used in Task 2.5
p_init = init_params(H=H, seed=SEED, w1_scale=30.0, b1_scale=10.0)

#  autograd implementation
def make_params(p):
    return [torch.tensor(np.atleast_1d(p[k]).astype(float).copy(), requires_grad=True)
            for k in ("W1", "b1", "W2", "b2")]

def net(prm, t):
    W1, b1, W2, b2 = prm
    s = torch.tanh(t * W1 + b1)              # t: (N,1) -> (N,H)
    return (s * W2).sum(dim=1, keepdim=True) + b2

def derivs(prm, t_np):
    """xhat, xhat', xhat'' -- derivatives taken by autograd w.r.t. the input."""
    t = torch.tensor(np.asarray(t_np, dtype=float).reshape(-1, 1), requires_grad=True)
    x = net(prm, t)
    xp = torch.autograd.grad(x, t, torch.ones_like(x), create_graph=True)[0]
    xpp = torch.autograd.grad(xp, t, torch.ones_like(xp), create_graph=True)[0]
    return x, xp, xpp

td = torch.tensor(t_data.reshape(-1, 1))
xd_true = torch.tensor(x_data.reshape(-1, 1))

def total_loss(prm, lam_phys=LAM_PHYS, lam_ic=LAM_IC):
    L_data = ((net(prm, td) - xd_true) ** 2).mean()
    _, _, _ = None, None, None
    xc, xpc, xppc = derivs(prm, t_coll)
    r = xppc + C1 * xpc + C0 * xc
    L_phys = (r ** 2).mean()
    x0, xp0, _ = derivs(prm, np.array([0.0]))
    L_ic = (x0.squeeze() - 1.0) ** 2 + (xp0.squeeze() - 0.0) ** 2
    return L_data + lam_phys * L_phys + lam_ic * L_ic, L_data, L_phys, L_ic

# Gradient comparison at initialisation
prm = make_params(p_init)
L, Ld, Lp, Li = total_loss(prm)
g_auto = torch.autograd.grad(L, prm)
_, g_man = loss_and_grads(p_init, t_data, x_data, t_coll, LAM_PHYS, LAM_IC)

print("Losses at initialisation (autograd):")
print(f"  data = {Ld.item():.6e}   phys = {Lp.item():.6e}   ic = {Li.item():.6e}")

print("\nRelative gradient error, hand-derived vs autograd, at initialisation")
print(f"{'block':>6} {'||g_man-g_auto||/||g_auto||':>30} {'max elementwise rel':>22}")
rows = []
for i, key in enumerate(("W1", "b1", "W2", "b2")):
    ga = g_auto[i].detach().numpy().ravel()
    gm = np.atleast_1d(g_man[key]).astype(float).ravel()
    l2 = np.linalg.norm(gm - ga) / max(np.linalg.norm(ga), 1e-300)
    mx = (np.abs(gm - ga) / np.maximum(np.abs(ga), 1e-300)).max()
    rows.append((key, l2, mx))
    print(f"{key:>6} {l2:>30.3e} {mx:>22.3e}")
with open(os.path.join(DATA, "task2_6_grad_comparison.csv"), "w") as f:
    f.write("block,rel_l2_error,max_elementwise_rel_error\n")
    for k, a, b in rows:
        f.write(f"{k},{a:.6e},{b:.6e}\n")

# Train with autograd
print(f"\n=== training with autograd (lambda_phys = {LAM_PHYS:g}) ===")
prm = make_params(p_init)
opt = torch.optim.Adam(prm, lr=LR, betas=(0.9, 0.999), eps=1e-8)
hist_auto = []
t0 = time.time()
for ep in range(1, EPOCHS + 1):
    opt.zero_grad()
    L, Ld, Lp, Li = total_loss(prm)
    # Task 2.6 asks for torch.autograd.grad on the parameters, so the
    # gradients are requested explicitly and placed on .grad for Adam.
    grads = torch.autograd.grad(L, prm)
    for prm_i, g_i in zip(prm, grads):
        prm_i.grad = g_i
    opt.step()
    if ep % 100 == 0 or ep == 1:
        hist_auto.append((ep, L.item(), Ld.item(), Lp.item(), Li.item()))
time_auto = time.time() - t0
hist_auto = np.array(hist_auto)
print(f"  L_data = {Ld.item():.3e}  L_phys = {Lp.item():.3e}  L_IC = {Li.item():.3e}")
print(f"  wall time: {time_auto:.1f} s")

with torch.no_grad():
    x_auto = net(prm, torch.tensor(t_ref.reshape(-1, 1))).numpy().ravel()

# Train with manual gradients (same setup)
print(f"\n=== training with hand-derived gradients (same setup) ===")
def adam_manual(p0, lam_phys, lam_ic, epochs=EPOCHS, lr=LR):
    p = {k: np.atleast_1d(v).astype(float).copy() for k, v in p0.items()}
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist = []
    for t in range(1, epochs + 1):
        Lo, G = loss_and_grads(p, t_data, x_data, t_coll, lam_phys, lam_ic)
        for k in p:
            g = np.atleast_1d(G[k]).astype(float)
            m[k] = b1 * m[k] + (1 - b1) * g
            v[k] = b2 * v[k] + (1 - b2) * g * g
            p[k] -= lr * (m[k] / (1 - b1**t)) / (np.sqrt(v[k] / (1 - b2**t)) + eps)
        if t % 100 == 0 or t == 1:
            hist.append((t, Lo["total"], Lo["data"], Lo["phys"], Lo["ic"]))
    return p, np.array(hist), Lo

t0 = time.time()
p_man, hist_man, Lman = adam_manual(p_init, LAM_PHYS, LAM_IC)
time_man = time.time() - t0
x_man, _, _, _ = forward(p_man, t_ref)
print(f"  L_data = {Lman['data']:.3e}  L_phys = {Lman['phys']:.3e}  L_IC = {Lman['ic']:.3e}")
print(f"  wall time: {time_man:.1f} s")

# Final comparison
ins = t_ref <= 0.5
def rmse(x):
    return (np.sqrt(np.mean((x[ins] - x_ref[ins])**2)),
            np.sqrt(np.mean((x[~ins] - x_ref[~ins])**2)))
ri_m, ro_m = rmse(x_man)
ri_a, ro_a = rmse(x_auto)
print("\n--- final performance ---")
print(f"{'impl':>10} {'RMSE in':>10} {'RMSE out':>10} {'time (s)':>10}")
print(f"{'manual':>10} {ri_m:10.5f} {ro_m:10.5f} {time_man:10.1f}")
print(f"{'autograd':>10} {ri_a:10.5f} {ro_a:10.5f} {time_auto:10.1f}")
print(f"\nmax |x_manual - x_autograd| over (0,1): {np.abs(x_man - x_auto).max():.3e}")

# Worst W1 entry, to show the elementwise column is dominated by tiny gradients
ga_W1 = g_auto[0].detach().numpy().ravel()
gm_W1 = np.atleast_1d(g_man["W1"]).astype(float).ravel()
rel_W1 = np.abs(gm_W1 - ga_W1) / np.maximum(np.abs(ga_W1), 1e-300)
w = int(np.argmax(rel_W1))
with open(os.path.join(DATA, "task2_6_run_summary.csv"), "w") as f:
    f.write("quantity,value\n")
    f.write(f"rmse_out_manual,{ro_m:.6f}\n")
    f.write(f"rmse_out_autograd,{ro_a:.6f}\n")
    f.write(f"max_pred_difference,{np.abs(x_man - x_auto).max():.6e}\n")
    f.write(f"wall_time_manual_s,{time_man:.1f}\n")
    f.write(f"wall_time_autograd_s,{time_auto:.1f}\n")
    f.write(f"W1_worst_entry_gradient,{abs(ga_W1[w]):.6e}\n")
    f.write(f"W1_median_gradient,{np.median(np.abs(ga_W1)):.6e}\n")
    f.write(f"W1_max_abs_error,{np.abs(gm_W1 - ga_W1).max():.6e}\n")
print("saved: data/task2_6_run_summary.csv")

# Plots
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].plot(t_ref, x_ref, 'k-', lw=1.6, label='analytic reference')
ax[0].plot(t_ref, x_man, '--', lw=1.8, color='tab:green', label='manual gradients')
ax[0].plot(t_ref, x_auto, ':', lw=2.0, color='tab:red', label='autograd')
ax[0].axvspan(0.5, 1.0, color='0.92')
ax[0].scatter(t_data, x_data, c='crimson', s=25, zorder=5)
ax[0].set_xlabel('time  t'); ax[0].set_ylabel('x(t)')
ax[0].set_title('Both implementations give the same curve')
ax[0].legend(fontsize=8)

ax[1].semilogy(hist_man[:, 0], hist_man[:, 1], color='tab:green', label='manual')
ax[1].semilogy(hist_auto[:, 0], hist_auto[:, 1], ':', color='tab:red', label='autograd')
ax[1].set_xlabel('epoch'); ax[1].set_ylabel(r'total $\mathcal{L}$')
ax[1].set_title('Training loss'); ax[1].legend(fontsize=9); ax[1].grid(alpha=.3)

ax[2].semilogy(hist_man[:, 0], np.abs(hist_man[:, 1] - hist_auto[:, 1]) /
               np.maximum(np.abs(hist_auto[:, 1]), 1e-300), color='tab:purple')
ax[2].set_xlabel('epoch'); ax[2].set_ylabel('relative difference in total loss')
ax[2].set_title('Difference between the two runs'); ax[2].grid(alpha=.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGS, "task2_6_autograd.png"), dpi=130)
print("\nsaved: figures/task2_6_autograd.png, data/task2_6_grad_comparison.csv")
