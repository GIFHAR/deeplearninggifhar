"""Checks the hand-derived gradients against central differences before any
training. W1 is the block the task asks for, the others are checked too."""

import os
import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinn_manual import init_params, loss_and_grads

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "figures"); os.makedirs(FIGS, exist_ok=True)
DATA = os.path.join(ROOT, "data");    os.makedirs(DATA, exist_ok=True)

# Fixed problem setup
delta = 2.5
omega = np.sqrt(500.0 - delta**2)

def x_exact(t):
    return np.exp(-delta * t) * (np.cos(omega * t) + (delta / omega) * np.sin(omega * t))

t_data = np.linspace(0.0, 0.5, 12)[1:-1]          # the 10 labelled points
x_data = x_exact(t_data)
t_coll = np.linspace(0.0, 1.0, 200)               # collocation points, no labels

H, SEED = 16, 3
LAM_PHYS, LAM_IC = 1.0, 1.0
EPS = 1e-5

params = init_params(H=H, seed=SEED)              # randomly initialised network

def finite_diff(p, key, eps=EPS):
    """Central differences for every element of parameter block `key`."""
    base = np.atleast_1d(p[key]).astype(float).copy()
    fd = np.zeros_like(base)
    for i in range(base.size):
        pert = base.copy()
        pert[i] = base[i] + eps
        pp = dict(p); pp[key] = pert.reshape(p[key].shape) if p[key].shape else pert[0]
        Lp, _ = loss_and_grads(pp, t_data, x_data, t_coll, LAM_PHYS, LAM_IC)

        pert[i] = base[i] - eps
        pm = dict(p); pm[key] = pert.reshape(p[key].shape) if p[key].shape else pert[0]
        Lm, _ = loss_and_grads(pm, t_data, x_data, t_coll, LAM_PHYS, LAM_IC)

        fd[i] = (Lp["total"] - Lm["total"]) / (2.0 * eps)
    return fd

losses, grads = loss_and_grads(params, t_data, x_data, t_coll, LAM_PHYS, LAM_IC)
print("Losses at initialisation:")
for k, v in losses.items():
    print(f"  {k:6s} = {v:.6e}")

# Required check: W^(1)
an_W1 = np.atleast_1d(grads["W1"])
fd_W1 = finite_diff(params, "W1")
abs_W1 = np.abs(an_W1 - fd_W1)
rel_W1 = abs_W1 / np.maximum(np.abs(fd_W1), 1e-300)

print(f"\nW^(1) gradient check  (eps = {EPS:g}, H = {H})")
print(f"{'i':>3} {'analytic':>16} {'finite diff':>16} {'abs err':>12} {'rel err':>11}")
for i in range(an_W1.size):
    print(f"{i:>3} {an_W1[i]:>16.8e} {fd_W1[i]:>16.8e} {abs_W1[i]:>12.3e} {rel_W1[i]:>11.3e}")
print(f"\n  max abs error : {abs_W1.max():.3e}")
print(f"  max rel error : {rel_W1.max():.3e}")

np.savetxt(os.path.join(DATA, "task2_4_gradcheck_W1.csv"),
           np.column_stack([np.arange(an_W1.size), an_W1, fd_W1, abs_W1, rel_W1]),
           delimiter=",", header="i,analytic,finite_diff,abs_err,rel_err",
           comments="", fmt=["%d", "%.10e", "%.10e", "%.3e", "%.3e"])

# Additional check: all other blocks
print("\nAdditional check (all parameter groups):")
summary = {}
for key in ("W1", "b1", "W2", "b2"):
    an = np.atleast_1d(grads[key]); fd = finite_diff(params, key)
    rel = np.abs(an - fd) / np.maximum(np.abs(fd), 1e-300)
    summary[key] = (np.abs(an - fd).max(), rel.max())
    print(f"  {key:3s}  max abs {summary[key][0]:.3e}   max rel {summary[key][1]:.3e}")
with open(os.path.join(DATA, "task2_4_gradcheck_blocks.csv"), "w") as f:
    f.write("block,max_abs_error,max_rel_error\n")
    for key in ("W1", "b1", "W2", "b2"):
        f.write(f"{key},{summary[key][0]:.6e},{summary[key][1]:.6e}\n")
print("saved: data/task2_4_gradcheck_blocks.csv")

# Epsilon sweep (why 1e-5 is a good choice)
eps_list = np.logspace(-11, -1, 11)
sweep = []
for e in eps_list:
    fd = finite_diff(params, "W1", eps=e)
    sweep.append((np.abs(an_W1 - fd) / np.maximum(np.abs(fd), 1e-300)).max())
sweep = np.array(sweep)

# Plots
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

lim = [min(an_W1.min(), fd_W1.min()), max(an_W1.max(), fd_W1.max())]
ax[0].plot(lim, lim, '-', color='0.75', lw=1, label='y = x')
ax[0].scatter(fd_W1, an_W1, c='tab:purple', s=45, zorder=4)
ax[0].set_xlabel('finite-difference gradient'); ax[0].set_ylabel('analytic gradient')
ax[0].set_title(f'$W^{{(1)}}$ gradients agree  (max rel. err {rel_W1.max():.1e})')
ax[0].legend(fontsize=9); ax[0].grid(alpha=.3)

ax[1].loglog(eps_list, sweep, 'o-', color='tab:purple')
ax[1].axvline(EPS, color='crimson', ls='--', lw=1, label=r'$\varepsilon=10^{-5}$')
ax[1].set_xlabel(r'step size $\varepsilon$')
ax[1].set_ylabel('max relative error on $W^{(1)}$')
ax[1].set_title('Step size trade-off')
ax[1].legend(fontsize=9); ax[1].grid(alpha=.3, which='both')

plt.tight_layout()
plt.savefig(os.path.join(FIGS, "task2_4_gradcheck.png"), dpi=130)
print("\nsaved: figures/task2_4_gradcheck.png, data/task2_4_gradcheck_W1.csv")
