"""Initial conditions built into the model as 1 + t^2 f(t) instead of being
penalised. The soft version is trained alongside it for comparison."""

import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinn_manual import init_params

torch.set_default_dtype(torch.float64)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "figures"); os.makedirs(FIGS, exist_ok=True)
DATA = os.path.join(ROOT, "data");    os.makedirs(DATA, exist_ok=True)

# Problem setup (identical to Tasks 2.5 / 2.6)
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

p_init = init_params(H=H, seed=SEED, w1_scale=30.0, b1_scale=10.0)

td = torch.tensor(t_data.reshape(-1, 1))
xd_true = torch.tensor(x_data.reshape(-1, 1))

def make_params(p):
    return [torch.tensor(np.atleast_1d(p[k]).astype(float).copy(), requires_grad=True)
            for k in ("W1", "b1", "W2", "b2")]

def net_raw(prm, t):
    W1, b1, W2, b2 = prm
    return (torch.tanh(t * W1 + b1) * W2).sum(dim=1, keepdim=True) + b2

def model_out(prm, t, hard):
    """Soft: the network itself. Hard: 1 + t^2 * network."""
    return 1.0 + t**2 * net_raw(prm, t) if hard else net_raw(prm, t)

def derivs(prm, t_np, hard):
    t = torch.tensor(np.asarray(t_np, dtype=float).reshape(-1, 1), requires_grad=True)
    x = model_out(prm, t, hard)
    xp = torch.autograd.grad(x, t, torch.ones_like(x), create_graph=True)[0]
    xpp = torch.autograd.grad(xp, t, torch.ones_like(xp), create_graph=True)[0]
    return x, xp, xpp

def losses(prm, hard):
    L_data = ((model_out(prm, td, hard) - xd_true) ** 2).mean()
    xc, xpc, xppc = derivs(prm, t_coll, hard)
    L_phys = ((xppc + C1 * xpc + C0 * xc) ** 2).mean()
    if hard:
        # L_IC removed: it is satisfied by construction
        return L_data + LAM_PHYS * L_phys, L_data, L_phys, torch.tensor(0.0)
    x0, xp0, _ = derivs(prm, np.array([0.0]), hard)
    L_ic = (x0.squeeze() - 1.0) ** 2 + xp0.squeeze() ** 2
    return L_data + LAM_PHYS * L_phys + LAM_IC * L_ic, L_data, L_phys, L_ic

def train(hard):
    prm = make_params(p_init)
    opt = torch.optim.Adam(prm, lr=LR, betas=(0.9, 0.999), eps=1e-8)
    hist = []
    for ep in range(1, EPOCHS + 1):
        opt.zero_grad()
        L, Ld, Lp, Li = losses(prm, hard)
        L.backward(); opt.step()
        if ep % 100 == 0 or ep == 1:
            hist.append((ep, L.item(), Ld.item(), Lp.item(), float(Li.detach())))
    return prm, np.array(hist), (Ld.item(), Lp.item(), float(Li.detach()))

results = {}
for name, hard in (("soft", False), ("hard", True)):
    print(f"\n=== training: {name} initial conditions ===")
    prm, hist, (Ld, Lp, Li) = train(hard)

    # inference + IC accuracy
    with torch.no_grad():
        x_pred = model_out(prm, torch.tensor(t_ref.reshape(-1, 1)), hard).numpy().ravel()
    x0, xp0, xpp0 = derivs(prm, np.array([0.0]), hard)
    ic_pos = abs(x0.item() - 1.0)
    ic_vel = abs(xp0.item() - 0.0)

    ins = t_ref <= 0.5
    ri = np.sqrt(np.mean((x_pred[ins] - x_ref[ins])**2))
    ro = np.sqrt(np.mean((x_pred[~ins] - x_ref[~ins])**2))

    results[name] = dict(hist=hist, x=x_pred, ri=ri, ro=ro,
                         ic_pos=ic_pos, ic_vel=ic_vel,
                         Ld=Ld, Lp=Lp, Li=Li, xpp0=xpp0.item())
    print(f"  L_data = {Ld:.3e}   L_phys = {Lp:.3e}   L_IC = {Li:.3e}")
    print(f"  |x(0) - 1|  = {ic_pos:.3e}")
    print(f"  |x'(0) - 0| = {ic_vel:.3e}")
    print(f"  x''(0) = {xpp0.item():.4f}   (ODE requires -500.0000)")
    print(f"  RMSE (0,0.5] = {ri:.5f}    RMSE (0.5,1) = {ro:.5f}")

print("\n--- soft vs hard ---")
print(f"{'':>6} {'|x(0)-1|':>12} {'|x\'(0)|':>12} {'RMSE in':>10} {'RMSE out':>10}")
for n in ("soft", "hard"):
    r = results[n]
    print(f"{n:>6} {r['ic_pos']:12.3e} {r['ic_vel']:12.3e} {r['ri']:10.5f} {r['ro']:10.5f}")

with open(os.path.join(DATA, "task2_7_soft_vs_hard.csv"), "w") as f:
    f.write("setting,ic_pos_err,ic_vel_err,rmse_in,rmse_out,L_data,L_phys,"
            "xpp_at_0\n")
    for n in ("soft", "hard"):
        r = results[n]
        f.write(f"{n},{r['ic_pos']:.6e},{r['ic_vel']:.6e},{r['ri']:.6f},"
                f"{r['ro']:.6f},{r['Ld']:.6e},{r['Lp']:.6e},{r['xpp0']:.4f}\n")

# Train the hard model on larger budgets to see whether the gap is just slow
# convergence rather than something the model cannot represent.
RUN_BUDGET_CHECK = True
if RUN_BUDGET_CHECK:
    print("\n=== hard IC: effect of the training budget ===")
    print(f"{'epochs':>8} {'RMSE in':>10} {'RMSE out':>10}")
    budget_rows = []
    for ep_budget in (30000, 60000, 100000):
        global EPOCHS_SAVED
        saved = EPOCHS
        globals()["EPOCHS"] = ep_budget
        prm_b, _, _ = train(hard=True)
        globals()["EPOCHS"] = saved
        with torch.no_grad():
            xb = model_out(prm_b, torch.tensor(t_ref.reshape(-1, 1)), True).numpy().ravel()
        insb = t_ref <= 0.5
        rib = np.sqrt(np.mean((xb[insb] - x_ref[insb])**2))
        rob = np.sqrt(np.mean((xb[~insb] - x_ref[~insb])**2))
        budget_rows.append((ep_budget, rib, rob))
        print(f"{ep_budget:>8} {rib:>10.5f} {rob:>10.5f}")
    np.savetxt(os.path.join(DATA, "task2_7_hard_budget.csv"), np.array(budget_rows),
               delimiter=",", header="epochs,rmse_in,rmse_out", comments="",
               fmt=["%d", "%.6f", "%.6f"])

# Plots
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].plot(t_ref, x_ref, 'k-', lw=1.6, label='analytic reference')
ax[0].plot(t_ref, results["soft"]["x"], '--', lw=1.7, color='tab:green', label='soft IC')
ax[0].plot(t_ref, results["hard"]["x"], ':', lw=2.0, color='tab:blue', label='hard IC')
ax[0].axvspan(0.5, 1.0, color='0.92')
ax[0].scatter(t_data, x_data, c='crimson', s=25, zorder=5)
ax[0].set_xlabel('time  t'); ax[0].set_ylabel('x(t)')
ax[0].set_title('Prediction over the whole interval'); ax[0].legend(fontsize=8)

zoom = t_ref <= 0.08
ax[1].plot(t_ref[zoom], x_ref[zoom], 'k-', lw=1.6, label='reference')
ax[1].plot(t_ref[zoom], results["soft"]["x"][zoom], '--', lw=1.7, color='tab:green', label='soft IC')
ax[1].plot(t_ref[zoom], results["hard"]["x"][zoom], ':', lw=2.2, color='tab:blue', label='hard IC')
ax[1].scatter([0], [1.0], c='crimson', s=45, zorder=6, label='$x(0)=1$')
ax[1].set_xlabel('time  t'); ax[1].set_ylabel('x(t)')
ax[1].set_title('Close to t = 0'); ax[1].legend(fontsize=8)

for n, c in (("soft", 'tab:green'), ("hard", 'tab:blue')):
    h = results[n]["hist"]
    ax[2].semilogy(h[:, 0], h[:, 1], color=c, label=f'{n} IC')
ax[2].set_xlabel('epoch'); ax[2].set_ylabel(r'total $\mathcal{L}$')
ax[2].set_title('Training loss'); ax[2].legend(fontsize=9); ax[2].grid(alpha=.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGS, "task2_7_hard_ic.png"), dpi=130)
print("\nsaved: figures/task2_7_hard_ic.png, data/task2_7_soft_vs_hard.csv")
