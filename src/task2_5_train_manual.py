"""Trains the PINN on the hand-derived gradients, weak against strong physics
weight. Adam is written out here so that no autograd is involved."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinn_manual import init_params, loss_and_grads, forward

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "figures"); os.makedirs(FIGS, exist_ok=True)
DATA = os.path.join(ROOT, "data");    os.makedirs(DATA, exist_ok=True)

RUN_SWEEP = False          # set False to skip the lambda sweep (faster)

# Problem setup
delta = 2.5
omega = np.sqrt(500.0 - delta**2)

def x_exact(t):
    return np.exp(-delta * t) * (np.cos(omega * t) + (delta / omega) * np.sin(omega * t))

t_data = np.linspace(0.0, 0.5, 12)[1:-1]      # 10 labelled points in (0, 0.5)
x_data = x_exact(t_data)
t_coll = np.linspace(0.0, 1.0, 200)           # 200 unlabelled collocation points
t_ref = np.linspace(0.0, 1.0, 600)
x_ref = x_exact(t_ref)

H, SEED = 64, 1
EPOCHS, LR = 30000, 1e-3
LAM_IC = 1.0
LAM_WEAK, LAM_STRONG = 1e-8, 1e-5

def adam_manual(p0, lam_phys, lam_ic, epochs=EPOCHS, lr=LR, record_every=100):
    """Adam on the hand-derived gradients. Adam is first order, its second
    moment is an average of squared gradients and not curvature."""
    p = {k: np.atleast_1d(v).astype(float).copy() for k, v in p0.items()}
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist = []
    for t in range(1, epochs + 1):
        L, G = loss_and_grads(p, t_data, x_data, t_coll, lam_phys, lam_ic)
        for k in p:
            g = np.atleast_1d(G[k]).astype(float)
            m[k] = b1 * m[k] + (1 - b1) * g
            v[k] = b2 * v[k] + (1 - b2) * g * g
            p[k] -= lr * (m[k] / (1 - b1**t)) / (np.sqrt(v[k] / (1 - b2**t)) + eps)
        if t % record_every == 0 or t == 1:
            hist.append((t, L["total"], L["data"], L["phys"], L["ic"]))
    return p, np.array(hist), L

def evaluate(p):
    x, _, _, _ = forward(p, t_ref)
    inside = t_ref <= 0.5
    return (x,
            np.sqrt(np.mean((x[inside] - x_ref[inside])**2)),
            np.sqrt(np.mean((x[~inside] - x_ref[~inside])**2)))

if __name__ == "__main__":
    # Train weak and strong
    p_init = init_params(H=H, seed=SEED, w1_scale=30.0, b1_scale=10.0)
    np.savez(os.path.join(DATA, "init_params.npz"), **p_init)   # reused in Task 2.6

    # Loss terms at initialisation, quoted in the report to motivate the
    # scale of lambda_phys
    L0, _ = loss_and_grads(p_init, t_data, x_data, t_coll, 1.0, LAM_IC)
    print(f"at initialisation: L_data = {L0['data']:.4e}  "
          f"L_phys = {L0['phys']:.4e}  L_IC = {L0['ic']:.4e}  "
          f"ratio = {L0['phys']/L0['data']:.3e}")
    with open(os.path.join(DATA, "task2_5_initial_losses.csv"), "w") as f:
        f.write("quantity,value\n")
        f.write(f"L_data,{L0['data']:.6e}\n")
        f.write(f"L_phys,{L0['phys']:.6e}\n")
        f.write(f"L_IC,{L0['ic']:.6e}\n")
        f.write(f"ratio_phys_over_data,{L0['phys']/L0['data']:.6e}\n")

    results = {}
    for name, lam in (("weak", LAM_WEAK), ("strong", LAM_STRONG)):
        print(f"\n=== training with {name} physics regularisation "
              f"(lambda_phys = {lam:g}) ===")
        p, hist, L = adam_manual(p_init, lam, LAM_IC)
        x_pred, rmse_in, rmse_out = evaluate(p)
        results[name] = dict(p=p, hist=hist, L=L, x=x_pred,
                             rmse_in=rmse_in, rmse_out=rmse_out, lam=lam)
        print(f"  L_data = {L['data']:.3e}   L_phys = {L['phys']:.3e}   L_IC = {L['ic']:.3e}")
        print(f"  RMSE (0,0.5] = {rmse_in:.4f}    RMSE (0.5,1) = {rmse_out:.4f}")
        np.savez(os.path.join(DATA, f"params_manual_{name}.npz"), **p)

    print("\n--- summary ---")
    print(f"{'setting':>8} {'lam_phys':>10} {'RMSE in':>9} {'RMSE out':>9}")
    for name in ("weak", "strong"):
        r = results[name]
        print(f"{name:>8} {r['lam']:10.0e} {r['rmse_in']:9.4f} {r['rmse_out']:9.4f}")

    # Lambda sweep (evidence for the choice)
    if RUN_SWEEP:
        print("\n=== lambda_phys sweep ===")
        rows = []
        for lam in (0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            p, _, L = adam_manual(p_init, lam, LAM_IC, record_every=10**9)
            _, ri, ro = evaluate(p)
            rows.append((lam, L["data"], L["phys"], L["ic"], ri, ro))
            print(f"  lambda={lam:8.0e}  L_data={L['data']:.2e}  "
                  f"RMSE in={ri:.4f}  out={ro:.4f}")
        np.savetxt(os.path.join(DATA, "task2_5_lambda_sweep.csv"), np.array(rows),
                   delimiter=",", comments="",
                   header="lambda_phys,L_data,L_phys,L_IC,rmse_in,rmse_out",
                   fmt="%.1e,%.4e,%.4e,%.4e,%.5f,%.5f")

    # Plots
    fig, ax = plt.subplots(1, 4, figsize=(19, 3.6))

    for col, name in enumerate(("weak", "strong")):
        r = results[name]
        a = ax[col]
        a.plot(t_ref, x_ref, 'k-', lw=1.5, label='analytic reference')
        a.plot(t_ref, r["x"], '--', lw=1.8,
               color='tab:orange' if name == 'weak' else 'tab:green',
               label=f'PINN ({name})')
        a.axvspan(0.5, 1.0, color='0.92')
        a.scatter(t_data, x_data, c='crimson', s=28, zorder=5, label='training data')
        a.axhline(0, color='0.7', lw=.6)
        a.set_title(f'{name} physics  ($\\lambda_{{phys}}={r["lam"]:g}$)  '
                    f'RMSE$_{{(0.5,1)}}$ = {r["rmse_out"]:.4f}')
        a.set_xlabel('time  t'); a.set_ylabel('x(t)'); a.legend(fontsize=8)

        h = r["hist"]
        b = ax[2 + col]
        b.semilogy(h[:, 0], h[:, 2], label=r'$\mathcal{L}_{data}$')
        b.semilogy(h[:, 0], h[:, 3], label=r'$\mathcal{L}_{phys}$')
        b.semilogy(h[:, 0], h[:, 4], label=r'$\mathcal{L}_{IC}$')
        b.semilogy(h[:, 0], h[:, 1], 'k--', lw=1, label=r'total $\mathcal{L}$')
        b.set_xlabel('epoch'); b.set_ylabel('loss'); b.legend(fontsize=8)
        b.set_title(f'Loss terms, {name} physics'); b.grid(alpha=.3, which='both')

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "task2_5_pinn_manual.png"), dpi=130)
    print("\nsaved: figures/task2_5_pinn_manual.png")
