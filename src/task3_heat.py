"""PINN for the 1D heat equation u_t = alpha u_xx on [0,1] x [0,1].

The five cases are five initial profiles, sin(n pi x / L) for n = 1..5. Each
one has an exact solution, satisfies the zero boundaries, and decays like
n^2, so the cases differ by more than amplitude. alpha = 0.01 keeps all five
decaying visibly inside the time window.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "figures"); os.makedirs(FIGS, exist_ok=True)
DATA = os.path.join(ROOT, "data");    os.makedirs(DATA, exist_ok=True)

# Problem constants
ALPHA, L, T = 0.01, 1.0, 1.0
MODES = [1, 2, 3, 4, 5]

# Training settings (equal budget for every mode)
H, DEPTH = 48, 3
EPOCHS, LR, SEED = 4000, 1e-3, 0
NX_COLL, NT_COLL = 60, 60      # collocation grid
N_IC, N_BC = 200, 200

def u_exact(x, t, n):
    """Closed-form solution for the initial profile sin(n*pi*x/L)."""
    return np.sin(n * np.pi * x / L) * np.exp(-ALPHA * (n * np.pi / L) ** 2 * t)

def make_net():
    layers = [nn.Linear(2, H), nn.Tanh()]
    for _ in range(DEPTH - 1):
        layers += [nn.Linear(H, H), nn.Tanh()]
    layers += [nn.Linear(H, 1)]
    return nn.Sequential(*layers)

# Loss is L_pde + L_ic + L_bc, each a mean of squares. No data term here,
# this is a plain forward solve.

def build_points():
    xs = torch.linspace(0, L, NX_COLL)
    ts = torch.linspace(0, T, NT_COLL)
    X, Tt = torch.meshgrid(xs, ts, indexing="ij")
    coll = torch.stack([X.reshape(-1), Tt.reshape(-1)], dim=1)

    xi = torch.linspace(0, L, N_IC).reshape(-1, 1)
    ic = torch.cat([xi, torch.zeros_like(xi)], dim=1)

    tb = torch.linspace(0, T, N_BC).reshape(-1, 1)
    bc0 = torch.cat([torch.zeros_like(tb), tb], dim=1)
    bcL = torch.cat([torch.full_like(tb, L), tb], dim=1)
    return coll, ic, xi, bc0, bcL

def train_mode(n, coll, ic, xi, bc0, bcL, verbose=True):
    torch.manual_seed(SEED)
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    ic_target = torch.sin(n * np.pi * xi / L)
    g = coll.clone().requires_grad_(True)

    hist = []
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        opt.zero_grad()
        u = net(g)
        du = torch.autograd.grad(u, g, torch.ones_like(u), create_graph=True)[0]
        u_x, u_t = du[:, 0:1], du[:, 1:2]
        u_xx = torch.autograd.grad(u_x, g, torch.ones_like(u_x),
                                   create_graph=True)[0][:, 0:1]

        L_pde = ((u_t - ALPHA * u_xx) ** 2).mean()
        L_ic = ((net(ic) - ic_target) ** 2).mean()
        L_bc = (net(bc0) ** 2).mean() + (net(bcL) ** 2).mean()
        loss = L_pde + L_ic + L_bc

        loss.backward()
        opt.step()
        if ep % 20 == 0 or ep == 1:
            hist.append((ep, loss.item(), L_pde.item(), L_ic.item(), L_bc.item()))
    if verbose:
        print(f"  mode n={n}: L_pde={L_pde.item():.2e}  L_ic={L_ic.item():.2e}  "
              f"L_bc={L_bc.item():.2e}  ({time.time()-t0:.0f}s)")
    return net, np.array(hist), (L_pde.item(), L_ic.item(), L_bc.item())

def evaluate(net, n, nx=200, nt=200):
    xs = np.linspace(0, L, nx)
    ts = np.linspace(0, T, nt)
    X, Tt = np.meshgrid(xs, ts, indexing="ij")
    pts = torch.tensor(np.stack([X.ravel(), Tt.ravel()], axis=1))
    with torch.no_grad():
        up = net(pts).numpy().ravel()
    ue = u_exact(X.ravel(), Tt.ravel(), n)
    abs_l2 = np.sqrt(np.mean((up - ue) ** 2))
    rel_l2 = np.linalg.norm(up - ue) / np.linalg.norm(ue)
    return rel_l2, abs_l2, up.reshape(nx, nt), ue.reshape(nx, nt), xs, ts

# Run
if __name__ == "__main__":
    coll, ic, xi, bc0, bcL = build_points()
    print(f"alpha={ALPHA}, L={L}, T={T}; collocation {NX_COLL}x{NT_COLL}="
          f"{NX_COLL*NT_COLL}, IC {N_IC}, BC {N_BC}x2")
    print(f"net: {DEPTH} hidden layers x {H}, tanh; Adam lr={LR}, {EPOCHS} epochs\n")

    results = {}
    t_all = time.time()
    train_only = 0.0
    for n in MODES:
        t_m = time.time()
        net, hist, losses = train_mode(n, coll, ic, xi, bc0, bcL)
        train_only += time.time() - t_m          # optimiser loop only
        rel, absl2, up, ue, xs, ts = evaluate(net, n)
        results[n] = dict(hist=hist, rel=rel, absl2=absl2, up=up, ue=ue,
                          xs=xs, ts=ts, losses=losses)
        print(f"           relative L2 = {rel:.4e}   absolute L2 = {absl2:.4e}")

    print("\n--- summary ---")
    print(f"{'mode':>5} {'decay rate':>12} {'rel. L2':>12} {'abs. L2':>12}")
    rows = []
    for n in MODES:
        rate = ALPHA * (n * np.pi / L) ** 2
        rows.append((n, rate, results[n]["rel"], results[n]["absl2"]))
        print(f"{n:>5} {rate:>12.4f} {results[n]['rel']:>12.4e} "
              f"{results[n]['absl2']:>12.4e}")
    np.savetxt(os.path.join(DATA, "task3_l2_errors.csv"), np.array(rows),
               delimiter=",", header="mode,decay_rate,rel_l2,abs_l2",
               comments="", fmt=["%d", "%.6f", "%.6e", "%.6e"])

    train_total = time.time() - t_all
    print(f"\ntraining only, five modes: {train_only:.0f} s"
          f"   training + evaluation: {train_total:.0f} s")
    with open(os.path.join(DATA, "task3_training_time.csv"), "w") as f:
        f.write("quantity,seconds\n")
        f.write(f"train_only_five_modes,{train_only:.1f}\n")
        f.write(f"train_and_eval_five_modes,{train_total:.1f}\n")
        f.write(f"epochs_per_mode,{EPOCHS}\n")

    # Figure Task 3.1: the five reference cases
    snap_t = [0.0, 0.25, 0.5, 0.75, 1.0]
    cmap = plt.cm.viridis(np.linspace(0.15, 0.9, len(snap_t)))
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.4), sharey=True)
    xs = np.linspace(0, L, 300)
    for i, n in enumerate(MODES):
        for c, tv in zip(cmap, snap_t):
            ax[i].plot(xs, u_exact(xs, tv, n), color=c, lw=1.8,
                       label=f"t = {tv:g}" if i == 0 else None)
        ax[i].axhline(0, color="0.8", lw=.6)
        ax[i].set_title(f"$n={n}$   decay $={ALPHA*(n*np.pi/L)**2:.2f}$", fontsize=11)
        ax[i].set_xlabel("x")
    ax[0].set_ylabel("u(x, t)")
    ax[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Five initial profiles and their exact solutions",
                 y=1.03, fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "task3_1_reference.png"), dpi=130,
                bbox_inches="tight")

    # Figure Task 3.3a: PINN vs reference
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.4), sharey=True)
    for i, n in enumerate(MODES):
        r = results[n]
        for c, tv in zip(cmap, snap_t):
            j = int(round(tv / T * (len(r["ts"]) - 1)))
            ax[i].plot(r["xs"], r["ue"][:, j], color=c, lw=2.0,
                       label="exact" if (i == 0 and tv == 0.0) else None)
            ax[i].plot(r["xs"], r["up"][:, j], color="crimson", lw=1.2, ls="--",
                       label="PINN" if (i == 0 and tv == 0.0) else None)
        ax[i].axhline(0, color="0.8", lw=.6)
        ax[i].set_title(f"$n={n}$   rel. $L_2$ = {r['rel']:.1e}", fontsize=11)
        ax[i].set_xlabel("x")
    ax[0].set_ylabel("u(x, t)")
    ax[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("PINN prediction (dashed) against the exact solution",
                 y=1.03, fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "task3_3_pinn.png"), dpi=130, bbox_inches="tight")

    # Figure Task 3.3b: training + error
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for n in MODES:
        h = results[n]["hist"]
        ax[0].semilogy(h[:, 0], h[:, 1], label=f"n = {n}")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel(r"total loss $\mathcal{L}$")
    ax[0].set_title("Training loss"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

    # Show the spread over seeds when the seed study has been run, since the
    # run-to-run variation is about as wide as the gap between modes.
    n_arr = np.array(MODES)
    rel_arr = np.array([results[n]["rel"] for n in MODES])
    seed_csv = os.path.join(DATA, "task3_l2_seed_study.csv")
    if os.path.exists(seed_csv):
        s = np.genfromtxt(seed_csv, delimiter=",", names=True)
        mean, lo, hi = s["mean"], s["min"], s["max"]
        ax[1].bar(n_arr, mean, color="tab:purple", alpha=.85, label="mean of 3 seeds")
        ax[1].errorbar(n_arr, mean, yerr=[mean - lo, hi - mean], fmt="none",
                       ecolor="0.25", capsize=5, lw=1.4, label="min-max over seeds")
        ax[1].legend(fontsize=8)
        ax[1].set_title("Error by mode, with the spread over seeds")
    else:
        ax[1].bar(n_arr, rel_arr, color="tab:purple")
        ax[1].set_title("Relative $L_2$ error, one seed")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("mode n"); ax[1].set_ylabel("relative $L_2$ error")
    ax[1].set_xticks(n_arr); ax[1].grid(alpha=.3, axis="y")

    h = results[1]["hist"]
    for k, lab in ((2, r"$\mathcal{L}_{pde}$"), (3, r"$\mathcal{L}_{ic}$"),
                   (4, r"$\mathcal{L}_{bc}$")):
        ax[2].semilogy(h[:, 0], h[:, k], label=lab)
    ax[2].set_xlabel("epoch"); ax[2].set_ylabel("loss")
    ax[2].set_title("Loss terms for n = 1")
    ax[2].legend(fontsize=9); ax[2].grid(alpha=.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "task3_3_training.png"), dpi=130)
    print("\nsaved: figures/task3_1_reference.png, task3_3_pinn.png, "
          "task3_3_training.png, data/task3_l2_errors.csv")
