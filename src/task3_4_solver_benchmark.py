"""Finite-difference solver on the same problem and the same grid, so the
reflection can compare accuracy and cost against measured numbers."""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task3_heat import ALPHA, L, T, MODES, u_exact, DATA

NX_OUT, NT_OUT = 200, 200       # same evaluation grid as the PINN
NX = 201                        # solver spatial nodes
SUBSTEPS = 5                    # substeps per output interval (stability)

def fd_solve(n):
    """Explicit FTCS. Returns (solution on the output grid, wall time)."""
    t0 = time.perf_counter()
    x = np.linspace(0.0, L, NX)
    dx = x[1] - x[0]
    t_out = np.linspace(0.0, T, NT_OUT)
    dt = (t_out[1] - t_out[0]) / SUBSTEPS
    r = ALPHA * dt / dx**2
    assert r <= 0.5, f"unstable: r = {r:.3f}"

    u = np.sin(n * np.pi * x / L)           # initial profile
    out = np.empty((NX, NT_OUT))
    out[:, 0] = u
    for k in range(1, NT_OUT):
        for _ in range(SUBSTEPS):
            u_new = u.copy()
            u_new[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
            u_new[0] = 0.0                  # Dirichlet BCs
            u_new[-1] = 0.0
            u = u_new
        out[:, k] = u

    # interpolate onto the PINN's output grid in x; timed as well, so the
    # number covers everything needed to return the field
    x_out = np.linspace(0.0, L, NX_OUT)
    sol = np.empty((NX_OUT, NT_OUT))
    for k in range(NT_OUT):
        sol[:, k] = np.interp(x_out, x, out[:, k])
    wall = time.perf_counter() - t0
    return sol, wall, r

if __name__ == "__main__":
    x_out = np.linspace(0.0, L, NX_OUT)
    t_out = np.linspace(0.0, T, NT_OUT)
    X, Tt = np.meshgrid(x_out, t_out, indexing="ij")

    print(f"explicit FTCS, {NX} nodes, {SUBSTEPS} substeps per output step")
    print(f"{'mode':>5} {'rel L2 (FD)':>14} {'solve time (s)':>16}")
    rows, times = [], []
    for n in MODES:
        sol, wall, r = fd_solve(n)
        ue = u_exact(X, Tt, n)
        rel = np.linalg.norm(sol - ue) / np.linalg.norm(ue)
        rows.append((n, rel, wall))
        times.append(wall)
        print(f"{n:>5} {rel:>14.3e} {wall:>16.4f}")

    print(f"\ntotal solver time for all five cases: {sum(times):.3f} s")
    np.savetxt(os.path.join(DATA, "task3_4_solver_benchmark.csv"),
               np.array(rows), delimiter=",",
               header="mode,rel_l2_fd,solve_time_s", comments="",
               fmt=["%d", "%.6e", "%.6f"])

    # Comparison against the PINN numbers of Task 3.3
    pinn_csv = os.path.join(DATA, "task3_l2_seed_study.csv")
    if os.path.exists(pinn_csv):
        s = np.genfromtxt(pinn_csv, delimiter=",", names=True)
        print(f"\n{'mode':>5} {'PINN (mean)':>14} {'FD':>12} {'FD better by':>14}")
        for i, n in enumerate(MODES):
            print(f"{n:>5} {s['mean'][i]:>14.3e} {rows[i][1]:>12.3e} "
                  f"{s['mean'][i]/rows[i][1]:>13.0f}x")

    # Network inference over the same grid, so the cost claim has a number
    # on both sides. Timing a forward pass does not depend on the weights,
    # so a freshly built net of the same shape is enough.
    import torch
    from task3_heat import make_net, H, DEPTH
    torch.manual_seed(0)
    net = make_net()
    grid = torch.tensor(np.column_stack([X.ravel(), Tt.ravel()]),
                        dtype=torch.float64)
    REPEATS = 5
    with torch.no_grad():
        net(grid)                                   # warm-up
        inf = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            net(grid)
            inf.append(time.perf_counter() - t0)
    print(f"\nnetwork inference on the {NX_OUT}x{NT_OUT} grid "
          f"({DEPTH} hidden layers x {H}): best {min(inf)*1e3:.1f} ms, "
          f"median {sorted(inf)[len(inf)//2]*1e3:.1f} ms")
    print(f"solver, one mode, best of five modes: {min(times)*1e3:.1f} ms")
    with open(os.path.join(DATA, "task3_4_inference_timing.csv"), "w") as f:
        f.write("quantity,seconds\n")
        f.write(f"fd_solve_five_modes,{sum(times):.6f}\n")
        f.write(f"fd_solve_one_mode_best,{min(times):.6f}\n")
        f.write(f"net_inference_grid_best_of_{REPEATS},{min(inf):.6f}\n")
        f.write(f"net_inference_grid_median,{sorted(inf)[REPEATS//2]:.6f}\n")
        for i, v in enumerate(inf):
            f.write(f"net_inference_pass_{i},{v:.6f}\n")
        for n, (_, _, w) in zip(MODES, rows):
            f.write(f"fd_solve_mode_{n},{w:.6f}\n")
    print("\nsaved: data/task3_4_solver_benchmark.csv, "
          "data/task3_4_inference_timing.csv")
