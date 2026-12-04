"""Repeats every mode over three seeds. A single run is not enough to rank the
modes, since the spread between seeds is about as wide as the gap between
neighbouring modes."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task3_heat as T

SEEDS = [0, 1, 2]
DATA = os.path.join(T.ROOT, "data")

if __name__ == "__main__":
    coll, ic, xi, bc0, bcL = T.build_points()
    print(f"{'mode':>5} {'seed':>5} {'rel L2':>12}")
    table = {}
    for n in T.MODES:
        for s in SEEDS:
            T.SEED = s
            net, _, _ = T.train_mode(n, coll, ic, xi, bc0, bcL, verbose=False)
            rel, _, _, _, _, _ = T.evaluate(net, n)
            table.setdefault(n, []).append(rel)
            print(f"{n:>5} {s:>5} {rel:>12.4e}", flush=True)

    rows = []
    print(f"\n{'n':>2} {'mean':>12} {'min':>12} {'max':>12} {'spread':>8}")
    for n in T.MODES:
        a = np.array(table[n])
        rows.append([n, T.ALPHA * (n * np.pi / T.L) ** 2, *a, a.mean(), a.min(), a.max()])
        print(f"{n:>2} {a.mean():>12.3e} {a.min():>12.3e} {a.max():>12.3e} "
              f"{a.max()/a.min():>7.1f}x")

    np.savetxt(os.path.join(DATA, "task3_l2_seed_study.csv"), np.array(rows),
               delimiter=",",
               header="mode,decay_rate,seed0,seed1,seed2,mean,min,max",
               comments="",
               fmt=["%d", "%.4f", "%.4e", "%.4e", "%.4e", "%.4e", "%.4e", "%.4e"])
    print("\nsaved: data/task3_l2_seed_study.csv")
