"""Builds the ten training points from the exact solution and plots them."""

import os
import numpy as np
import matplotlib.pyplot as plt

# repo-root-relative output folders (so it works from any cwd)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FIGS = os.path.join(ROOT, "figures")
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

# System parameters (from the project PDF)
m, mu, k = 1.0, 5.0, 500.0
x0, v0 = 1.0, 0.0                          # x(0)=1, x'(0)=0

# Underdamped analytic solution
delta  = mu / (2 * m)                      # damping      = 2.5
omega0 = np.sqrt(k / m)                     # natural freq = sqrt(500)
omega  = np.sqrt(omega0**2 - delta**2)      # damped freq  = sqrt(493.75)

def x_exact(t):
    """Position x(t); satisfies x(0)=1, x'(0)=0 exactly."""
    return np.exp(-delta * t) * (np.cos(omega * t) + (delta / omega) * np.sin(omega * t))

def v_exact(t):
    """Velocity x'(t); used only for sanity checks."""
    return -np.exp(-delta * t) * (omega + delta**2 / omega) * np.sin(omega * t)

# Task 2.1: 10 training points on the OPEN interval (0, 0.5)
# Reproducible rule: 12 evenly spaced points on [0, 0.5], drop both ends
# -> 10 interior points, none at t=0 (the IC) or t=0.5.
t_train = np.linspace(0.0, 0.5, 12)[1:-1]
x_train = x_exact(t_train)

print(f"delta = {delta}, omega = {omega:.6f}")
print(f"x(0) = {x_exact(0.0):.6f}  (should be 1)")
print(f"v(0) = {v_exact(0.0):.6e}  (should be 0)\n")
print("10 training points (t, x):")
for ti, xi in zip(t_train, x_train):
    print(f"  t = {ti:.4f}   x = {xi:+.6f}")

np.savetxt(os.path.join(DATA, "oscillator_train.csv"),
           np.column_stack([t_train, x_train]),
           delimiter=",", header="t,x", comments="")

# Plot: reference curve + the 10 data points
t_ref = np.linspace(0.0, 1.0, 600)
plt.figure(figsize=(11, 3.2))
plt.plot(t_ref, x_exact(t_ref), 'k-', lw=1.5, label='analytic reference')
plt.axvspan(0.5, 1.0, color='0.92', label='no training data  (0.5, 1)')
plt.scatter(t_train, x_train, c='crimson', zorder=5, s=35, label='10 training points')
plt.axhline(0, color='0.7', lw=0.6)
plt.xlabel('time  t'); plt.ylabel('position  x(t)')
plt.title('Training data against the exact solution')
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIGS, "task2_1_data.png"), dpi=130)
print("\nsaved: data/oscillator_train.csv, figures/task2_1_data.png")
