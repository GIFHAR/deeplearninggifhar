"""Plain network fitted to the ten points with MSE only, to see what it
does past t = 0.5 where there is no data."""

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "figures"); os.makedirs(FIGS, exist_ok=True)
DATA = os.path.join(ROOT, "data");    os.makedirs(DATA, exist_ok=True)

# Analytic reference (same as Task 2.1)
m, mu, k = 1.0, 5.0, 500.0
delta  = mu / (2 * m)                       # 2.5
omega  = np.sqrt(k / m - delta**2)          # sqrt(493.75)

def x_exact(t):
    return np.exp(-delta * t) * (np.cos(omega * t) + (delta / omega) * np.sin(omega * t))

# Training data: 10 points on (0, 0.5)
t_train = np.linspace(0.0, 0.5, 12)[1:-1]
x_train = x_exact(t_train)

t_t = torch.tensor(t_train).view(-1, 1)
x_t = torch.tensor(x_train).view(-1, 1)

# Model: ONE hidden layer, tanh
H = 64
model = nn.Sequential(nn.Linear(1, H), nn.Tanh(), nn.Linear(H, 1))

EPOCHS, LR = 20000, 5e-3
opt = torch.optim.Adam(model.parameters(), lr=LR)

history = []
for ep in range(EPOCHS):
    opt.zero_grad()
    loss = ((model(t_t) - x_t) ** 2).mean()        # MSE on data only
    loss.backward()
    opt.step()
    if ep % 100 == 0:
        history.append((ep, loss.item()))
    if ep % 4000 == 0:
        print(f"  epoch {ep:6d}   MSE = {loss.item():.3e}")

train_mse = loss.item()
print(f"\nfinal training MSE on the 10 points: {train_mse:.3e}")

# Inference on (0, 1)
t_ref = np.linspace(0.0, 1.0, 600)
with torch.no_grad():
    x_pred = model(torch.tensor(t_ref).view(-1, 1)).numpy().ravel()
x_ref = x_exact(t_ref)

inside  = t_ref <= 0.5          # region that had data
outside = t_ref >  0.5          # extrapolation region
rmse_in  = np.sqrt(np.mean((x_pred[inside]  - x_ref[inside])  ** 2))
rmse_out = np.sqrt(np.mean((x_pred[outside] - x_ref[outside]) ** 2))
print(f"RMSE vs reference on (0, 0.5]  [data region]      : {rmse_in:.4f}")
print(f"RMSE vs reference on (0.5, 1)  [no training data] : {rmse_out:.4f}")
print(f"ratio outside/inside: {rmse_out / rmse_in:.1f}x")

x_at_zero = float(x_pred[0])
print(f"prediction at t=0 (true 1.0): {x_at_zero:.4f}")
with open(os.path.join(DATA, "task2_2_baseline.csv"), "w") as f:
    f.write("quantity,value\n")
    f.write(f"train_mse_10_points,{train_mse:.6e}\n")
    f.write(f"rmse_in_0_to_0.5,{rmse_in:.6f}\n")
    f.write(f"rmse_out_0.5_to_1,{rmse_out:.6f}\n")
    f.write(f"x_at_t0,{x_at_zero:.6f}\n")
print("saved: data/task2_2_baseline.csv")

# Plot
fig, ax = plt.subplots(1, 2, figsize=(11, 4),
                       gridspec_kw={"width_ratios": [2, 1]})

ax[0].plot(t_ref, x_ref, 'k-', lw=1.5, label='analytic reference')
ax[0].plot(t_ref, x_pred, color='tab:blue', lw=1.8, ls='--',
           label='data-only NN prediction')
ax[0].axvspan(0.5, 1.0, color='0.92', label='no training data  (0.5, 1)')
ax[0].scatter(t_train, x_train, c='crimson', zorder=5, s=35,
              label='10 training points')
ax[0].axhline(0, color='0.7', lw=0.6)
ax[0].set_xlabel('time  t'); ax[0].set_ylabel('position  x(t)')
ax[0].set_title('Data-only fit breaks down past the data')
ax[0].legend(fontsize=8)

h = np.array(history)
ax[1].semilogy(h[:, 0], h[:, 1], color='tab:blue')
ax[1].set_xlabel('epoch'); ax[1].set_ylabel('training MSE')
ax[1].set_title('Training loss')
ax[1].grid(alpha=.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGS, "task2_2_baseline.png"), dpi=130)
print("\nsaved: figures/task2_2_baseline.png")
