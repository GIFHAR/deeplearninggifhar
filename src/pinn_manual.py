"""Loss terms and hand-derived gradients for the damped oscillator.

ODE is x'' + 5x' + 500x = 0 with x(0) = 1 and x'(0) = 0.
Everything here is worked out by hand, there is no autograd in this file.
"""

import numpy as np

# physical constants of the ODE  x'' + (mu/m) x' + (k/m) x = 0
M, MU, K = 1.0, 5.0, 500.0
C1 = MU / M     # 5    coefficient of x'
C0 = K / M      # 500  coefficient of x

def init_params(H=32, seed=0, scale=1.0, w1_scale=None, b1_scale=None):
    """
    Random initialisation. Returns a dict of 1-D arrays (d = 1).

    w1_scale / b1_scale let the first layer be initialised at the scale of
    the frequency to be represented. The target solution oscillates at
    omega ~ 22 rad/s over t in (0,1); with the default N(0,1) the
    pre-activations z = W1 t + b1 barely vary over the domain, so the
    network starts out unable to express the oscillation (spectral bias).
    """
    rng = np.random.default_rng(seed)
    w1s = scale if w1_scale is None else w1_scale
    b1s = scale if b1_scale is None else b1_scale
    return {
        "W1": rng.normal(0.0, w1s, size=H),
        "b1": rng.normal(0.0, b1s, size=H),
        "W2": rng.normal(0.0, scale / np.sqrt(H), size=H),
        "b2": np.array(0.0),
    }

def forward(p, t):
    """
    Evaluate the network and its first two input derivatives at times t.
    Returns x, xp, xpp (each shape (N,)) plus the cached activations.
    """
    t = np.asarray(t, dtype=float).ravel()
    z = t[:, None] * p["W1"][None, :] + p["b1"][None, :]      # (N, H)
    s = np.tanh(z)
    sp = 1.0 - s**2                       # tanh'
    spp = -2.0 * s * sp                   # tanh''
    sppp = sp * (6.0 * s**2 - 2.0)        # tanh'''

    W1, W2 = p["W1"], p["W2"]
    x = s @ W2 + p["b2"]                          # (N,)
    xp = (sp * W1[None, :]) @ W2                  # (N,)
    xpp = (spp * (W1**2)[None, :]) @ W2           # (N,)
    return x, xp, xpp, dict(t=t, s=s, sp=sp, spp=spp, sppp=sppp)

def _partials(p, cache):
    """
    Partial derivatives of xhat, xhat', xhat'' w.r.t. every parameter,
    evaluated at each input time. Each entry has shape (N, H) except the
    b2 entries, which are scalars broadcast over N.

    The W1 row needs the product rule: W1 sits inside z and also appears
    as an explicit factor.
    """
    t, s, sp, spp, sppp = (cache[k] for k in ("t", "s", "sp", "spp", "sppp"))
    W1, W2 = p["W1"], p["W2"]
    tt = t[:, None]

    d = {}
    d["x_W2"] = s
    d["xp_W2"] = sp * W1[None, :]
    d["xpp_W2"] = spp * (W1**2)[None, :]

    d["x_b1"] = W2[None, :] * sp
    d["xp_b1"] = W2[None, :] * W1[None, :] * spp
    d["xpp_b1"] = W2[None, :] * (W1**2)[None, :] * sppp

    d["x_W1"] = W2[None, :] * sp * tt
    d["xp_W1"] = W2[None, :] * (sp + W1[None, :] * tt * spp)
    d["xpp_W1"] = W2[None, :] * W1[None, :] * (2.0 * spp + W1[None, :] * tt * sppp)

    d["x_b2"] = 1.0
    d["xp_b2"] = 0.0
    d["xpp_b2"] = 0.0
    return d

def loss_and_grads(p, t_data, x_data, t_coll, lam_phys=1.0, lam_ic=1.0):
    """
    Returns (losses_dict, grads_dict). grads has the same keys as p.
    No autograd anywhere.
    """
    Nd, Nc = len(t_data), len(t_coll)

    # Forward passes
    xd, _, _, cd = forward(p, t_data)                 # data points
    xc, xpc, xppc, cc = forward(p, t_coll)            # collocation points
    x0, xp0, _, c0 = forward(p, np.array([0.0]))      # initial condition

    dd = _partials(p, cd)
    dc = _partials(p, cc)
    d0 = _partials(p, c0)

    # Losses
    res_d = xd - np.asarray(x_data).ravel()           # (Nd,)
    L_data = np.mean(res_d**2)

    r = xppc + C1 * xpc + C0 * xc                     # (Nc,) physics residual
    L_phys = np.mean(r**2)

    e0 = x0[0] - 1.0                                  # x(0) - 1
    e1 = xp0[0] - 0.0                                 # x'(0) - 0
    L_ic = e0**2 + e1**2

    L = L_data + lam_phys * L_phys + lam_ic * L_ic

    # Gradients
    grads = {}
    for key in ("W1", "b1", "W2", "b2"):
        # dL_data/dtheta = (2/Nd) sum_n (xhat_n - x_n) * dxhat_n/dtheta
        g_data = (2.0 / Nd) * (res_d[:, None] * dd[f"x_{key}"]).sum(axis=0) \
            if key != "b2" else (2.0 / Nd) * res_d.sum() * 1.0

        # dL_phys/dtheta = (2/Nc) sum_p r_p * dr_p/dtheta
        if key != "b2":
            dr = dc[f"xpp_{key}"] + C1 * dc[f"xp_{key}"] + C0 * dc[f"x_{key}"]
            g_phys = (2.0 / Nc) * (r[:, None] * dr).sum(axis=0)
        else:
            dr = 0.0 + C1 * 0.0 + C0 * 1.0            # only xhat depends on b2
            g_phys = (2.0 / Nc) * (r * dr).sum()

        # dL_IC/dtheta = 2 e0 * dxhat(0)/dtheta + 2 e1 * dxhat'(0)/dtheta
        if key != "b2":
            g_ic = 2.0 * e0 * d0[f"x_{key}"][0] + 2.0 * e1 * d0[f"xp_{key}"][0]
        else:
            g_ic = 2.0 * e0 * 1.0 + 2.0 * e1 * 0.0

        grads[key] = g_data + lam_phys * g_phys + lam_ic * g_ic

    grads["b2"] = np.array(grads["b2"])
    losses = dict(total=L, data=L_data, phys=L_phys, ic=L_ic)
    return losses, grads
