"""Toy two-unit ReLU regression on synthetic data, standard library only.

This is a toy illustration on synthetic data, inspired by Zhao et al.,
"Rare Gate Disagreements Can Limit Plasticity: When Gradient Flow Mispredicts
Finite-Batch SGD" (arXiv:2610.11475). Every setting here is the toy's own.

Model (toy choice):
    f(x) = relu(w1 . x) + relu(w2 . x),  x uniform on the unit disk in R^2
    target y = ||x||
    loss = 0.5 * (f(x) - y)^2 + (lam / 2) * (|w1|^2 + |w2|^2)

Why the gates matter here: on an input where both gates agree, both units get
exactly the same update, so w1 - w2 changes only through weight decay. Only
inputs where one gate is on and the other is off can push the units apart.
For units at angle delta those inputs fill two wedges of total probability
delta / pi.
"""
import math

TWO_PI = 2.0 * math.pi
HALF_PI = 0.5 * math.pi


def angle_between(w1, w2):
    """Angle in [0, pi], accurate also for tiny angles (atan2 form)."""
    cross = w1[0] * w2[1] - w1[1] * w2[0]
    dot = w1[0] * w2[0] + w1[1] * w2[1]
    return math.atan2(abs(cross), dot)


def clone_checkpoint(delta0, lam):
    """Two units of equal norm at angle delta0, symmetric about the x axis.

    The norm r = 2 / (pi (1 + 4 lam)) is where the exact clone (delta0 = 0)
    is a stationary point of the population loss with weight decay.
    """
    r = 2.0 / (math.pi * (1.0 + 4.0 * lam))
    h = 0.5 * delta0
    return (r * math.cos(h), r * math.sin(h)), (r * math.cos(h), -r * math.sin(h))


def _arc(a, b):
    """Closed forms over the arc [a, b] of the unit circle.

    Returns (integral of e dtheta, integral of e e^T dtheta as (xx, xy, yy)),
    where e = (cos theta, sin theta).
    """
    sa, sb = math.sin(a), math.sin(b)
    ca, cb = math.cos(a), math.cos(b)
    vec = (sb - sa, ca - cb)
    half = 0.5 * (b - a)
    d2 = 0.25 * (math.sin(2.0 * b) - math.sin(2.0 * a))
    cs = 0.5 * (sb * sb - sa * sa)
    return vec, (half + d2, cs, half - d2)


def _mv(m, w):
    return (m[0] * w[0] + m[1] * w[1], m[1] * w[0] + m[2] * w[1])


def population_grad(w1, w2, lam):
    """Exact population gradient for x uniform on the unit disk.

    With x = rho e(theta), E[rho^2] = 1/2 and theta uniform, so
    grad_i = (1/2)(1/2pi) * integral over arc_i of (h(theta) - 1) e dtheta
    plus lam w_i, where h = relu(w1.e) + relu(w2.e). The arcs are computed in
    closed form, so even very thin disagreement wedges are resolved.
    """
    p1 = math.atan2(w1[1], w1[0])
    p2 = math.atan2(w2[1], w2[0])
    p2 = p1 + ((p2 - p1 + math.pi) % TWO_PI - math.pi)  # nearest copy of p2
    v1, m1 = _arc(p1 - HALF_PI, p1 + HALF_PI)  # where gate 1 is on
    v2, m2 = _arc(p2 - HALF_PI, p2 + HALF_PI)  # where gate 2 is on
    _, mi = _arc(max(p1, p2) - HALF_PI, min(p1, p2) + HALF_PI)  # both on
    c = 0.5 / TWO_PI
    a, b = _mv(m1, w1), _mv(mi, w2)
    g1 = (c * (a[0] + b[0] - v1[0]) + lam * w1[0],
          c * (a[1] + b[1] - v1[1]) + lam * w1[1])
    a, b = _mv(m2, w2), _mv(mi, w1)
    g2 = (c * (a[0] + b[0] - v2[0]) + lam * w2[0],
          c * (a[1] + b[1] - v2[1]) + lam * w2[1])
    return g1, g2


def gf_run(w1, w2, dt, lam, t_max, thresh, stop_on_recover=True, record_every=0):
    """Population gradient descent (Euler steps of gradient flow).

    Returns (recovery time or None, list of (time, angle) samples).
    """
    w1, w2 = tuple(w1), tuple(w2)
    n = int(round(t_max / dt))
    t_rec, traj = None, []
    for k in range(n + 1):
        ang = angle_between(w1, w2)
        if record_every and k % record_every == 0:
            traj.append((k * dt, ang))
        if t_rec is None and ang > thresh:
            t_rec = k * dt
            if stop_on_recover:
                break
        if k == n:
            break
        g1, g2 = population_grad(w1, w2, lam)
        w1 = (w1[0] - dt * g1[0], w1[1] - dt * g1[1])
        w2 = (w2[0] - dt * g2[0], w2[1] - dt * g2[1])
    return t_rec, traj


def sgd_run(w1, w2, b, eta, lam, n_steps, thresh, rng,
            stop_on_recover=True, record_every=0):
    """Online minibatch SGD with fresh synthetic samples at every step.

    Each step draws b points uniform on the unit disk, averages the sample
    gradients and applies weight decay. Every sampled input on which exactly
    one gate is on is counted as a disagreement.
    Returns a dict with recovered, steps, disagreements and traj.
    """
    a1, a2 = w1
    c1, c2 = w2
    decay = 1.0 - eta * lam
    scale = eta / b
    rand, sqrt, cos, sin = rng.random, math.sqrt, math.cos, math.sin
    disagree, rec_step, traj = 0, None, []
    for k in range(n_steps + 1):
        cross = a1 * c2 - a2 * c1
        dot = a1 * c1 + a2 * c2
        ang = math.atan2(abs(cross), dot)
        if record_every and k % record_every == 0:
            traj.append((k * eta, ang))
        if rec_step is None and ang > thresh:
            rec_step = k
            if stop_on_recover:
                break
        if k == n_steps:
            break
        g1x = g1y = g2x = g2y = 0.0
        for _ in range(b):
            rho = sqrt(rand())  # radius of a uniform point on the disk
            th = TWO_PI * rand()
            x = rho * cos(th)
            y = rho * sin(th)
            z1 = a1 * x + a2 * y
            z2 = c1 * x + c2 * y
            on1 = z1 > 0.0
            on2 = z2 > 0.0
            res = (z1 if on1 else 0.0) + (z2 if on2 else 0.0) - rho
            if on1:
                g1x += res * x
                g1y += res * y
            if on2:
                g2x += res * x
                g2y += res * y
            if on1 != on2:
                disagree += 1
        a1 = decay * a1 - scale * g1x
        a2 = decay * a2 - scale * g1y
        c1 = decay * c1 - scale * g2x
        c2 = decay * c2 - scale * g2y
    return {"recovered": rec_step is not None, "steps": rec_step,
            "disagreements": disagree, "traj": traj}
