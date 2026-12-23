"""Kleines, selbst entworfenes Faltungsnetz (Zufallsstart, keine fremden Gewichte). Rund 0,19 Mio. Parameter."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

SPEC = [(3, 3, 12), (3, 12, 32), (3, 32, 32), (3, 32, 48), (3, 48, 48), (3, 48, 64), (3, 64, 64), (3, 64, 64), (1, 64, 48), (3, 48, 48), (1, 48, 32), (3, 32, 32), (1, 32, 12), (3, 12, 12), (3, 12, 10)]


def init(seed=0):
    ks = jax.random.split(jax.random.PRNGKey(seed), len(SPEC))
    return [(jax.random.normal(k, (n, n, a, b)) * np.sqrt(2 / (n * n * a)), jnp.zeros(b)) for k, (n, a, b) in zip(ks, SPEC)]


def conv(x, k, s=1):
    return jax.lax.conv_general_dilated(x, k, (s, s), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"))


def up(x):
    return jnp.repeat(jnp.repeat(x, 2, 1), 2, 2)


def forward(p, x):
    """x: NHWC, 0..255. Ausgabe je Pixel: 5 Klassen, 3 Heatmaps (Logits), 2 Richtung."""
    x = x / 255.0 - 0.45
    r = lambda i, x, s=1: jax.nn.relu(conv(x, p[i][0], s) + p[i][1])
    a = r(0, x)
    b = r(2, r(1, a, 2))
    c = r(4, r(3, b, 2))
    d = r(6, r(5, c, 2))
    d = d + r(7, d)
    c = r(9, up(r(8, d)) + c)
    b = r(11, up(r(10, c)) + b)
    y = r(13, up(r(12, b)) + a)
    return conv(y, p[14][0]) + p[14][1]


def loss(p, x, cls, H, V):
    o = forward(p, x)
    lp = jax.nn.log_softmax(o[..., :5])
    w = jnp.array([0.4, 3.0, 1.5, 1.0, 0.8])[cls]
    seg = -jnp.mean(w * jnp.take_along_axis(lp, cls[..., None], -1)[..., 0])
    z = o[..., 5:8]
    bce = jnp.maximum(z, 0) - z * H + jnp.log1p(jnp.exp(-jnp.abs(z)))
    heat = jnp.mean((1 + 25 * H) * bce) * 4
    m = ((cls >= 1) & (cls <= 3)).astype(jnp.float32)
    dirl = jnp.sum(m * jnp.sum(jnp.abs(o[..., 8:] - V), -1)) / (jnp.sum(m) + 1) * 0.3
    return seg + heat + dirl, (seg, heat, dirl)
