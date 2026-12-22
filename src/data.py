"""Trainingsausschnitte 128×128 aus dem Bildgenerator. Nur eigene, synthetische Bilder, nur Grundbereich."""
from __future__ import annotations

import sys
from multiprocessing import Pool

import cv2
import numpy as np

import scene as S

N = 128
SX, SY = 1080 / 640, 1920 / 640  # Stauchung des Bestands auf 640×640


def cross_points(sc):
    """20 Schnittpunkte Sektordraht × Doppel-Außenrand (Lage im Drahtkäfig)."""
    a = (np.arange(20) + 0.5) * np.pi / 10 + np.array(sc.dth[:])
    r = 170 + sc.dr[5]
    return S.project(sc, np.stack([r * np.sin(a), r * np.cos(a), np.full(20, sc.wire_h)], 1))


MIX = (0.75, 0.90)  # Anteil Ausschnitte an Darts, bis hierher Drahtkreuze, Rest beliebige Brettstelle


def one(args):
    seed, low, mix = args
    rng = np.random.default_rng(seed + 10**9)
    sc, cam = S.make_scene(seed, "grund"), S.cam_params(seed, "grund")
    tr, X = S.truth(sc), cross_points(sc)
    out = []
    for _ in range(4):
        q = rng.random()
        if q < mix[0] and tr:
            t = tr[rng.integers(len(tr))]["uv"] + rng.uniform(-45, 45, 2)
        elif q < mix[1]:
            t = X[rng.integers(20)] + rng.uniform(-40, 40, 2)
        else:
            a, r = rng.uniform(0, 2 * np.pi), 190 * np.sqrt(rng.random())
            t = S.project(sc, [[r * np.sin(a), r * np.cos(a), 0]])[0]
        if low:
            X0 = int(np.clip(round((t[0] / SX - N / 2 + rng.uniform(-20, 20)) / 16) * 16, 0, 640 - N))
            Y0 = int(np.clip(round(t[1] / SY - N / 2 + rng.uniform(-20, 20)), 0, 640 - N))
            x0, y0 = X0 * 27 // 16, Y0 * 3
            im = cv2.resize(S.shoot(sc, cam, x0, y0, 216, 384, 1), (N, N), interpolation=cv2.INTER_AREA)  # 1 Strahl je Pixel, danach Mittel über rund 5 Pixel
            cls, inst = S.labels(sc, (X0 + 0.5) * SX - 0.5, (Y0 + 0.5) * SY - 0.5, SX, SY, N, N)
            f = lambda uv: np.stack([(uv[:, 0] + 0.5) / SX - 0.5 - X0, (uv[:, 1] + 0.5) / SY - 0.5 - Y0], 1)
        else:
            x0, y0 = int(np.clip(t[0] - N / 2, 0, S.W - N)), int(np.clip(t[1] - N / 2, 0, S.H - N))
            im = S.shoot(sc, cam, x0, y0, N, N)
            cls, inst = S.labels(sc, x0, y0, 1, 1, N, N)
            f = lambda uv: uv - [x0, y0]
        tips = np.full((4, 3), -999, np.float32)
        for i, d in enumerate(tr):
            tips[i, :2], tips[i, 2] = f(d["uv"][None])[0], d["contact_visible"]
        out.append((im, cls, inst, tips, f(X).astype(np.float32)))
    return out


def build(path, n, low, start, mix=MIX, procs=2):
    with Pool(procs) as p:
        r = [x for o in p.imap(one, [(start + i, low, mix) for i in range(n // 4)], chunksize=16) for x in o]
    np.savez(path, im=np.stack([a[0] for a in r]), cls=np.stack([a[1] for a in r]), inst=np.stack([a[2] for a in r]), tips=np.stack([a[3] for a in r]), X=np.stack([a[4] for a in r]))


def targets(cls, inst, tips, X, sig):
    """Heatmaps (sichtbarer Kontakt, jede Spitze, Drahtkreuz) und Richtungsfeld zum eigenen Kontakt."""
    B = len(cls)
    g = np.arange(N, dtype=np.float32)
    H = np.zeros((B, N, N, 3), np.float32)
    V = np.zeros((B, N, N, 2), np.float32)

    def put(h, u, v):
        if -6 < u < N + 5 and -6 < v < N + 5:
            np.maximum(h, np.exp(-(g - v) ** 2 / (2 * sig**2))[:, None] * np.exp(-(g - u) ** 2 / (2 * sig**2))[None], out=h)

    for b in range(B):
        for i in range(4):
            u, v, vis = tips[b, i]
            if u < -900:
                continue
            put(H[b, :, :, 1], u, v)
            if vis:
                put(H[b, :, :, 0], u, v)
            m = inst[b] == i + 1
            if m.any():
                dx, dy = (u - g)[None] * m, (v - g)[:, None] * m
                L = np.sqrt(dx**2 + dy**2) + 1e-6
                V[b, :, :, 0] += dx / L
                V[b, :, :, 1] += dy / L
        for u, v in X[b]:
            put(H[b, :, :, 2], u, v)
    return H, V


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "beide"
    if which in ("hr", "beide"):
        build("/home/claude/pv_data/hr.npz", 12000, False, 5_000_000)
    if which in ("lr", "beide"):
        build("/home/claude/pv_data/lr.npz", 12000, True, 6_000_000)
    if which == "nach":  # Nachtraining: mehr leere Brettstellen mit blanken Drähten
        build("/home/claude/pv_data/hr2.npz", 8000, False, 7_000_000, (0.45, 0.60), 1)
        build("/home/claude/pv_data/lr2.npz", 8000, True, 8_000_000, (0.45, 0.60), 1)
    print("fertig")
