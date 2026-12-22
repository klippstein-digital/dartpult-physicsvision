"""Zufallsszenen für den synthetischen Vergleich. Alle Längen in mm, alle Bildkoordinaten in nativen Kamerapixeln."""
from __future__ import annotations

import ctypes as ct
import os

import cv2
import numpy as np

cv2.setNumThreads(1)
_lib = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "librender.so"))
D3 = ct.c_double * 3
MAXD = 4
W, H = 1080, 1920
RING = np.array([6.35, 15.9, 99.0, 107.0, 162.0, 170.0])
ORDER = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]
CAL_IDX = [19, 4, 9, 14]  # Grenzen 5/20, 13/6, 17/3, 8/11 wie im Bestand


class Dart(ct.Structure):
    _fields_ = [("C", D3), ("a", D3), ("e1", D3), ("e2", D3)] + [(k, ct.c_double) for k in ("sp", "Lb", "Ls", "Lf", "rp", "rb", "rs", "W")] + [
        ("cp", D3), ("cb", D3), ("cs", D3), ("cf", D3)] + [(k, ct.c_double) for k in ("gper", "gamp", "rh", "dark")]


class Scene(ct.Structure):
    _fields_ = [(k, ct.c_double) for k in ("f", "cx", "cy", "k1")] + [("R", ct.c_double * 9), ("O", D3), ("L", D3)] + [
        (k, ct.c_double) for k in ("Lrad", "amb", "dif")] + [("dr", ct.c_double * 6), ("dth", ct.c_double * 20), ("wire_w", ct.c_double), ("wire_h", ct.c_double),
        ("col", D3 * 4), ("wcol", D3), ("ncol", D3), ("wall", D3), ("tex", ct.c_double), ("hole", ct.c_double), ("fade", ct.c_double), ("seed", ct.c_int64),
        ("nd", ct.c_int64), ("d", Dart * MAXD)]


_P = ct.POINTER(Scene)
_lib.render.argtypes = [_P, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, np.ctypeslib.ndpointer(np.float32, flags="C")]
_lib.labels.argtypes = [_P] + [ct.c_double] * 4 + [ct.c_int] * 2 + [np.ctypeslib.ndpointer(np.uint8, flags="C")] * 2
_lib.visible.argtypes = [_P, ct.c_int, np.ctypeslib.ndpointer(np.float64, flags="C"), ct.c_int, np.ctypeslib.ndpointer(np.uint8, flags="C")]
_lib.project.argtypes = [_P, np.ctypeslib.ndpointer(np.float64, flags="C"), ct.c_int, np.ctypeslib.ndpointer(np.float64, flags="C")]
_lib.field_at.argtypes = [_P, ct.c_double, ct.c_double, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]


def field_name(ring: int, sec: int) -> str:
    if ring == 0:
        return "BULL"
    if ring == 1:
        return "25"
    if ring == 6:
        return "M"
    return {2: "S", 3: "T", 4: "S", 5: "D"}[ring] + str(ORDER[sec])


def true_field(sc: Scene, x: float, y: float) -> str:
    r, s = ct.c_int(), ct.c_int()
    _lib.field_at(sc, x, y, r, s)
    return field_name(r.value, s.value)


def wire_dist(sc: Scene, x: float, y: float) -> float:
    r = np.hypot(x, y)
    best = np.min(np.abs(r - RING - np.array(sc.dr[:])))
    if r > 15.9:
        a = np.arctan2(x, y) % (2 * np.pi)
        i = int(a // (np.pi / 10)) % 20
        best = min(best, abs(r * (a - (i + 0.5) * np.pi / 10 - sc.dth[i])))
    return float(best)


def project(sc: Scene, P) -> np.ndarray:
    P = np.ascontiguousarray(np.atleast_2d(P), dtype=np.float64)
    out = np.zeros((len(P), 2))
    _lib.project(sc, P, len(P), out)
    return out


def visible(sc: Scene, k: int, s) -> np.ndarray:
    s = np.ascontiguousarray(s, dtype=np.float64)
    out = np.zeros(len(s), np.uint8)
    _lib.visible(sc, k, s, len(s), out)
    return out


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _segdist(p1, d1, p2, d2, lo, hi):
    s = np.linspace(lo, hi, 25)
    A = p1 + s[:, None] * d1
    B = p2 + s[:, None] * d2
    return np.min(np.linalg.norm(A[:, None] - B[None], axis=2))


def _color(rng, base, j=0.12):
    return D3(*np.clip(np.array(base) * rng.uniform(1 - j, 1 + j, 3) * rng.uniform(1 - j, 1 + j), 0.01, 1.0))


POINT_C = [(0.55, 0.55, 0.57), (0.42, 0.42, 0.44), (0.10, 0.10, 0.11), (0.65, 0.62, 0.55)]
BARREL_C = [(0.55, 0.55, 0.57), (0.35, 0.35, 0.37), (0.10, 0.10, 0.12), (0.58, 0.45, 0.20), (0.20, 0.25, 0.45)]
SHAFT_C = [(0.06, 0.06, 0.07), (0.80, 0.80, 0.80), (0.65, 0.08, 0.08), (0.08, 0.15, 0.6), (0.05, 0.35, 0.12), (0.5, 0.5, 0.52)]
FLIGHT_C = SHAFT_C + [(0.85, 0.55, 0.05), (0.55, 0.05, 0.5), (0.05, 0.5, 0.55), (0.75, 0.72, 0.1)]


def make_scene(seed: int, dom: str = "grund", nd: int | None = None) -> Scene:
    """dom: grund | brett | licht | optik"""
    rng = np.random.default_rng(seed)
    for _ in range(500):
        sc = Scene()
        D = rng.uniform(600, 1200)
        az = np.radians(rng.uniform(15, 50) * rng.choice([-1, 1]))
        el = np.radians(rng.uniform(-10, 25))
        O = D * np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
        z = _unit(np.array([rng.normal(0, 12), rng.normal(0, 12), 0]) - O)
        xc = _unit(np.cross(z, [0, 1, 0]))
        yc = np.cross(z, xc)
        ro = np.radians(rng.uniform(-5, 5))
        xr, yr = np.cos(ro) * xc + np.sin(ro) * yc, -np.sin(ro) * xc + np.cos(ro) * yc
        sc.R[:] = np.concatenate([xr, yr, z]).tolist()
        sc.O[:] = O.tolist()
        sc.f = 1390 * rng.uniform(0.97, 1.03) * (rng.uniform(0.85, 1.15) if dom == "optik" else 1)
        sc.cx, sc.cy = 540 + rng.normal(0, 6), 960 + rng.normal(0, 6)
        sc.k1 = rng.uniform(-0.03, 0.03) if dom == "optik" else rng.uniform(-0.005, 0.005)
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        uv = project(sc, np.stack([176 * np.sin(a), 176 * np.cos(a), 0 * a], 1))
        if uv[:, 0].min() > 6 and uv[:, 0].max() < W - 7 and uv[:, 1].min() > 6 and uv[:, 1].max() < H - 7:
            break
    else:
        raise RuntimeError("keine gültige Kamera")
    tol = 2.5 if dom == "brett" else 1.0
    sc.dr[:] = (rng.normal(0, 0.3 * tol, 6) * np.array([0.4, 0.5, 1, 1, 1, 1])).tolist()
    sc.dth[:] = np.radians(rng.normal(0, 0.15 * tol, 20)).tolist()
    sc.wire_w, sc.wire_h = rng.uniform(0.6, 1.6), rng.uniform(0.6, 1.4)
    sc.L[:] = [rng.uniform(-900, 900), rng.uniform(200, 1500), rng.uniform(500, 1500)]
    sc.Lrad = rng.uniform(5, 90)
    sh = rng.uniform(0.0, 0.65)
    ex = rng.uniform(0.75, 1.25)
    sc.dif = ex * sh * 1.5
    sc.amb = ex * (1 - 0.75 * sh)
    for k, (b, j) in enumerate([((0.055, 0.052, 0.05), 0.25), ((0.66, 0.56, 0.38), 0.12), ((0.52, 0.05, 0.05), 0.15), ((0.03, 0.25, 0.10), 0.15)]):
        sc.col[k] = _color(rng, b, j)
    sc.wcol = _color(rng, (0.5, 0.5, 0.5), 0.25)
    sc.ncol = _color(rng, (0.75, 0.75, 0.75), 0.15)
    sc.wall = D3(*rng.uniform(0.02, 0.6, 3)) if rng.random() < 0.5 else D3(*([rng.uniform(0.02, 0.7)] * 3))
    sc.tex, sc.hole, sc.fade = rng.uniform(0.05, 0.22), rng.uniform(0, 0.10), 0.0
    if dom == "brett":
        sc.tex, sc.hole, sc.fade = rng.uniform(0.2, 0.35), rng.uniform(0.15, 0.35), rng.uniform(0.4, 0.9)
    sc.seed = int(rng.integers(1, 2**31))
    n = nd if nd is not None else int(rng.choice([1, 2, 3], p=[0.25, 0.25, 0.5]))
    # ein Dartsatz je Bild, wie im Spiel
    Lp, Lb, Ls, Lf = rng.uniform(30, 36), rng.uniform(42, 54), rng.uniform(30, 46), rng.uniform(40, 46)
    rp, rb, rs, Wf = rng.uniform(1.05, 1.2), rng.uniform(3.0, 3.9), rng.uniform(2.1, 2.9), rng.uniform(16, 22)
    cp, cb, cs, cf = (cols[rng.integers(len(cols))] for cols in (POINT_C, BARREL_C, SHAFT_C, FLIGHT_C))
    gper, gamp = rng.uniform(1.6, 3.5), rng.uniform(0, 0.55)
    targets = [(0, 103), (0, 103), (-32 * 1.0, -98), (0, 0), (52, 157), (-160, 45)]
    tg = np.array(targets[rng.integers(len(targets))], float)
    spread = rng.uniform(10, 34)
    placed, tries = [], 0
    while len(placed) < n and tries < 4000:
        tries += 1
        if rng.random() < 0.45:
            q = np.sqrt(rng.uniform(0, 1)) * 176
            t = rng.uniform(0, 2 * np.pi)
            c = np.array([q * np.sin(t), q * np.cos(t)])
        elif placed and rng.random() < 0.4:
            c = np.array(placed[rng.integers(len(placed))][0][:2]) + rng.normal(0, 9, 2)
        else:
            c = tg + rng.normal(0, spread, 2)
        if np.hypot(*c) > 180 or wire_dist(sc, *c) < sc.wire_w / 2 + rp - 0.15:
            continue
        pitch, yaw = np.radians(rng.normal(5, 7)), np.radians(rng.normal(0, 5))
        ax = _unit([np.tan(yaw), np.tan(pitch), 1])
        C = np.array([c[0], c[1], 0.0])
        ok = True
        for (C2, a2) in placed:
            if np.linalg.norm(C[:2] - C2[:2]) < 2.6 or _segdist(C, ax, C2, a2, 22, 75) < 1.95 * rb or _segdist(C, ax, C2, a2, 0, 22) < 2.4:
                ok = False
        if ok:
            placed.append((C, ax))
    sc.nd = len(placed)
    for i, (C, ax) in enumerate(placed):
        d = sc.d[i]
        e1 = _unit(np.cross(ax, [0.3, 1, 0.1]))
        e2 = np.cross(ax, e1)
        r = rng.uniform(0, np.pi / 2)
        d.C[:], d.a[:] = C.tolist(), ax.tolist()
        d.e1[:], d.e2[:] = (np.cos(r) * e1 + np.sin(r) * e2).tolist(), (-np.sin(r) * e1 + np.cos(r) * e2).tolist()
        pen = float(np.clip(rng.normal(10, 3.5), 3, 20))
        d.sp, d.Lb, d.Ls, d.Lf = Lp - pen, Lb, Ls, Lf
        d.rp, d.rb, d.rs, d.W = rp, rb, rs, Wf
        d.cp, d.cb, d.cs, d.cf = _color(rng, cp, 0.05), _color(rng, cb, 0.05), _color(rng, cs, 0.05), _color(rng, cf, 0.05)
        d.gper, d.gamp, d.rh, d.dark = gper, gamp, rng.uniform(1.2, 2.4), rng.uniform(0.0, 0.55)
    sc._Lp = Lp
    return sc


def cam_params(seed: int, dom: str) -> dict:
    rng = np.random.default_rng(seed ^ 0x5F3759DF)
    if dom == "licht":
        return dict(blur=rng.uniform(1.2, 2.0), noise=rng.uniform(8, 14), wb=rng.uniform(0.82, 1.18, 3), exp=rng.uniform(0.45, 0.8), seed=int(rng.integers(2**31)))
    return dict(blur=rng.uniform(0.5, 1.0), noise=rng.uniform(1.5, 5), wb=rng.uniform(0.92, 1.08, 3), exp=rng.uniform(0.85, 1.15), seed=int(rng.integers(2**31)))


def shoot(sc: Scene, cam: dict, x0: int, y0: int, w: int, h: int, n: int = 2) -> np.ndarray:
    """Belichtetes 8-Bit-Bild (RGB) des Ausschnitts: Strahlen, Unschärfe, Tonkurve, Rauschen."""
    m = 4
    buf = np.zeros((h + 2 * m, w + 2 * m, 3), np.float32)
    _lib.render(sc, x0 - m, y0 - m, w + 2 * m, h + 2 * m, n, buf)
    buf = cv2.GaussianBlur(buf, (0, 0), cam["blur"])[m:-m, m:-m]
    buf = np.clip(buf * np.float32(cam["exp"] * cam["wb"]), 0, 1) ** np.float32(1 / 2.2) * 255
    rng = np.random.default_rng(cam["seed"] + x0 * 7919 + y0)
    buf = buf + rng.standard_normal(buf.shape, dtype=np.float32) * np.float32(cam["noise"]) * (0.7 + 0.3 * np.sqrt(buf / 255))
    return np.clip(buf + 0.5, 0, 255).astype(np.uint8)


def labels(sc: Scene, x0: float, y0: float, sx: float, sy: float, w: int, h: int):
    cls, inst = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    _lib.labels(sc, x0, y0, sx, sy, w, h, cls, inst)
    return cls, inst


def board_crop(sc: Scene, margin: int = 24) -> tuple[int, int, int, int]:
    """Ausschnitt um das Brett, einschließlich herausragender Pfeile. In der App käme er aus der groben Brettsuche."""
    a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    P = [np.stack([190 * np.sin(a), 190 * np.cos(a), 0 * a], 1)]
    for i in range(sc.nd):
        d = sc.d[i]
        L = d.sp + d.Lb + d.Ls + d.Lf
        P.append((np.array(d.C[:]) + np.array([0, L * 0.5, L])[:, None] * np.array(d.a[:])))
    uv = project(sc, np.concatenate(P))
    x0, y0 = np.floor(uv.min(0) - margin).astype(int)
    x1, y1 = np.ceil(uv.max(0) + margin).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    return int(x0), int(y0), int(x1 - x0) // 8 * 8, int(y1 - y0) // 8 * 8


def truth(sc: Scene) -> list[dict]:
    out = []
    for i in range(sc.nd):
        d = sc.d[i]
        C = np.array(d.C[:])
        vis = visible(sc, i, [0.4, 1.0, 2.0, 3.0, 4.5, 6.0])
        view = _unit(np.array(sc.O[:]) - C)
        out.append(dict(x=C[0], y=C[1], field=true_field(sc, C[0], C[1]), uv=project(sc, C)[0], vis=vis.tolist(), contact_visible=bool(vis[0] and vis[1] and vis[2]),
                        wire=wire_dist(sc, C[0], C[1]), view_axis_deg=float(np.degrees(np.arccos(np.clip(view @ np.array(d.a[:]), -1, 1)))), sp=d.sp))
    return out
