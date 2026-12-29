"""Zufallsszenen, zweite Fassung: an echte Fotos vom 29.12.2026 angeglichen. Längen in mm, Bildkoordinaten in nativen Kamerapixeln."""
from __future__ import annotations

import ctypes as ct
import os

import cv2
import numpy as np

cv2.setNumThreads(1)
_lib = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "librender2.so"))
D3 = ct.c_double * 3
MAXD = 4
W, H = 1080, 1920
RING = np.array([6.35, 15.9, 99.0, 107.0, 162.0, 170.0])
ORDER = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]
CAL_IDX = [19, 4, 9, 14]  # Grenzen 5/20, 13/6, 17/3, 8/11 wie im Bestand


class Dart(ct.Structure):
    _fields_ = [("C", D3), ("a", D3), ("e1", D3), ("e2", D3)] + [(k, ct.c_double) for k in ("sp", "Lb", "Ls", "Lf", "rp", "rb", "rs", "W")] + [
        ("cp", D3), ("cb", D3), ("cs", D3), ("cf", D3)] + [(k, ct.c_double) for k in ("gper", "gamp", "rh", "dark")] + [("cf2", D3)] + [(k, ct.c_double) for k in ("sper", "tap", "ks", "mark")]


class Scene(ct.Structure):
    _fields_ = [(k, ct.c_double) for k in ("f", "cx", "cy", "k1")] + [("R", ct.c_double * 9), ("O", D3), ("L", D3)] + [
        (k, ct.c_double) for k in ("Lrad", "amb", "dif")] + [("dr", ct.c_double * 6), ("dth", ct.c_double * 20), ("wire_w", ct.c_double), ("wire_h", ct.c_double),
        ("col", D3 * 4), ("wcol", D3), ("ncol", D3), ("wall", D3), ("tex", ct.c_double), ("hole", ct.c_double), ("fade", ct.c_double), ("seed", ct.c_int64),
        ("nd", ct.c_int64), ("L2", D3), ("L2rad", ct.c_double), ("dif2", ct.c_double), ("lcol", D3), ("acol", D3)] + [
        (k, ct.c_double) for k in ("spur", "ring_w", "num_st", "num_sl", "num_r", "num_ring", "sur_r")] + [("sur", D3), ("alpha", ct.c_double),
        ("logo", (ct.c_double * 4) * 6), ("logoc", D3 * 6), ("d", Dart * MAXD)]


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


U = lambda rng, a, b: float(rng.uniform(a, b))
POINT_C = [(0.45, 0.45, 0.46), (0.25, 0.25, 0.26), (0.06, 0.06, 0.06), (0.12, 0.10, 0.08), (0.50, 0.47, 0.40)]
BARREL_C = [(0.45, 0.45, 0.46), (0.25, 0.25, 0.26), (0.05, 0.05, 0.055), (0.03, 0.03, 0.03), (0.10, 0.09, 0.08), (0.16, 0.14, 0.12), (0.45, 0.33, 0.12), (0.15, 0.20, 0.40)]
SHAFT_C = [(0.04, 0.04, 0.045), (0.80, 0.80, 0.78), (0.70, 0.68, 0.66), (0.60, 0.05, 0.05), (0.06, 0.12, 0.55), (0.04, 0.30, 0.10), (0.70, 0.45, 0.02), (0.4, 0.4, 0.42)]
FLIGHT_C = SHAFT_C + [(0.80, 0.55, 0.03), (0.50, 0.04, 0.45), (0.04, 0.45, 0.50), (0.60, 0.58, 0.56), (0.55, 0.55, 0.60)]


def make_scene(seed: int, dom: str = "grund", nd: int | None = None) -> Scene:
    """dom: grund | brett | licht | optik"""
    rng = np.random.default_rng(seed)
    for _ in range(500):
        sc = Scene()
        D = rng.uniform(560, 1300)
        az = np.radians(rng.uniform(0, 55) * rng.choice([-1, 1]))
        el = np.radians(rng.uniform(-18, 25))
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
    sc.wire_w, sc.wire_h = U(rng, 0.35, 1.5), U(rng, 0.2, 1.5)
    sc.ring_w, sc.spur = sc.wire_w * U(rng, 0.6, 1.2), U(rng, 0, 16) if rng.random() < 0.75 else 0.0
    # Zwei ausgedehnte Lichter und Raumlicht. Zimmerdecke, Fenster, Ringlicht: von hart bis fast schattenlos
    sc.L[:] = [U(rng, -900, 900), U(rng, 100, 1500), U(rng, 400, 1800)]
    sc.L2[:] = [U(rng, -1500, 1500), U(rng, -300, 1500), U(rng, 400, 2200)]
    sc.Lrad, sc.L2rad = float(np.exp(U(rng, 1.6, 5.5))), float(np.exp(U(rng, 3, 6)))
    sh = U(rng, 0.0, 0.75)
    ex = U(rng, 0.8, 1.2)
    q = U(rng, 0.3, 1.0)
    sc.dif, sc.dif2, sc.amb = ex * sh * 1.5 * q, ex * sh * 1.5 * (1 - q), ex * (1 - 0.8 * sh)
    warm = lambda a, b: D3(float(np.exp(rng.uniform(a, b))), 1.0, float(np.exp(-rng.uniform(a, b) * 1.3)))
    sc.lcol, sc.acol = warm(-0.05, 0.25), warm(-0.12, 0.25)
    for k, (b, j) in enumerate([((0.030, 0.026, 0.024), 0.45), ((0.70, 0.52, 0.30), 0.15), ((0.55, 0.03, 0.035), 0.22), ((0.07, 0.25, 0.06), 0.35)]):
        sc.col[k] = _color(rng, b, j)
    w = float(np.exp(U(rng, np.log(0.05), np.log(0.65))))
    sc.wcol = _color(rng, (w, w * U(rng, 0.88, 1.0), w * U(rng, 0.7, 1.0)), 0.06)
    sc.ncol = _color(rng, (0.78, 0.76, 0.74), 0.15)
    sc.num_st, sc.num_sl, sc.num_r = U(rng, 0.6, 1.9), U(rng, -0.25, 0.25), U(rng, 190, 205)
    sc.num_ring = U(rng, 0.5, 1.1) if rng.random() < 0.6 else 0.0
    sc.sur_r = U(rng, 300, 380) if rng.random() < 0.65 else 0.0
    sc.sur = D3(*(np.exp(U(rng, np.log(0.01), np.log(0.12))) * rng.uniform(0.7, 1.3, 3)))
    for q in range(6):  # erfundene Aufdrucke im schwarzen Rand
        on = rng.random() < 0.55
        sc.logo[q][:] = [U(rng, 0, 2 * np.pi), U(rng, 10, 45) if on else 0.0, U(rng, 179, 190), U(rng, 2.5, 7)]
        sc.logoc[q] = _color(rng, [(0.75, 0.60, 0.35), (0.75, 0.75, 0.75), (0.60, 0.03, 0.04), (0.05, 0.10, 0.5), (0.05, 0.3, 0.08)][rng.choice(5, p=[0.3, 0.3, 0.25, 0.1, 0.05])], 0.15)
    sc.wall = D3(*(np.exp(U(rng, np.log(0.05), np.log(0.8))) * rng.uniform(0.75, 1.25, 3)).clip(0.01, 0.95))
    sc.tex, sc.hole, sc.fade = U(rng, 0.03, 0.35), U(rng, 0, 0.30) ** 1.0, U(rng, 0, 0.6) if rng.random() < 0.4 else 0.0
    sc.seed = int(rng.integers(1, 2**31))
    n = nd if nd is not None else int(rng.choice([0, 1, 2, 3], p=[0.08, 0.37, 0.30, 0.25]))
    # ein Dartsatz je Bild, wie im Spiel
    Lp, Lb, Ls, Lf = rng.uniform(24, 41), rng.uniform(38, 58), rng.uniform(22, 50), rng.uniform(36, 48)
    rp, rb, rs, Wf = rng.uniform(1.0, 1.25), rng.uniform(2.8, 4.2), rng.uniform(1.9, 3.1), rng.uniform(12, 25)
    cf2, sper, tap, ks, mark = SHAFT_C[rng.integers(len(SHAFT_C))], U(rng, 3, 14) if rng.random() < 0.5 else 0.0, U(rng, 3, 16), U(rng, 0.03, 0.6), U(rng, 0.2, 0.5) if rng.random() < 0.5 else 0.0
    sc.alpha = U(rng, 0.45, 0.95) if rng.random() < 0.5 else 1.0
    cp, cb, cs, cf = (cols[rng.integers(len(cols))] for cols in (POINT_C, BARREL_C, SHAFT_C, FLIGHT_C))
    gper, gamp = rng.uniform(1.4, 5.5), rng.uniform(0, 0.75)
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
        pitch, yaw = np.radians(rng.normal(6, 10)), np.radians(rng.normal(0, 8))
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
        vis_len = float(np.clip(rng.gamma(4.0, 3.6), 3.5, Lp - 3))  # sichtbare Nadel, in den Fotos meist 8 bis 16 mm
        pen = Lp - vis_len
        d.sp, d.Lb, d.Ls, d.Lf = Lp - pen, Lb, Ls, Lf
        d.rp, d.rb, d.rs, d.W = rp, rb, rs, Wf
        d.cp, d.cb, d.cs, d.cf = _color(rng, cp, 0.05), _color(rng, cb, 0.05), _color(rng, cs, 0.05), _color(rng, cf, 0.05)
        d.gper, d.gamp, d.rh, d.dark = gper, gamp, rng.uniform(1.0, 2.6), rng.uniform(0.0, 0.9)
        d.cf2, d.sper, d.tap, d.ks, d.mark = D3(*cf2), sper, tap, ks, mark
    sc._Lp = Lp
    return sc


def cam_params(seed: int, dom: str = "echt") -> dict:
    """Kamera und Bildverarbeitung: Farbstich, Kontrastkurve, Sättigung, Nachschärfung, JPEG. Bereiche umschließen die gemessenen Fotos."""
    rng = np.random.default_rng(seed ^ 0x5F3759DF)
    dark = rng.random() < 0.25
    return dict(blur=rng.uniform(0.45, 1.5), noise=float(np.exp(rng.uniform(np.log(0.4), np.log(9 if dark else 5)))), wb=np.exp([rng.uniform(-0.12, 0.30), rng.normal(0, 0.05), -rng.uniform(-0.15, 0.62)]),
                exp=float(np.exp(rng.uniform(-1.3, -0.3) if dark else rng.uniform(-0.45, 0.45))), kurve=rng.uniform(0, 0.9), sat=rng.uniform(0.85, 1.6), schwarz=rng.uniform(0, 0.07),
                scharf=rng.uniform(0, 1.6), scharf_s=rng.uniform(0.7, 1.8), nsig=rng.uniform(0, 0.9), jpeg=int(rng.integers(62, 98)), seed=int(rng.integers(2**31)))


def entwickle(buf: np.ndarray, cam: dict, rng) -> np.ndarray:
    """Lineare Helligkeit → 8-Bit-Bild (RGB), ohne JPEG."""
    x = np.clip(buf * np.float32(cam["exp"] * cam["wb"]), 0, 1) ** np.float32(1 / 2.2)
    x = np.clip((x - cam["schwarz"]) / (1 - cam["schwarz"]), 0, 1)
    x = (1 - cam["kurve"]) * x + cam["kurve"] * x * x * (3 - 2 * x)
    g = (x @ np.float32([0.3, 0.59, 0.11]))[..., None]
    x = g + (x - g) * np.float32(cam["sat"])
    n = rng.standard_normal(x.shape, dtype=np.float32)
    if cam["nsig"] > 0.3:
        n = cv2.GaussianBlur(n, (0, 0), cam["nsig"]) * (1 + 2.2 * cam["nsig"])
    x = x * 255 + n * np.float32(cam["noise"]) * (0.6 + 0.4 * np.sqrt(np.clip(x, 0, 1)))
    x = x + cam["scharf"] * (x - cv2.GaussianBlur(x, (0, 0), cam["scharf_s"]))
    return np.clip(x + 0.5, 0, 255).astype(np.uint8)


def shoot(sc: Scene, cam: dict, x0: int, y0: int, w: int, h: int, n: int = 3) -> np.ndarray:
    m = 8
    buf = np.zeros((h + 2 * m, w + 2 * m, 3), np.float32)
    _lib.render(sc, x0 - m, y0 - m, w + 2 * m, h + 2 * m, n, buf)
    buf = cv2.GaussianBlur(buf, (0, 0), cam["blur"])
    im = entwickle(buf, cam, np.random.default_rng(cam["seed"] + x0 * 7919 + y0))
    _, c = cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, cam["jpeg"]])
    return np.ascontiguousarray(cv2.imdecode(c, 1)[m:-m, m:-m, ::-1])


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
