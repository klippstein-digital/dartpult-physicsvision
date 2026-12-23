"""E1: Prinzipgrenze von V3 (Doppelverhältnis) und V4 (Schattenschnitt) auf Messwertebene, ohne Netz und mit perfekter Brettgeometrie."""
import json
import numpy as np
import scene as S, geometry as G, methods as M

rng = np.random.default_rng(5)


def true_fit(sc):
    R = np.array(sc.R[:]).reshape(3, 3); t = -R @ np.array(sc.O[:])
    return np.append(G.h_vec(G.K0 @ np.column_stack([R[:, 0], R[:, 1], t + G.H_WIRE * R[:, 2]])), 0.0)


def v3(noise, prior=True, n=500):
    e, D = [], []
    sd0 = (M.PEN_SD, M.PRI_SD.copy())
    if not prior:
        M.PEN_SD, M.PRI_SD = 1e4, np.array([1e2, 1e2])
    for seed in range(50000, 50000 + n):
        sc = S.make_scene(seed, nd=1); sc.f, sc.cx, sc.cy, sc.k1 = 1390.0, 540.0, 960.0, 0.0
        d = sc.d[0]; C, a = np.array(d.C[:]), np.array(d.a[:])
        s = np.array([d.sp, d.sp + d.Lb, d.sp + d.Lb + d.Ls + d.Lf])
        uv = S.project(sc, C + s[:, None] * a)
        ax = uv[1] - uv[0]; ax /= np.linalg.norm(ax); m = uv[:2].mean(0)
        b = (uv - m) @ ax + rng.normal(0, 1, 3) * noise * np.array([1, 1, 2])
        class Q:  # nur die Umrechnung lokale -> native Pixel wird gebraucht
            native = staticmethod(lambda p: np.asarray(p, float))
        r = M.axis3d(M.Pose(true_fit(sc)), Q, dict(m=m, a=ax, b0=b[0], b1=b[1], b2=b[2]), (sc._Lp, d.Lb, d.Ls + d.Lf))
        if r is not None:
            e.append(np.hypot(r["x"][0] - C[0], r["x"][1] - C[1])); D.append(np.linalg.norm(sc.O[:]))
    M.PEN_SD, M.PRI_SD = sd0
    e, D = np.array(e), np.array(D)
    return dict(median=float(np.median(e)), p95=float(np.percentile(e, 95)), nah=float(np.median(e[D < 800])), fern=float(np.median(e[D > 1000])))


def v4(n=4000):
    """Schnitt zweier Geraden mit 0,2 px (Pfeil) und 0,5 px (Schatten) Querstreuung am Kontakt."""
    out = {}
    for lo, hi in ((5, 10), (10, 20), (20, 40), (40, 90)):
        g = np.radians(rng.uniform(lo, hi, n))
        e = np.hypot(rng.normal(0, 0.2, n) / np.tan(g) + rng.normal(0, 0.5, n) / np.sin(g), 0.2) / 1.5  # px -> mm bei 1,5 px/mm
        out["%d-%d Grad" % (lo, hi)] = float(np.median(np.abs(e)))
    return out


res = dict(V3={("%.2f px" % s): v3(s) for s in (0.1, 0.25, 0.5, 1.0)}, V3_ohne_vorwissen={("%.2f px" % s): v3(s, False) for s in (0.1, 0.5)}, V4_median_mm=v4())
json.dump(res, open("../ergebnisse/mc_achse.json", "w"), indent=1)
print(json.dumps(res, indent=1))
