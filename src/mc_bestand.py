"""E1: Monte-Carlo am Bestand. Kalibrierprüfung und 3-Punkt-Notlösung, ohne jedes Bild."""
import json, sys
import numpy as np
import scene as S, geometry as G

rng = np.random.default_rng(7)
rows = {"4 Punkte": [], "4 Punkte auf dem Draht": [], "3 Punkte + Parallelogramm": []}
rep = {k: [] for k in rows}
wrong = {k: [] for k in rows}
for seed in range(40000, 41000):
    sc = S.make_scene(seed, nd=1)
    a, r = rng.uniform(0, 2 * np.pi, 200), 170 * np.sqrt(rng.random(200))
    P = np.stack([r * np.sin(a), r * np.cos(a), 0 * a], 1)
    uv = S.project(sc, P)
    cal = S.project(sc, np.c_[G.CAL_BOARD, np.zeros(4)]) + rng.normal(0, 0.5, (4, 2))
    calw = S.project(sc, np.c_[G.CAL_BOARD, np.full(4, sc.wire_h)]) + rng.normal(0, 0.5, (4, 2))
    f0 = [S.true_field(sc, *p[:2]) for p in P]
    for name, pts in (("4 Punkte", list(cal)), ("4 Punkte auf dem Draht", list(calw)), ("3 Punkte + Parallelogramm", [None if i == seed % 4 else c for i, c in enumerate(cal)])):
        H = G.swift_calibration(pts)
        b = G.apply(H, uv)
        rows[name].append(np.sqrt(np.mean(np.sum((b - P[:, :2]) ** 2, 1))))
        rep[name].append(G.swift_reprojection(H, pts))
        wrong[name].append(np.mean([x != y for x, y in zip(f0, G.names(*G.fields(b)))]))
out = {k: dict(rms_median_mm=float(np.median(v)), rms_p95_mm=float(np.percentile(v, 95)), reprojektion_max_mm=float(np.max(rep[k])), falsche_felder_prozent=float(100 * np.mean(wrong[k]))) for k, v in rows.items()}
json.dump(out, open("../ergebnisse/mc_bestand.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
