"""E1: Anteil sichtbarer Kontakte nach Winkel zwischen Blickrichtung und Pfeilachse, ohne Bild und ohne Netz."""
import json
import numpy as np
import scene as S

R = {1: [], 3: []}
for s in range(800000, 806000):
    n = 1 if s % 2 else 3
    sc = S.make_scene(s, nd=n)
    R[n] += [(t["view_axis_deg"], t["contact_visible"]) for t in S.truth(sc)]
out = {}
for n, v in R.items():
    a, b = np.array(v, float).T
    out[f"{n} Dart(s)"] = dict(gesamt=float(b.mean()), klassen={f"{lo}-{hi}": dict(n=int(((a >= lo) & (a < hi)).sum()), sichtbar=float(b[(a >= lo) & (a < hi)].mean())) for lo, hi in ((0, 6), (6, 9), (9, 12), (12, 20), (20, 30), (30, 45), (45, 70)) if ((a >= lo) & (a < hi)).any()})
json.dump(out, open("../ergebnisse/mc_sichtbarkeit.json", "w"), indent=1)
print(json.dumps(out))
