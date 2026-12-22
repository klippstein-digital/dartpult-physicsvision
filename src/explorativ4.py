"""Explorativ, nach Auswertung des Testsatzes: Wie viel trägt die Zwei-Ebenen-Korrektur (Draht über der Faser)? Dazu Selbstprüfung am Restfehler."""
import json, warnings
import numpy as np
import decide as D, geometry as G

warnings.filterwarnings("ignore")
out = {}
for s in ("test", "v_brett", "v_licht", "v_optik"):
    e = {"mit": [], "ohne": [], "ideal": []}
    n = []
    for r in D.load(s):
        if r["fit"] is None:
            continue
        P, uv = r["grid"]
        f = lambda h: np.sqrt(np.mean(np.sum((G.to_board(r["fit"]["q"], uv, h) - P) ** 2, 1)))
        e["mit"].append(f(G.H_WIRE)); e["ohne"].append(f(0.0)); e["ideal"].append(f(r["wire"][1]))
        n.append(r["fit"]["n"])
    out[s] = {k: dict(mittel=float(np.mean(v)), median=float(np.median(v)), p95=float(np.percentile(v, 95))) for k, v in e.items()}
    out[s]["profile_median"] = float(np.median(n))
# Dieselbe Korrektur auf die 4-Punkt-Lösung des Bestands angewandt (nur Bilder mit vier gefundenen Punkten)
a, b = [], []
for r in D.load("test"):
    if r["B0_nativ"]["ncal"] != 4:
        continue
    P, uv = r["grid"]; H = r["B0_nativ"]["H"]
    q = np.append(G.h_vec(np.linalg.inv(H)), 0.0)
    a.append(np.sqrt(np.mean(np.sum((G.apply(H, uv) - P) ** 2, 1)))); b.append(np.sqrt(np.mean(np.sum((G.to_board(q, uv) - P) ** 2, 1))))
out["vier_punkte_test"] = {k: dict(mittel=float(np.mean(v)), median=float(np.median(v)), p95=float(np.percentile(v, 95))) for k, v in (("ohne", a), ("mit", b))}
# Lokale Drahtreferenz: Wie gut findet der Ausgleich die wirkliche Lage jedes Rings und jedes Sektordrahts?
R, T = [], []
for r in D.load("test"):
    R.append([r["dr"][2:], r["fit"]["delta_r"][2:]]); T.append([r["dth"], r["fit"]["delta_t"]])
R, T = np.array(R), np.degrees(np.array(T))
out["drahtlage_test"] = dict(ringe_mm=dict(toleranz=float(R[:, 0].std()), rest=float((R[:, 0] - R[:, 1]).std())), sektordraehte_grad=dict(toleranz=float(T[:, 0].std()), rest=float((T[:, 0] - T[:, 1]).std())))
json.dump(out, open("../ergebnisse/explorativ_zwei_ebenen.json", "w"), indent=1)
for s, q in out.items():
    print(s, {k: ({a: round(b, 3) for a, b in v.items()} if isinstance(v, dict) else v) for k, v in q.items()})
