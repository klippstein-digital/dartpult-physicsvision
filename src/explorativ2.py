"""Explorativ, nicht vorab festgelegt, erst nach Auswertung des Testsatzes geschrieben:
(a) Woran liegt der Vorsprung der Ringmetrik?  (b) Was bringt es dem Bestand, nur die 3-Punkt-Notlösung zu entfernen?
(c) Warum fragt K nach?  (d) Was sind die falsch angenommenen Treffer?  (e) Streuung über Bilder statt über Treffer."""
import json, pickle, warnings
import numpy as np
import decide as D, geometry as G

warnings.filterwarnings("ignore")
T, m = pickle.load(open(D.DATA + "/tabellen.pkl", "rb"))
R = json.load(open("../ergebnisse/ergebnisse.json"))["verfahren"]
kal, test = D.load("kal"), D.load("test")
D.raw_conf(test); D.apply_conf(test, m)
out = {}
# (a) Geometriefehler getrennt nach Zahl der gefundenen Kalibrierpunkte
g4, gr, nc = [], [], []
for r in test:
    P, uv = r["grid"]; h = r["B0_nativ"]["H"]
    g4.append(np.nan if h is None else np.sqrt(np.mean(np.sum((G.apply(h, uv) - P) ** 2, 1))))
    gr.append(np.sqrt(np.mean(np.sum((G.to_board(r["fit"]["q"], uv) - P) ** 2, 1)))); nc.append(r["B0_nativ"]["ncal"])
g4, gr, nc = map(np.array, (g4, gr, nc))
out["geometrie"] = {str(k): dict(bilder=int((nc == k).sum()), vier_punkte_mittel=float(np.nanmean(g4[nc == k])), vier_punkte_median=float(np.nanmedian(g4[nc == k])), ringmetrik_mittel=float(gr[nc == k].mean())) for k in (3, 4)}
# (b) Bestand ohne Notlösung
def sub(v, s, recs):
    A, nt = T[v, s]
    ok = np.array([r[v.split(" ")[0].replace("-", "_")]["ncal"] == 4 for r in recs])
    return A[ok[A[:, 0].astype(int)]], nt, ok
for v in ("B0-640 kalibriert", "B0-nativ kalibriert"):
    K, _, _ = sub(v, "kal", kal); A, nt, ok = sub(v, "test", test)
    tau = D.threshold(K)
    P = D.rate(A, nt, A[:, 7] == 1); Q = D.rate(A, nt, A[:, 1] >= tau)
    o = np.argsort(-A[:, 1]); B = A[o]; B = B[B[:, 1] > 0]
    c, w = np.cumsum(B[:, 3] >= 0) / nt[:, 0].sum(), np.cumsum(B[:, 2] == 0) / np.arange(1, len(B) + 1)
    out[v + " ohne Notlösung"] = dict(bilder_mit_4_punkten=int(ok.sum()), schwelle=tau if np.isfinite(tau) else None, kalibriert=Q, produktionsregel=P, kurve={str(int(100 * x)): float(w[min(np.searchsorted(c, x), len(w) - 1)]) for x in (.05, .1, .2, .3, .4, .5, .6, .7)})
# (c) Gründe für Nachfragen
for v in ("V1", "K"):
    tau = R[v]["schwelle"]; key = "V1" if v == "V1" else "V2"
    n = dict(gesamt=0, verdeckt=0, nicht_gefunden=0, echtheit=0, draht=0, gezaehlt=0, falsch=0, geprueft=0)
    for r in test:
        hs = D.hits(r, v, m); a = D.match(hs, r["truth"])
        for i, t in enumerate(r["truth"]):
            n["gesamt"] += 1
            k = np.nonzero(a == i)[0]
            if not t["contact_visible"]: n["verdeckt"] += 1; continue
            if not len(k): n["nicht_gefunden"] += 1; continue
            h = hs[k[0]]
            if h["S"] >= tau: n["gezaehlt"] += 1; n["falsch"] += t["field"] != h["f"]; continue
            c = min(r[key], key=lambda d: np.hypot(*(d["uv"] - t["uv"])))["conf"]
            if c < tau: n["echtheit"] += 1  # schon die Echtheit allein liegt unter der Schwelle
            elif h["S"] == 0: n["geprueft"] += 1  # nur die Kontrollprüfungen schlagen an
            else: n["draht"] += 1  # erst die Feldwahrscheinlichkeit drückt unter die Schwelle
    out["gruende " + v] = n
# (d) die Fehler
for v in ("V1", "K"):
    A, nt = T[v, "test"]; tau = R[v]["schwelle"]; L = []
    for q in A[(A[:, 1] >= tau) & (A[:, 2] == 0)]:
        r = test[int(q[0])]; hs = D.hits(r, v, m); h = [h for h in hs if abs(h["S"] - q[1]) < 1e-9][0]
        t = r["truth"][int(q[3])] if q[3] >= 0 else None
        L.append(dict(seed=r["seed"], gezaehlt=h["f"], wahr=t and t["field"], sichtbar=t and t["contact_visible"], fehler_mm=None if np.isnan(q[5]) else float(q[5]), draht_mm=t and t["wire"], S=float(q[1]), darts=len(r["truth"])))
    out["fehler " + v] = L
# (e) Klumpen: ganze Bilder ziehen
rng = np.random.default_rng(5)
for v in ("V1", "K"):
    A, nt = T[v, "test"]; tau = R[v]["schwelle"]; acc = A[:, 1] >= tau
    na, nf, nh = (np.bincount(A[s, 0].astype(int), minlength=len(nt)) for s in (acc, acc & (A[:, 2] == 0), acc & (A[:, 3] >= 0)))
    I = rng.integers(0, len(nt), (4000, len(nt)))
    out["bootstrap " + v] = dict(rate95=float(np.quantile(nf[I].sum(1) / na[I].sum(1), 0.95)), abdeckung=[float(q) for q in np.quantile(nh[I].sum(1) / nt[I, 0].sum(1), [0.025, 0.975])])
json.dump(out, open("../ergebnisse/explorativ_ursachen.json", "w"), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(out, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
