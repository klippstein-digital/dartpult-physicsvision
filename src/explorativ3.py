"""Explorativ, nach Auswertung des Testsatzes: Was versagt bei fremdem Brett, Licht und Objektiv zuerst, Geometrie oder Erkennung?"""
import json, pickle, warnings
import numpy as np
import decide as D, geometry as G

warnings.filterwarnings("ignore")
T, m = pickle.load(open(D.DATA + "/tabellen.pkl", "rb"))
R = json.load(open("../ergebnisse/ergebnisse.json"))["verfahren"]
out = {}
for s in ("test", "v_brett", "v_licht", "v_optik"):
    recs = D.load(s)
    g4, gr, nc = [], [], []
    for r in recs:
        P, uv = r["grid"]; h = r["B0_nativ"]["H"]
        nc.append(r["B0_nativ"]["ncal"])
        g4.append(np.nan if h is None else np.sqrt(np.mean(np.sum((G.apply(h, uv) - P) ** 2, 1))))
        gr.append(np.nan if r["fit"] is None else np.sqrt(np.mean(np.sum((G.to_board(r["fit"]["q"], uv) - P) ** 2, 1))))
    g4, gr, nc = np.array(g4), np.array(gr), np.array(nc)
    q = dict(bilder=len(recs), kalibrierpunkte={str(k): int((nc == k).sum()) for k in sorted(set(nc.tolist()))},
             vier_punkte=dict(fehlt=int(np.isnan(g4).sum()), median=float(np.nanmedian(g4)), p95=float(np.nanpercentile(g4, 95)), median_nur_4=float(np.nanmedian(g4[nc == 4]))),
             ringmetrik=dict(fehlt=int(np.isnan(gr).sum()), median=float(np.nanmedian(gr)), p95=float(np.nanpercentile(gr, 95)), maximum=float(np.nanmax(gr))))
    four = nc == 4
    for v in ("B0-nativ kalibriert", "V1", "K"):
        A, nt = T[v, s]
        i = A[:, 0].astype(int)
        hit = A[:, 3] >= 0
        q[v] = dict(gefunden_sichtbar=float((hit & (A[:, 4] == 1)).sum() / nt[:, 1].sum()), feld_richtig=float((A[:, 2] == 1).sum() / nt[:, 0].sum()), feld_richtig_nur_4_punkte=float(((A[:, 2] == 1) & four[i]).sum() / nt[four, 0].sum()),
                    feld_richtig_unter_gefundenen=float((A[hit, 2] == 1).mean()))
        if v != "B0-nativ kalibriert":
            acc = A[:, 1] >= R[v]["schwelle"]
            q[v].update(angenommen=int(acc.sum()), scheinpunkte=int((acc & ~hit).sum()), falsches_feld=int((acc & hit & (A[:, 2] == 0)).sum()))
    out[s] = q
json.dump(out, open("../ergebnisse/explorativ_verschiebung.json", "w"), indent=1, ensure_ascii=False)
for s, q in out.items():
    print(s, json.dumps(q, ensure_ascii=False))
print("Treffer ohne Fehler, die für < 1 % nötig sind:", next(n for n in range(1, 999) if D.ub(0, n) < 0.01), "mit einem Fehler:", next(n for n in range(2, 999) if D.ub(1, n) < 0.01))
