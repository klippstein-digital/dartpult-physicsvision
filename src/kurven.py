"""Risiko-Abdeckungs-Kurven für die Studie aus den gespeicherten Tabellen (Testsatz)."""
import json, pickle
import numpy as np
import decide as D

T, m = pickle.load(open(D.DATA + "/tabellen.pkl", "rb"))
test = D.load("test")
vier = np.array([r["B0_nativ"]["ncal"] == 4 for r in test])
rows, grenze = [], {}
for v, name, nur4 in (("B0-640 kalibriert", "Bestand 640", False), ("B0-nativ kalibriert", "Bestand nativ", False), ("B0-nativ kalibriert", "Bestand nativ ohne Notlösung", True), ("V1", "V1", False), ("K", "K", False)):
    A, nt = T[v, "test"]
    n = nt[:, 0].sum()
    if nur4:
        A = A[vier[A[:, 0].astype(int)]]
    A = A[np.argsort(-A[:, 1], kind="stable")]; A = A[A[:, 1] > 0]
    ok, bad = np.cumsum(A[:, 3] >= 0), np.cumsum(A[:, 2] == 0)
    r = bad / np.arange(1, len(A) + 1)
    i = np.nonzero((r < 0.01) & (np.arange(len(A)) >= 100))[0]
    grenze[name] = dict(groesste_abdeckung_unter_1_prozent=float(ok[i[-1]] / n) if len(i) else 0.0, kleinste_rate_ab_10_prozent=float(r[ok / n >= 0.1].min()))
    for c in np.arange(0.05, 1.0, 0.05):
        i = np.searchsorted(ok, c * n)
        if i < len(A):
            rows.append(dict(v=name, c=int(round(100 * c)), r=round(100 * r[i], 2)))
json.dump(dict(kurven=rows, grenze=grenze), open("../ergebnisse/risiko_abdeckung.json", "w"), indent=0, ensure_ascii=False)
for name in grenze:
    print(name, {k: round(100 * x, 2) for k, x in grenze[name].items()}, [(q["c"], q["r"]) for q in rows if q["v"] == name])
