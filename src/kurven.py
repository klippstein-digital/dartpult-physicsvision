"""Risiko-Abdeckungs-Kurven für die Studie aus den gespeicherten Tabellen."""
import json, pickle
import numpy as np
import decide as D

T, m = pickle.load(open(D.DATA + "/tabellen.pkl", "rb"))
rows = []
for v, name in (("B0-640 kalibriert", "Bestand 640"), ("B0-nativ kalibriert", "Bestand nativ"), ("V1", "V1"), ("K", "K"), ("K5p", "K5p")):
    A, nt = T[v, "test"]
    n = nt[:, 0].sum()
    o = np.argsort(-A[:, 1]); A = A[o]; A = A[A[:, 1] > 0]
    ok, bad = np.cumsum(A[:, 3] >= 0), np.cumsum(A[:, 2] == 0)
    for c in np.arange(0.05, 1.0, 0.05):
        i = np.searchsorted(ok, c * n)
        if i < len(A):
            rows.append(dict(v=name, c=int(round(100 * c)), r=round(100 * bad[i] / (i + 1), 2)))
json.dump(rows, open("../ergebnisse/risiko_abdeckung.json", "w"))
print(json.dumps(rows))
