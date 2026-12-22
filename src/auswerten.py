"""Stufe 3: alle Hypothesen in einem Lauf auswerten. Schwellen kommen nur aus 'kal', Modelle nur aus 'dev'."""
import json, pickle, sys
import numpy as np
import decide as D, geometry as G

VER = ["B0-640 Produktionsregel", "B0-nativ Produktionsregel", "B0-640 kalibriert", "B0-nativ kalibriert", "V1", "V2", "V3", "V4", "V5", "V6", "K", "K5", "Kp", "K5p"]
key = lambda v: v.replace("-", "_")
rng = np.random.default_rng(1)
sets = {k: D.load(k) for k in ("dev", "kal", "test", "v_brett", "v_licht", "v_optik")}
print({k: (len(v), sum(len(r["truth"]) for r in v)) for k, v in sets.items()})
m = D.train_models(sets["dev"])
for k, v in sets.items():
    if k != "dev":
        D.raw_conf(v)
        D.apply_conf(v, m)
print("Modelle:", {k: (np.round(v, 3).tolist() if not isinstance(v, dict) else v) for k, v in m.items()})
T = {}
for v in VER:
    if "Produktion" in v:
        continue
    for s in ("kal", "test", "v_brett", "v_licht", "v_optik"):
        T[v, s] = D.table(sets[s], key(v), m)
    print("Tabelle", v, flush=True)
pickle.dump((T, m), open(D.DATA + "/tabellen.pkl", "wb"))
res = {}
for v in VER:
    r = {}
    prod = "Produktion" in v
    b = v.replace("Produktionsregel", "kalibriert") if prod else v
    tau = None if prod else D.threshold(T[b, "kal"][0])
    r["schwelle"] = tau if tau is None or np.isfinite(tau) else "keine Schwelle hält die Grenze"
    for s in ("kal", "test", "v_brett", "v_licht", "v_optik"):
        A, nt = T[b, s]
        acc = A[:, 7] == 1 if prod else A[:, 1] >= tau
        q = D.rate(A, nt, acc)
        vis = A[:, 4] == 1
        hit = A[:, 3] >= 0
        occ = nt[:, 0].sum() - nt[:, 1].sum()
        oc = hit & ~vis
        q["verdeckt"] = dict(n=int(occ), angenommen=int((acc & oc).sum()), falsch=int((acc & oc & (A[:, 2] == 0)).sum()), abdeckung=float((acc & oc).sum() / max(occ, 1)))
        q["ort_median"] = float(np.nanmedian(A[hit & vis, 5])) if (hit & vis).any() else None
        q["ort_p95"] = float(np.nanpercentile(A[hit & vis, 5], 95)) if (hit & vis).any() else None
        q["feld_richtig_ohne_enthaltung"] = float(((A[:, 2] == 1) & hit).sum() / nt[:, 0].sum())
        q["gefunden_sichtbar"] = float((hit & vis).sum() / nt[:, 1].sum())
        if not prod and np.isfinite(A[hit & vis, 6]).any():
            q["ueberdeckung95"] = float(np.nanmean(A[hit & vis, 6] <= 0.95))
        near = A[:, 8] < 3
        q["drahtnah"] = dict(abdeckung=float((acc & hit & near).sum() / max((hit & near).sum(), 1)), falsch=int((acc & hit & near & (A[:, 2] == 0)).sum()), angenommen=int((acc & hit & near).sum()))
        r[s] = q
    res[v] = r
    t = r["test"]
    print("%-26s tau %s | Test: angen. %4d falsch %3d Rate %s ub95 %.2f%% Abd. %.1f%% | Ort Med %s P95 %s | ohne Enth. %.1f%% | Ueberd. %s | verdeckt %s" % (
        v, "-" if tau is None else "%.4f" % tau, t["angenommen"], t["falsch"], "-" if t["rate"] is None else "%.2f%%" % (100 * t["rate"]), 100 * t["grenze95"], 100 * t["abdeckung"],
        t["ort_median"] and round(t["ort_median"], 2), t["ort_p95"] and round(t["ort_p95"], 2), 100 * t["feld_richtig_ohne_enthaltung"], round(t.get("ueberdeckung95", np.nan), 3), t["verdeckt"]))
    for s in ("v_brett", "v_licht", "v_optik"):
        q = r[s]
        print("      %-8s angen. %4d falsch %3d ub95 %.2f%% Abd. %.1f%% Ort %s" % (s, q["angenommen"], q["falsch"], 100 * q["grenze95"], 100 * q["abdeckung"], q["ort_median"] and round(q["ort_median"], 2)))


# ---------- Hypothesen ----------
def boot(f, n, B=1000):
    x = [f(rng.integers(0, n, n)) for _ in range(B)]
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


test = sets["test"]
N = len(test)


def perdart(v, s="test"):
    """Ortsfehler je sichtbarem Dart als Wörterbuch (Bild, Dart) -> mm"""
    A, _ = T[v, s]
    return {(int(a[0]), int(a[3])): a[5] for a in A if a[3] >= 0 and a[4] == 1}


def paired(a, b):
    A, B = perdart(a), perdart(b)
    k = sorted(set(A) & set(B))
    return np.array([i for i, _ in k]), np.array([A[x] for x in k]), np.array([B[x] for x in k])


def ratio(a, b):
    im, x, y = paired(a, b)
    idx = [np.nonzero(im == i)[0] for i in range(N)]
    f = lambda s: np.median(x[np.concatenate([idx[i] for i in s])]) / np.median(y[np.concatenate([idx[i] for i in s])])
    return float(np.median(x) / np.median(y)), boot(f, N, 400), len(x), float(np.median(x)), float(np.median(y))


H = {}
v, ci, n, a, b = ratio("B0-640 kalibriert", "B0-nativ kalibriert")
H["H1"] = dict(wert=v, ci=ci, n=n, median=[a, b], bestaetigt=v >= 1.5)
g4, gr = [], []
for r in test:
    P, uv = r["grid"]
    h = r["B0_nativ"]["H"]
    g4.append(np.nan if h is None else np.sqrt(np.mean(np.sum((G.apply(h, uv) - P) ** 2, 1))))
    gr.append(np.nan if r["fit"] is None else np.sqrt(np.mean(np.sum((G.to_board(r["fit"]["q"], uv) - P) ** 2, 1))))
g4, gr = np.array(g4), np.array(gr)
ok = np.isfinite(g4) & np.isfinite(gr)
H["H2"] = dict(wert=float(gr[ok].mean() / g4[ok].mean()), ci=boot(lambda s: gr[s][ok[s]].mean() / g4[s][ok[s]].mean(), N), mittel=[float(gr[ok].mean()), float(g4[ok].mean())], median=[float(np.median(gr[ok])), float(np.median(g4[ok]))],
               p95=[float(np.percentile(gr[ok], 95)), float(np.percentile(g4[ok], 95))], ohne_kalibrierung=[int(np.isnan(gr).sum()), int(np.isnan(g4).sum())], drei_punkte=int(sum(r["B0_nativ"]["ncal"] == 3 for r in test)), bestaetigt=bool(gr[ok].mean() / g4[ok].mean() <= 0.5))
v, ci, n, a, b = ratio("V2", "V1")
H["H3"] = dict(wert=v, ci=ci, n=n, median=[a, b], bestaetigt=v <= 0.8)
q = res["K"]["test"]["ueberdeckung95"]
H["H4"] = dict(wert=q, bestaetigt=0.92 <= q <= 0.98)
c0, c1 = res["K"]["test"]["abdeckung"], res["Kp"]["test"]["abdeckung"]
H["H5"] = dict(wert=c1 - c0, von=c0, auf=c1, lokal=[res["K5"]["test"]["abdeckung"], res["K5p"]["test"]["abdeckung"]], bestaetigt=bool(c1 - c0 >= 0.05 and res["Kp"]["test"]["grenze95"] < 0.01))
k, b = res["K"]["test"], res["B0-nativ kalibriert"]["test"]
H["H6"] = dict(grenze95=k["grenze95"], abdeckung=k["abdeckung"], bestand=b["abdeckung"], bestaetigt=bool(k["grenze95"] < 0.01 and k["abdeckung"] >= 0.8 and k["abdeckung"] - b["abdeckung"] >= 0.1))
occ = {}
for v in VER:
    if "Produktion" in v:
        continue
    A, nt = T[v, "test"]
    o = (A[:, 3] >= 0) & (A[:, 4] == 0)
    tot = nt[:, 0].sum() - nt[:, 1].sum()
    # bestmögliche Schwelle nur für verdeckte Kontakte, also zugunsten des Verfahrens
    S, bad = A[o, 1], 1 - A[o, 2]
    j = np.argsort(-S)
    c = np.cumsum(bad[j])
    good = [(i + 1) / tot for i in range(len(j)) if c[i] / (i + 1) < 0.01]
    occ[v] = dict(max_abdeckung_unter_1_prozent=float(max(good, default=0)), feld_richtig=float((bad == 0).sum() / max(tot, 1)))
H["H7"] = dict(je_verfahren=occ, K_angenommen=res["K"]["test"]["verdeckt"], bestaetigt=bool(all(x["max_abdeckung_unter_1_prozent"] <= 0.5 for x in occ.values()) and res["K"]["test"]["verdeckt"]["abdeckung"] <= 0.05))
H["H8"] = dict(wert=res["V3"]["test"]["ort_median"], bestaetigt=bool(res["V3"]["test"]["ort_median"] <= 2))
A, nt = T["V4", "test"]
s = (A[:, 3] >= 0) & (A[:, 4] == 1) & (A[:, 9] >= 20)
H["H9"] = dict(wert=float(np.median(A[s, 5])), n=int(s.sum()), anteil_darts=float(s.sum() / nt[:, 1].sum()), bestaetigt=bool(np.median(A[s, 5]) <= 1))
H["H10"] = dict(grenzen={s: res["K"][s]["grenze95"] for s in ("v_brett", "v_licht", "v_optik")}, bestaetigt=bool(all(res["K"][s]["grenze95"] < 0.01 for s in ("v_brett", "v_licht", "v_optik"))))
print(json.dumps(H, indent=1, ensure_ascii=False, default=float))
json.dump(dict(verfahren=res, hypothesen=H, modelle={k: (np.asarray(v).tolist() if not isinstance(v, dict) else v) for k, v in m.items()}), open("../ergebnisse/ergebnisse.json", "w"), indent=1, ensure_ascii=False, default=float)
