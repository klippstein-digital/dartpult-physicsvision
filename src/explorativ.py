"""Explorativ, nicht vorab festgelegt: Was begrenzt die Abdeckung?
Die Echtheitsfrage (steckt dort ein Dart mit sichtbarem Kontakt?) wird aus der Wahrheit beantwortet, die gemessene Lage bleibt unverändert.
Übrig bleibt, was Geometrie, Ortsmessung und Entscheidung leisten."""
import json, warnings
import numpy as np
import decide as D

warnings.filterwarnings("ignore")
dev = D.load("dev")
m = D.train_models(dev)
sets = {k: D.load(k) for k in ("kal", "test", "v_brett", "v_licht", "v_optik")}
for v in sets.values():
    D.raw_conf(v); D.apply_conf(v, m)
    for r in v:
        P = np.array([t["uv"] for t in r["truth"] if t["contact_visible"]]).reshape(-1, 2)
        real = lambda uv: float(len(P) > 0 and np.min(np.linalg.norm(P - uv, axis=1)) < 6)
        for k in ("B0_nativ", "B0_640"):
            it = [q for q in D.items(r, k) if real(q[0])]
            # je echtem Kontakt nur die nächste Spitze
            keep = []
            for p in P:
                d = [np.linalg.norm(q[0] - p) for q in it]
                if d and min(d) < 6:
                    keep.append(it[int(np.argmin(d))][0])
            r[k]["tips"], r[k]["conf"] = np.array(keep).reshape(-1, 2), np.ones(len(keep))
        for k in ("V1", "V2"):
            for d in r.get(k, []):
                d["conf"] = real(d["uv"])
            for p in P:
                c = sorted((d for d in r.get(k, []) if d["conf"] == 1 and np.linalg.norm(d["uv"] - p) < 6), key=lambda d: np.linalg.norm(d["uv"] - p))
                for d in c[1:]:
                    d["conf"] = 0.0
out = {}
for v in ("B0-640 kalibriert", "B0-nativ kalibriert", "V1", "V5", "V2", "K", "K5", "Kp", "K5p"):
    K, _ = D.table(sets["kal"], v.replace("-", "_"), m)
    tau = D.threshold(K)
    out[v] = dict(schwelle=tau if np.isfinite(tau) else "keine Schwelle hält die Grenze")
    for s in ("test", "v_brett", "v_licht", "v_optik"):
        A, nt = D.table(sets[s], v.replace("-", "_"), m)
        q = D.rate(A, nt, A[:, 1] >= tau)
        near = (A[:, 3] >= 0) & (A[:, 8] < 3)
        q["drahtnah_abdeckung"] = float(((A[:, 1] >= tau) & near).sum() / max(near.sum(), 1))
        q["obergrenze_gefunden"] = float((A[:, 3] >= 0).sum() / nt[:, 0].sum())
        out[v][s] = q
    t = out[v]["test"]
    print("%-20s tau %.3f Abd. %.1f%% (gefunden %.1f%%) falsch %d/%d ub95 %.2f%% | drahtnah %.1f%% | " % (v, tau, 100 * t["abdeckung"], 100 * t["obergrenze_gefunden"], t["falsch"], t["angenommen"], 100 * t["grenze95"], 100 * t["drahtnah_abdeckung"])
          + " ".join("%s %.1f%%/ub %.2f%%" % (s, 100 * out[v][s]["abdeckung"], 100 * out[v][s]["grenze95"]) for s in ("v_brett", "v_licht", "v_optik")), flush=True)
json.dump(out, open("../ergebnisse/explorativ_echtheit.json", "w"), indent=1, default=float)
