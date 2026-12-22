"""Stufe 2: Unsicherheitsmodelle (nur Entwicklungssatz), Feldwahrscheinlichkeit, Schwellen (nur Kalibriersatz), Auswertung."""
from __future__ import annotations

import glob
import pickle
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.stats import beta, norm, qmc, t as tdist

import geometry as G
from scene import RING

DATA = "/home/claude/pv_data"
NU = 5  # Freiheitsgrade der schweren Ränder
NS = 2048
_u = np.clip(qmc.Sobol(66, seed=3).random(NS), 1e-6, 1 - 1e-6)
Z = norm.ppf(_u[:, :39])
ZT = norm.ppf(_u[:, 40:66])  # unabhängig davon: Fertigungstoleranz der 6 Ringe und 20 Drähte
from scipy.stats import chi2

TS = np.sqrt(NU / chi2.ppf(_u[:, 39], NU))  # macht aus Normal- t-verteilte Bildfehler
TOL_R, TOL_T = 0.3, np.radians(0.15)
_J = np.array([1e-5, 1e-5, 1e-3, 1e-5, 1e-5, 1e-3, 1e-8, 1e-8, 1e-4])


def load(name):
    out = []
    for f in sorted(glob.glob(f"{DATA}/mess_{name}_*.pkl")):
        out += pickle.load(open(f, "rb"))
    return sorted(out, key=lambda r: r["seed"])


# ---------- Wahrscheinlichkeit der Felder ----------
def lin(fit, uv):
    q = fit["q"]
    c = G.to_board(q, uv)[0]
    e = 0.05
    Jp = np.stack([(G.to_board(q, uv + d)[0] - G.to_board(q, uv - d)[0]) / (2 * e) for d in np.eye(2) * e], 1)
    Jt = np.stack([(G.to_board(q + d, uv)[0] - c) / d[k] for k, d in enumerate(np.diag(_J))], 1)
    Jh = (G.to_board(q, uv, G.H_WIRE + 0.1)[0] - G.to_board(q, uv, G.H_WIRE - 0.1)[0]) / 0.2
    return c, Jp, Jt, Jh


def chol(fit):
    if "L" not in fit:
        C = fit["cov"]
        s = np.sqrt(np.diag(C))
        w, V = np.linalg.eigh(C / np.outer(s, s))
        fit["L"] = (V * np.sqrt(np.maximum(w, 0))) * s[:, None]
    return fit["L"]


def exclusion(d):
    """Physikalischer Kontaktprior: Achse kann der Drahtmitte nicht näher kommen als Spitzenradius + halbe Drahtbreite."""
    return np.clip((d - 0.9) / 0.6, 0.02, 1.0)


def posterior(fit, c, S_img, Jt, Jh, local=False, prior=False):
    """S_img: 2×2 Wurzel der Bildfehler-Kovarianz, bereits in Brett-mm. Rückgabe: bestes Feld, Wahrscheinlichkeit, Stichprobe."""
    dT = Z[:, :35] @ chol(fit).T
    X = c + (Z[:, 35:37] * TS[:, None]) @ S_img.T + dT[:, :9] @ Jt.T + np.outer(Z[:, 37] * G.H_WIRE_SD, Jh)
    if local:
        rings = RING + fit["delta_r"] + dT[:, 9:15]
        dth = fit["delta_t"] + dT[:, 15:35]
    else:
        rings = RING + TOL_R * ZT[:, :6] * np.array([0.4, 0.5, 1, 1, 1, 1])
        dth = TOL_T * ZT[:, 6:]
    r = np.hypot(X[:, 0], X[:, 1])
    ring = (r[:, None] > rings).sum(1)
    st = np.pi / 10
    a = np.arctan2(X[:, 0], X[:, 1]) % (2 * np.pi)
    i = np.minimum((a // st).astype(int), 19)
    da = a - (i + 0.5) * st - dth[np.arange(NS), i]
    sec = np.where(da > 0, (i + 1) % 20, i)
    code = np.where(ring <= 1, ring, np.where(ring == 6, 2, 3 + ring * 20 + sec))
    w = np.ones(NS)
    if prior:
        d = np.min(np.abs(r[:, None] - rings), 1)
        d = np.where(r > rings[:, 1], np.minimum(d, np.abs(r * da)), d)
        w = exclusion(d)
    p = np.bincount(code, weights=w, minlength=170)
    k = int(p.argmax())
    m = code == k
    j = int(np.nonzero(m)[0][0])
    return G.names([ring[j]], [sec[j]])[0], float(p[k] / p.sum()), X, float(w.mean())


def iso_posterior(c, sd):
    X = c + Z[:, 35:37] * TS[:, None] * sd
    ring, sec = G.fields(X)
    code = np.where(ring <= 1, ring, np.where(ring == 6, 2, 3 + ring * 20 + sec))
    p = np.bincount(code, minlength=170)
    k = int(p.argmax())
    j = int(np.nonzero(code == k)[0][0])
    return G.names([ring[j]], [sec[j]])[0], float(p[k] / NS), X


# ---------- Fehlermodelle aus dem Entwicklungssatz ----------
def tnll(e, ls):
    return -(tdist.logpdf(e / np.exp(ls), NU) - ls)


def fit_sigma(E, F):
    """E: Fehler (n, k), F: Merkmale (n, m). log sigma = F @ b, Fehler t-verteilt."""
    f = lambda b: np.mean(tnll(E, np.clip(F @ b, -4, 4)[:, None])) + 1e-3 * np.sum(b[1:] ** 2)
    b0 = np.zeros(F.shape[1]); b0[0] = np.log(np.median(np.abs(E)) * 1.4 + 1e-3)
    return minimize(f, b0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4, fatol=1e-6)).x


def feats(p, body):
    p = np.clip(p, 1e-4, 1 - 1e-6)
    return np.r_[1.0, np.log(p / (1 - p)), body]


def conf_model(X, y):
    """Netzwert und Pfeilkörper -> Wahrscheinlichkeit, dass dort wirklich ein Dart steckt (logistische Kalibrierung)."""
    f = lambda b: np.mean(np.logaddexp(0, -(2 * y - 1) * (X @ b))) + 1e-3 * b[1:] @ b[1:]
    return minimize(f, np.zeros(X.shape[1]), method="BFGS").x


def calib(b, X):
    return 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))


def on_board(r, uv):
    """Punkte auf Zahlenring und Wand entfallen für alle Verfahren (Bestand: Filter bei 175 mm)."""
    if r["fit"] is not None:
        return np.hypot(*G.to_board(r["fit"]["q"], uv)[0]) < 185
    return True


def items(r, k):
    if k.startswith("B0"):
        return [(uv, c, b) for uv, c, b in zip(r[k]["tips_roh"], r[k]["conf_roh"], r[k]["body"]) if on_board(r, uv)]
    return [(d["uv"], d["conf_roh"], d["body"]) for d in r.get(k, []) if on_board(r, d["uv"])]


def raw_conf(recs):
    for r in recs:
        for k in ("B0_nativ", "B0_640"):
            r[k]["conf_roh"], r[k]["tips_roh"] = r[k]["conf"], r[k]["tips"]
        for k in ("V1", "V2"):
            for d in r.get(k, []):
                d["conf_roh"] = d["conf"]


def train_conf(dev):
    m = {}
    for k in ("B0_nativ", "B0_640", "V1", "V2"):
        X, y = [], []
        for r in dev:
            t = np.array([q["uv"] for q in r["truth"] if k != "V2" or q["contact_visible"]]).reshape(-1, 2)
            for uv, c, b in items(r, k):
                X.append(feats(c, b)); y.append(len(t) > 0 and np.min(np.linalg.norm(t - uv, axis=1)) < 6)
        X, y = np.array(X), np.array(y, float)
        m["c_" + k] = conf_model(X, y)
        c = calib(m["c_" + k], X)
        print("Echtheit", k, "n", len(y), "echt %.2f" % y.mean(), {"%.1f-%.1f" % (a, b): (int(((c >= a) & (c < b)).sum()), round(float(y[(c >= a) & (c < b)].mean()), 2) if ((c >= a) & (c < b)).any() else None) for a, b in ((0, .1), (.1, .5), (.5, .9), (.9, .98), (.98, 1.01))})
    return m


def apply_conf(recs, m):
    """Kalibrierte Konfidenz in alle Rohmessungen eintragen (einmal je Satz)."""
    for r in recs:
        for k in ("B0_nativ", "B0_640"):
            it = items(r, k)
            c = np.array([calib(m["c_" + k], feats(q[1], q[2])) for q in it])
            o = np.argsort(-c)[:3] if len(c) else np.zeros(0, int)
            o = o[c[o] >= 0.25] if len(c) else o  # wie im Bestand: Schwelle 0,25, höchstens drei Spitzen
            r[k]["tips"], r[k]["conf"] = np.array([it[i][0] for i in o]).reshape(-1, 2), c[o] if len(c) else c
        for k in ("V1", "V2"):
            L = r.get(k, [])
            for d in L:
                d["conf"] = float(calib(m["c_" + k], feats(d["conf_roh"], d["body"]))) if on_board(r, d["uv"]) else 0.0
            # Ein Pfeil hat nur einen Kontakt: Punkte auf derselben Achse konkurrieren, der glaubwürdigste bleibt
            L.sort(key=lambda d: -d["conf"])
            keep = []
            for d in L:
                dup = False
                for e in keep:
                    if d["axis"] is None or e["axis"] is None:
                        continue
                    a, v = e["axis"]["a"], d["uv"] - e["uv"]
                    dup |= a @ d["axis"]["a"] > 0.97 and abs(v @ [-a[1], a[0]] - e["axis"]["off"]) < 3 and abs(v @ a) < 60
                if not dup:
                    keep.append(d)
            r[k] = keep


def nearest(uv, truth, lim):
    if not truth:
        return None
    d = [np.linalg.norm(uv - t["uv"]) for t in truth]
    k = int(np.argmin(d))
    return truth[k] if d[k] < lim else None


def feat1(d):
    return np.array([1, 1 - d["conf"]])


def axis_feats(d):
    a = d["axis"]
    return np.array([1, 1 - d["conf"], min(abs(a["se"] + a["base"]), 5) if np.isfinite(a["se"]) else 2.5]), np.array([1, 1 - d["conf"], min(abs(a["off"]), 4)])


def train_models(dev):
    raw_conf(dev)
    m = train_conf(dev)
    apply_conf(dev, m)
    E, F = [], []
    for r in dev:
        for d in r.get("V1", []):
            t = nearest(d["uv"], r["truth"], 25)
            if t is not None and t["contact_visible"]:
                E.append(d["uv"] - t["uv"]); F.append(feat1(d))
    m["tip"] = fit_sigma(np.array(E), np.array(F))
    A = []
    for r in dev:
        for d in r.get("V2", []):
            t = nearest(d["uv"], r["truth"], 25)
            if t is not None and t["contact_visible"] and d["axis"] is not None:
                a = d["axis"]["a"]; n = np.array([-a[1], a[0]]); e = t["uv"] - d["uv"]
                A.append((e @ a, e @ n, d["axis"]["se"] + d["axis"]["base"], d["axis"]["off"], *axis_feats(d)))
    ep, en = np.array([x[0] for x in A]), np.array([x[1] for x in A])
    se, off = np.array([x[2] for x in A]), np.array([x[3] for x in A])
    k = np.isfinite(se) & (np.abs(se) < 6)
    huber = lambda b, X, y: np.sum(np.sqrt(1 + (y - X @ b) ** 2 / 0.09) - 1)
    X = np.stack([se[k], np.ones(k.sum())], 1)
    m["par"] = minimize(huber, [0.5, 0], args=(X, ep[k]), method="Nelder-Mead").x
    m["par0"] = float(np.median(ep))
    m["perp"] = float(minimize(huber, [0.5], args=(off[:, None], en), method="Nelder-Mead").x[0])
    rp = ep - np.where(np.isfinite(se), m["par"][0] * np.clip(np.nan_to_num(se), -6, 6) + m["par"][1], m["par0"])
    rn = en - m["perp"] * off
    m["s_par"] = fit_sigma(rp[:, None], np.array([x[4] for x in A]))
    m["s_perp"] = fit_sigma(rn[:, None], np.array([x[5] for x in A]))
    good = (np.abs(rp) < 2) & (np.abs(rn) < 1.5)
    m["gate"] = dict(se=float(np.quantile(np.abs(se[good & np.isfinite(se)]), 0.99)), off=float(np.quantile(np.abs(off[good]), 0.99)))
    # Skalierungsfaktoren für V3, V4, V6 und die Streuung des Bestands in mm
    for v in ("V3", "V6"):
        q = []
        for r in dev:
            for d in r.get(v, []):
                t = min(r["truth"], key=lambda t: np.hypot(t["x"] - d["x"][0], t["y"] - d["x"][1]))
                e = np.array([t["x"], t["y"]]) - d["x"][:2]
                if np.hypot(*e) < 25 and t["contact_visible"]:
                    q.append(e @ np.linalg.solve(d["cov"][:2, :2] + 0.05**2 * np.eye(2), e))
        m["k" + v] = float(max(np.median(q) / 1.45, 0.2))  # Median von F(2, NU)*2
    q = []
    for r in dev:
        for d in r.get("V4", []):
            t = nearest(d["uv"], r["truth"], 25)
            if t is not None:
                e = (d["uv"] - t["uv"]) @ d["a"]
                q.append((abs(e) / np.hypot(d["sd_line"] / np.sin(np.radians(d["ang"])), 0.3), abs(e), d["ang"]))
    m["kV4"] = float(max(np.median([x[0] for x in q]) / 0.727, 0.3)) if q else 1.0
    for b in ("B0_nativ", "B0_640"):
        E = []
        for r in dev:
            for d in bestand_hits(r, b):
                t = min(r["truth"], key=lambda t: np.hypot(t["x"] - d["x"], t["y"] - d["y"]))
                e = np.array([t["x"] - d["x"], t["y"] - d["y"]])
                if np.hypot(*e) < 25 and t["contact_visible"]:
                    E.append(e)
        m["s" + b] = float(np.exp(fit_sigma(np.array(E), np.ones((len(E), 1)))[0]))
    return m


# ---------- Verfahren: Rohmessung -> Treffer mit Feld und Sicherheit ----------
def bestand_hits(r, tag):
    b = r[tag]
    if b["H"] is None or len(b["tips"]) == 0:
        return []
    xy = G.apply(b["H"], b["tips"])
    ring, sec = G.fields(xy)
    wd = G.wire_distance(xy)
    out = []
    for p, f, w, c in zip(xy, G.names(ring, sec), wd, b["conf"]):
        if np.hypot(*p) > 175:
            continue
        sg = max(0.15, (1 - c) * 2.0)  # Reprojektionsfehler ist direkt nach dem Kalibrieren null
        out.append(dict(x=p[0], y=p[1], f=f, prod=bool(w >= 1.0 and c >= 0.75 and w - 3 * sg > 0), conf=float(c)))
    return out


def hits(r, v, m):
    out = []
    if v.startswith("B0"):
        tag = "B0_nativ" if "nativ" in v else "B0_640"
        for d in bestand_hits(r, tag):
            f, p, X = iso_posterior(np.array([d["x"], d["y"]]), m["s" + tag])
            out.append(dict(x=d["x"], y=d["y"], f=d["f"], S=p * d["conf"] if f == d["f"] else 0.0, prod=d["prod"]))
        return out
    fit = r["fit"]
    if fit is None:
        return out
    if v in ("V1", "V5"):
        for d in r["V1"]:
            c, Jp, Jt, Jh = lin(fit, d["uv"])
            if np.hypot(*c) > 185 or d["conf"] < 0.1:
                continue
            f, p, X, _ = posterior(fit, c, Jp * np.exp(np.clip(feat1(d) @ m["tip"], -4, 4)), Jt, Jh, local=v == "V5")
            out.append(dict(x=c[0], y=c[1], f=f, S=p * d["conf"], X=X))
    elif v in ("V2", "K", "K5", "K5p", "Kp"):
        for d in r["V2"]:
            if d["conf"] < 0.1:
                continue
            a = d["axis"]
            gate = a is not None
            if a is None:
                uv, L = d["uv"], np.eye(2) * np.exp(np.clip(feat1(d) @ m["tip"], -4, 4)) * 1.5
            else:
                ax = a["a"]; n = np.array([-ax[1], ax[0]])
                se = a["se"] + a["base"]
                sp = m["par"][0] * np.clip(se, -6, 6) + m["par"][1] if np.isfinite(se) else m["par0"]
                uv = d["uv"] + sp * ax + m["perp"] * a["off"] * n
                fp, fn = axis_feats(d)
                L = np.stack([ax * np.exp(np.clip(fp @ m["s_par"], -4, 4)), n * np.exp(np.clip(fn @ m["s_perp"], -4, 4))], 1)
                g = m["gate"]
                gate = (np.isfinite(se) and abs(se) <= g["se"] and abs(a["off"]) <= g["off"] and a["run"] >= 2 and d["conf"] >= 0.4
                        and a["aniso"] >= 8 and fit["n"] >= 250 and fit["chi"] <= 8)
            c, Jp, Jt, Jh = lin(fit, uv)
            if np.hypot(*c) > 185:
                continue
            f, p, X, wm = posterior(fit, c, Jp @ L, Jt, Jh, local="5" in v, prior="p" in v)
            k = d["conf"]
            if "p" in v:  # Liegt die Messung fast ganz im Draht, ist sie eher ein Scheinpunkt als ein Dart (Satz von Bayes)
                k = k * wm / (k * wm + 1 - k + 1e-12)
            out.append(dict(x=c[0], y=c[1], f=f, S=p * k if (v == "V2" or gate) else 0.0, X=X, gate=gate))
    elif v in ("V3", "V6"):
        for d in r[v]:
            c = d["x"][:2]
            if np.hypot(*c) > 185:
                continue
            uv = G.project_h(fit["q"], c[None])[0]
            _, Jp, Jt, Jh = lin(fit, uv)
            L = np.linalg.cholesky(d["cov"][:2, :2] * m["k" + v] + 0.05**2 * np.eye(2))
            f, p, X, _ = posterior(fit, c, L, Jt, Jh)
            out.append(dict(x=c[0], y=c[1], f=f, S=p, X=X))
    elif v == "V4":
        for d in r["V4"]:
            a = d["a"]; n = np.array([-a[1], a[0]])
            c, Jp, Jt, Jh = lin(fit, d["uv"])
            if np.hypot(*c) > 185:
                continue
            L = np.stack([a * m["kV4"] * np.hypot(d["sd_line"] / np.sin(np.radians(d["ang"])), 0.3), n * 0.35], 1)
            f, p, X, _ = posterior(fit, c, Jp @ L, Jt, Jh)
            out.append(dict(x=c[0], y=c[1], f=f, S=p, X=X, ang=d["ang"]))
    return out


def match(hs, truth, lim=25.0):
    """Zuordnung Treffer–Wahrheit; Rückgabe je Treffer der Index des echten Darts oder -1."""
    a = np.full(len(hs), -1)
    if len(hs) and len(truth):
        D = np.array([[np.hypot(h["x"] - t["x"], h["y"] - t["y"]) for t in truth] for h in hs])
        i, j = linear_sum_assignment(np.minimum(D, 60))
        for p, q in zip(i, j):
            if D[p, q] < lim:
                a[p] = q
    return a


def ub(k, n, a=0.05):
    return 1.0 if n == 0 or k >= n else float(beta.ppf(1 - a, k + 1, n - k))


def table(recs, v, m):
    """Eine Zeile je Treffer: Bild, S, richtig, zugeordnet, sichtbar, Fehler mm, Überdeckungsrang, Produktionsregel, Drahtabstand, Winkel."""
    rows, nt = [], []
    for b, r in enumerate(recs):
        hs = hits(r, v, m)
        a = match(hs, r["truth"])
        nt.append([len(r["truth"]), sum(t["contact_visible"] for t in r["truth"])])
        for h, k in zip(hs, a):
            t = r["truth"][k] if k >= 0 else None
            rank = np.nan
            if t is not None and "X" in h:
                X = h["X"]; mu = X.mean(0); C = np.cov(X.T)
                d2 = np.einsum("ij,ij->i", X - mu, np.linalg.solve(C, (X - mu).T).T)
                e = np.array([t["x"], t["y"]]) - mu
                rank = float(np.mean(d2 < e @ np.linalg.solve(C, e)))
            rows.append((b, h["S"], t is not None and t["field"] == h["f"], k, t is not None and t["contact_visible"], np.hypot(h["x"] - t["x"], h["y"] - t["y"]) if t else np.nan,
                         rank, h.get("prod", False), t["wire"] if t else np.nan, h.get("ang", np.nan)))
    return np.array(rows, float).reshape(-1, 10), np.array(nt)


def threshold(T, target=0.01):
    """Größte Abdeckung, bei der die obere 95-%-Grenze der Fehlerrate unter dem Ziel bleibt."""
    o = np.argsort(-T[:, 1])
    S, bad = T[o, 1], 1 - T[o, 2]
    k = np.cumsum(bad)
    best = np.inf
    for i in range(len(S)):
        if i + 1 < len(S) and S[i + 1] == S[i]:
            continue
        if S[i] > 0 and ub(int(k[i]), i + 1) < target:
            best = S[i]
    return float(best)


def rate(T, nt, acc):
    n, k = int(acc.sum()), int((acc & (T[:, 2] == 0)).sum())
    cov = int((acc & (T[:, 3] >= 0)).sum())
    return dict(angenommen=n, falsch=k, rate=k / n if n else None, grenze95=ub(k, n), abdeckung=cov / nt[:, 0].sum())
