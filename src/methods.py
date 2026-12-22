"""Messstufe: aus einem Einzelbild und den Netzausgaben die Rohmessungen aller Verfahren gewinnen. Keine Schwellen, keine Wertung."""
from __future__ import annotations

import cv2
import numpy as np

import geometry as G
from data import SX, SY


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class Maps:
    """Netzausgaben eines Ausschnitts samt Umrechnung in native Pixel."""

    def __init__(self, o, x0, y0, sx=1.0, sy=1.0):
        e = np.exp(o[..., :5] - o[..., :5].max(-1, keepdims=True))
        self.seg = (e / e.sum(-1, keepdims=True)).astype(np.float32)
        # Im Training zählen Treffer 26-fach. p / (26 - 25 p) nimmt die Gewichtung heraus und schärft die Karte für die Subpixel-Lage.
        # Die Konfidenz selbst wird erst in Stufe 2 am Entwicklungssatz kalibriert.
        self.vis, self.tip, self.cross = ((lambda p: p / (26 - 25 * p))(sigmoid(o[..., k])).astype(np.float32) for k in (5, 6, 7))
        self.dir = o[..., 8:10].astype(np.float32)
        self.x0, self.y0, self.sx, self.sy = x0, y0, sx, sy

    def native(self, p):
        p = np.asarray(p, float)
        return np.stack([(p[..., 0] + self.x0 + 0.5) * self.sx - 0.5, (p[..., 1] + self.y0 + 0.5) * self.sy - 0.5], -1)

    def local(self, p):
        p = np.asarray(p, float)
        return np.stack([(p[..., 0] + 0.5) / self.sx - 0.5 - self.x0, (p[..., 1] + 0.5) / self.sy - 0.5 - self.y0], -1)


_g = np.arange(-2, 3)
_gx, _gy = np.meshgrid(_g, _g)
_Q = np.stack([np.ones(25), _gx.ravel(), _gy.ravel(), _gx.ravel() ** 2, _gy.ravel() ** 2, (_gx * _gy).ravel()], 1)


def peaks(h, thr, nms):
    """Maxima mit Subpixel-Lage aus einer Parabel an log(h). Rückgabe: x, y, Netzwert (0..1), Krümmung als Schärfemaß."""
    thr = thr / (26 - 25 * thr)
    k = 2 * int(nms) + 1
    m = (h >= thr) & (h >= cv2.dilate(h, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
    out = []
    for y, x in zip(*np.nonzero(m)):
        if not (2 <= x < h.shape[1] - 2 and 2 <= y < h.shape[0] - 2):
            continue
        w = h[y - 2:y + 3, x - 2:x + 3].astype(float).ravel()
        c = np.linalg.lstsq(_Q * w[:, None], np.log(np.maximum(w, 1e-6)) * w, rcond=None)[0]
        A = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
        d = np.zeros(2)
        if np.linalg.det(A) > 1e-9 and A[0, 0] < 0:
            d = np.clip(-np.linalg.solve(A, c[1:3]), -1, 1)
        out.append((x + d[0], y + d[1], float(26 * h[y, x] / (1 + 25 * h[y, x])), float(np.sqrt(max(np.linalg.det(A), 0)))))
    out.sort(key=lambda t: -t[2])
    keep = []
    for t in out:
        if all(np.hypot(t[0] - q[0], t[1] - q[1]) >= nms for q in keep):
            keep.append(t)
    return np.array(keep).reshape(-1, 4)


def line_samples(img, p, a, s, half=1.0):
    n = np.array([-a[1], a[0]])
    acc = 0
    for o in (-half, 0, half):
        q = p + s[:, None] * a + o * n
        acc = acc + G.bilinear(img[..., None], q[:, 0], q[:, 1])[:, 0]
    return acc / 3


def contact_axis(M: Maps, p, scale):
    """V2: Pfeilachse aus Spitzen- und Barrelpixeln, Ende der Stahlspitze entlang der Achse."""
    R = int(min(75 * scale, 170))
    rb = 3.4 * scale  # Barrelradius in Pixeln
    h, w = M.vis.shape
    xa, xb, ya, yb = max(0, int(p[0]) - R), min(w, int(p[0]) + R + 1), max(0, int(p[1]) - R), min(h, int(p[1]) + R + 1)
    P = M.seg[ya:yb, xa:xb, 1] + M.seg[ya:yb, xa:xb, 2]
    yy, xx = np.nonzero(P > 0.5)
    if len(xx) < 12:
        return None
    q = np.stack([xx + xa, yy + ya], 1).astype(float)
    v = p - q
    L = np.linalg.norm(v, axis=1)
    d = M.dir[yy + ya, xx + xa]
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
    # Der Richtungsstrahl eines Pixels muss den Kontakt treffen, nicht nur ungefähr dorthin zeigen
    cand = (L > 3) & (L < R) & ((d * v).sum(1) > 0.9 * L) & (np.abs(d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) < 2 + 0.045 * L)
    wgt = P[yy, xx]
    far = cand & (L > 6)
    if far.sum() < 10:
        return None
    ang = np.arctan2(-v[far, 1], -v[far, 0])
    best = None
    for f in np.unique(np.round(ang, 2)):  # Richtung mit der meisten Pfeilfläche in einem Korridor durch den Kontakt
        e = np.array([np.cos(f), np.sin(f)])
        pr = np.abs((q[far] - p) @ np.array([-e[1], e[0]]))
        sc_ = float(wgt[far][(pr < rb + 1) & ((q[far] - p) @ e > 0)].sum())
        if best is None or sc_ > best[0]:
            best = (sc_, e)
    a, m = best[1], p
    s2 = ev = None
    ok = cand
    for it in range(3):
        n_ = np.array([-a[1], a[0]])
        ok = cand & (np.abs((q - m) @ n_) < 1.2 * rb + 1) & ((q - p) @ a > 0)
        if ok.sum() < 12:
            return None
        W = wgt[ok]
        m = (q[ok] * W[:, None]).sum(0) / W.sum()
        C = (q[ok] - m).T @ ((q[ok] - m) * W[:, None]) / W.sum()
        ev, V = np.linalg.eigh(C)
        a = V[:, 1]
        if a @ (m - p) < 0:
            a = -a
        s2 = ev[0]
    n = int(ok.sum())
    nrm = np.array([-a[1], a[0]])
    off = float((m - p) @ nrm)  # Lage der Achse relativ zum Heatmap-Maximum, quer
    lev = float((m - p) @ a)
    foot = p + off * nrm
    s = np.arange(-8, 14.01, 0.5)
    prof = line_samples(M.seg[..., 1], foot, a, s, 0.7)
    se, run = np.nan, 0.0
    i0 = np.searchsorted(s, 2.0)
    if prof[i0:i0 + 8].mean() > 0.4:
        j = i0 + int(np.argmax(prof[i0:i0 + 8]))
        while j > 0 and prof[j - 1] >= 0.5:
            j -= 1
        if j > 0 and prof[j] >= 0.5:
            se = s[j - 1] + 0.5 * (0.5 - prof[j - 1]) / (prof[j] - prof[j - 1] + 1e-9)
        run = float((prof[i0:] > 0.5).sum() * 0.5)
    # Was liegt direkt vor dem Kontakt? Brett oder ein anderer Pfeil
    front = line_samples(1 - M.seg[..., 0] - M.seg[..., 4], foot, a, np.arange(-6, -1.9, 0.5), 0.7).mean()
    return dict(a=a, off=off, lev=lev, s2=float(s2), rho2=float(ev[1]), n=n, se=float(se), run=run, front=float(front), aniso=float(ev[1] / max(ev[0], 1e-6)))


def body(ax):
    """Merkmale der Echtheitsprüfung: Hängt an diesem Punkt ein Pfeilkörper? Für alle Verfahren gleich."""
    if ax is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    return [1.0, np.log1p(ax["n"]) / 5, ax["run"] / 10, np.log(np.clip(ax["aniso"], 1, 200)) / 4, min(abs(ax["off"]), 5.0) / 5]


def contact_ellipse(pose, q, uv, a, rp=1.12):
    """Die Spitze hat einen Durchmesser: Ihr Fußkreis reicht im Bild vor die Achse. Betrag in Pixeln entlang -a."""
    c = G.to_board(q, uv)[0]
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    P = np.stack([c[0] + rp * np.cos(t), c[1] + rp * np.sin(t), 0 * t], 1)
    e, _ = pose.proj(P)
    o, _ = pose.proj(np.array([[c[0], c[1], 0.0]]))
    return float(-((e - o) @ a).min())


def barrels(M: Maps, scale):
    """Pfeilkörper als Ausgangspunkt für V3, V4, V6: zusammenhängende Barrelflächen mit Achse und Teilgrenzen."""
    P = M.seg[..., 2]
    n, lab, st, _ = cv2.connectedComponentsWithStats((P > 0.5).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if st[i, 4] < 25 * scale**2 or st[i, 4] > 900 * scale**2:
            continue
        yy, xx = np.nonzero(lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i)
        q = np.stack([xx + st[i, 0], yy + st[i, 1]], 1).astype(float)
        m = q.mean(0)
        ev, V = np.linalg.eigh(np.cov((q - m).T))
        d = M.dir[q[:, 1].astype(int), q[:, 0].astype(int)].mean(0)
        a = V[:, 1]
        if a @ d > 0:
            a = -a  # a zeigt vom Kontakt weg
        cons = float(-(a @ d) / (np.linalg.norm(d) + 1e-6))
        if cons < 0.9 or ev[1] / max(ev[0], 1e-6) < 4:
            continue
        s = np.arange(-160 * scale, 260 * scale, 0.5)
        pb, pp = line_samples(P, m, a, s), line_samples(M.seg[..., 1], m, a, s, 0.7)
        ps = line_samples(M.seg[..., 3], m, a, s)
        c = int(np.argmin(np.abs(s)))

        def edge(pr, j, step):
            while 0 < j < len(s) - 1 and pr[j] >= 0.5:
                j += step
            k = j - step
            return s[k] + (s[j] - s[k]) * (pr[k] - 0.5) / (pr[k] - pr[j] + 1e-9)

        if pb[c] < 0.5:
            continue
        b0, b1 = edge(pb, c, -1), edge(pb, c, 1)
        j = int(np.searchsorted(s, b1 + 3))
        while j < len(s) - 9 and ps[j:j + 8].max() >= 0.5:
            j += 1
        b2 = edge(ps, j - 1, 1) if ps[j - 1] >= 0.5 else s[j - 1]
        jf = int(np.searchsorted(s, b0 - 3))
        out.append(dict(m=m, a=a, b0=float(b0), b1=float(b1), b2=float(b2), wid=float(np.sqrt(12 * ev[0])), front_point=float(pp[max(jf - 4, 0):jf + 1].mean()), n=len(q)))
    return out


# ---------- Räumliches Pfeilmodell für V3 und V6 ----------
class Pose:
    def __init__(self, q):
        _, B, r3 = G.fibre_homography(q)
        self.R = np.column_stack([B[:, 0] / np.linalg.norm(B[:, 0]), B[:, 1] / np.linalg.norm(B[:, 1]), r3])
        self.t = B[:, 2] - G.H_WIRE * r3
        self.k1 = q[8]

    def proj(self, P):
        X = P @ self.R.T + self.t
        u = X[:, :2] / X[:, 2:]
        return u * (1 + self.k1 * (u**2).sum(1, keepdims=True)) * 1390 + [540, 960], X[:, 2]


def dart_points(x, s):
    a = np.array([x[2], x[3], 1.0])
    a = a / np.linalg.norm(a)
    return np.array([x[0], x[1], 0.0]) + np.asarray(s)[:, None] * a


PRI_MU, PRI_SD = np.array([0.0, 0.09]), np.array([0.10, 0.13])  # Neigung quer/hoch (tan), breite Annahme
PEN_MU, PEN_SD = 10.0, 3.5  # Eindringtiefe in mm, Annahme


def _gn(f, x, h, it=12):
    r = f(x)
    lam = 1e-3
    J = None
    for _ in range(it):
        J = np.stack([(f(x + d) - r) / h[k] for k, d in enumerate(np.diag(h))], 1)
        A = J.T @ J
        while lam < 1e6:
            dx = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -J.T @ r)
            rn = f(x + dx)
            if rn @ rn < r @ r:
                break
            lam *= 6
        else:
            break
        x, r, lam = x + dx, rn, lam / 4
        if np.max(np.abs(dx) / np.array([1, 1, 0.1, 0.1, 1])) < 1e-3:
            break
    return x, r, np.linalg.inv(J.T @ J + 1e-9 * np.eye(len(x)))


H5 = np.array([0.02, 0.02, 1e-3, 1e-3, 0.02])


def axis3d(pose: Pose, M: Maps, b, dims):
    """V3: bekannte Pfeilmaße auf einer Geraden (Doppelverhältnis) -> 3D-Achse -> Schnitt mit der Faserfläche."""
    Lp, Lb, Lr = dims
    m, a = M.native(b["m"]), b["a"]
    n = np.array([-a[1], a[0]])
    obs = np.array([b["b0"], b["b1"], b["b2"]])
    sd = np.array([0.8, 0.8, 1.6])

    def f(x):
        uv, _ = pose.proj(dart_points(x, [x[4], x[4] + Lb, x[4] + Lb + Lr]))
        d = uv - m
        return np.r_[(d @ a - obs) / sd, (d @ n) / 0.6, (x[2:4] - PRI_MU) / PRI_SD, (x[4] - (Lp - PEN_MU)) / PEN_SD]

    x0 = start5(pose, m + b["b0"] * a, a, Lp - PEN_MU)
    if x0 is None:
        return None
    x, r, C = _gn(f, x0, H5)
    return dict(x=x, cov=C, cost=float(r @ r))


def start5(pose, uv_b0, a, sp):
    """Startwert: Punkt in Höhe sp über dem Brett, der auf uv_b0 abgebildet wird, senkrecht steckend."""
    d = (uv_b0 - [540, 960]) / 1390
    ray = pose.R.T @ np.array([d[0], d[1], 1.0])
    O = -pose.R.T @ pose.t
    if ray[2] >= -1e-6:
        return None
    P = O + (sp - O[2]) / ray[2] * ray
    return np.array([P[0] - PRI_MU[0] * sp, P[1] - PRI_MU[1] * sp, PRI_MU[0], PRI_MU[1], sp])


def silhouette(pose: Pose, M: Maps, b, dims, radii, x0):
    """V6: parametrisches Pfeilmodell an die Klassenkarten anpassen (Analyse durch Synthese)."""
    Lp, Lb, Lr = dims
    rp, rb, rs = radii
    m, a = b["m"], b["a"]
    n = np.array([-a[1], a[0]])
    lo, hi = b["b0"] - 45 * b["scale"], b["b1"] + 8
    c = np.stack([m + s * a + o * n for s in (lo, hi) for o in (-14, 14)])
    xa, ya = np.maximum(np.floor(c.min(0)).astype(int), 0)
    xb, yb = np.minimum(np.ceil(c.max(0)).astype(int) + 1, [M.vis.shape[1], M.vis.shape[0]])
    gx, gy = np.meshgrid(np.arange(xa, xb), np.arange(ya, yb))
    q = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    s, o = (q - m) @ a, (q - m) @ n
    ok = (s > lo) & (s < hi) & (np.abs(o) < 3.4 * rb * b["scale"] + 2)
    q = q[ok]
    O = M.seg[q[:, 1].astype(int), q[:, 0].astype(int)][:, 1:4]
    uvq = M.native(q)

    def f(x):
        ss = np.array([0.0, x[4], x[4] + 6, x[4] + Lb - 4, x[4] + Lb, x[4] + Lb + 12])
        uv, Z = pose.proj(dart_points(x, ss))
        ax = uv[4] - uv[0]
        L = np.linalg.norm(ax)
        ax = ax / L
        nn = np.array([-ax[1], ax[0]])
        t, d = (uvq - uv[0]) @ ax, np.abs((uvq - uv[0]) @ nn)
        k = (uv - uv[0]) @ ax
        k = np.maximum.accumulate(k + np.arange(6) * 1e-6)
        px = 1390 / np.interp(t, k, Z)
        rad = np.interp(t, [k[0], k[1], k[1] + 0.01, k[2], k[3], k[4], k[5]], [rp, rp, 2.0, rb, rb, rs, rs]) * px
        side = sigmoid((rad - d) / 0.45)
        e = sigmoid((t[:, None] - k[None, [0, 1, 4]]) / 0.45)
        pr = np.stack([side * e[:, 0] * (1 - e[:, 1]), side * e[:, 1] * (1 - e[:, 2]), side * e[:, 2]], 1)
        r = (pr - O).ravel() / 0.35
        r = r / np.sqrt(1 + 0.25 * r * r)
        return np.r_[r, (x[2:4] - PRI_MU) / PRI_SD, (x[4] - (Lp - PEN_MU)) / PEN_SD]

    best = None
    for dsp in (0, 6, -6):
        xs = x0.copy()
        xs[4] = np.clip(xs[4] + dsp, 8, Lp - 2)
        try:
            x, r, C = _gn(f, xs, H5, 10)
        except np.linalg.LinAlgError:
            continue
        if best is None or r @ r < best[0]:
            best = (float(r @ r), x, C)
    if best is None:
        return None
    return dict(x=best[1], cov=best[2], cost=best[0] / max(len(q), 1))


def shadow_cross(M: Maps, b, rng):
    """V4: Schattenachse suchen, die die Pfeilachse auf der Kontaktseite schneidet."""
    m, a, sc = b["m"], b["a"], b["scale"]
    n = np.array([-a[1], a[0]])
    P = M.seg[..., 4]
    R = int(95 * sc)
    c = m + (b["b0"] - 15 * sc) * a
    xa, xb, ya, yb = max(0, int(c[0]) - R), min(P.shape[1], int(c[0]) + R), max(0, int(c[1]) - R), min(P.shape[0], int(c[1]) + R)
    yy, xx = np.nonzero(P[ya:yb, xa:xb] > 0.3)  # Schatten sind schwach, daher niedrigere Schwelle
    if len(xx) < 40 * sc:
        return None
    q = np.stack([xx + xa, yy + ya], 1).astype(float)
    best = None
    for _ in range(250):
        i, j = rng.integers(len(q), size=2)
        d = q[j] - q[i]
        L = np.hypot(*d)
        if L < 12 * sc:
            continue
        d = d / L
        nn = np.array([-d[1], d[0]])
        den = a @ nn
        if abs(den) < 0.12:
            continue
        s = ((q[i] - m) @ nn) / den
        t = b["b0"] - s
        if not (3 * sc < t < 36 * sc):
            continue
        C = m + s * a
        rel = q - C
        al = rel @ d
        if np.median(al) < 0:
            al, d = -al, -d
        inl = (np.abs(rel @ nn) < 2.6 * sc) & (al > -2 * sc) & (al < 80 * sc)
        k = int(inl.sum())
        if best is None or k > best[0]:
            best = (k, inl, d)
    if best is None or best[0] < 45 * sc:
        return None
    Q = q[best[1]]
    mu = Q.mean(0)
    ev, V = np.linalg.eigh(np.cov((Q - mu).T))
    d = V[:, 1]
    nn = np.array([-d[1], d[0]])
    den = a @ nn
    if abs(den) < 0.1:
        return None
    s = ((mu - m) @ nn) / den
    p = m + s * a
    lev = abs((p - mu) @ d)
    sd = np.sqrt(ev[0] / max(best[0] / 6, 1) * (1 + lev**2 / max(ev[1], 1)))
    return dict(p=p, ang=float(np.degrees(np.arcsin(min(abs(den), 1)))), sd_line=float(sd), n=best[0], t=float((b["b0"] - s) / sc))


def extract(im, x0, y0, M: Maps, ML: Maps, dims, radii, cal_true, seed):
    """Alle Rohmessungen eines Bildes. cal_true dient nur der Zuordnung der 4 Kalibrierpunkte des Bestands (zu dessen Gunsten)."""
    out = {}
    X = peaks(M.cross, 0.3, 5)
    XL = peaks(ML.cross, 0.3, 3)
    for tag, mp, pk, nms in (("nativ", M, X, 8), ("640", ML, XL, 8)):
        uv = mp.native(pk[:, :2]) if len(pk) else np.zeros((0, 2))
        pts = []
        for c in cal_true:
            d = np.linalg.norm(uv - c, axis=1) if len(uv) else np.array([99.0])
            pts.append(uv[d.argmin()] if d.min() < 12 else None)
        tp = peaks(mp.tip, 0.3, nms)[:8]  # Schwelle 0,25 und höchstens 3 Spitzen folgen in Stufe 2 nach der Kalibrierung
        s_ = 1.5 / np.sqrt(mp.sx * mp.sy)  # grober Maßstab, nur für die Echtheitsprüfung
        out["B0_" + tag] = dict(H=G.swift_calibration(pts), ncal=sum(p is not None for p in pts), tips=mp.native(tp[:, :2]), conf=tp[:, 2], pts=pts,
                                body=[body(contact_axis(mp, t[:2], s_)) for t in tp])
    fit = None
    if len(X):
        H0 = G.start_pose(M.native(X[:, :2]), X[:, 2])
        if H0 is not None:
            try:
                fit = G.ring_fit(im, x0, y0, H0, M.seg[..., 0] + M.seg[..., 4])
            except np.linalg.LinAlgError:
                fit = None
    if fit is not None:
        fit["farbe"] = G.colour_parity(im, x0, y0, fit["q"])
        if fit["farbe"] < 0.3:  # Brett verdreht zugeordnet: lieber keine Geometrie als eine falsche
            fit = None
            out["farbe_verworfen"] = True
    out["fit"] = fit
    if fit is None:
        return out
    q = fit["q"]
    pose = Pose(q)
    det = lambda xy: float(np.sqrt(abs(np.linalg.det(np.stack([(G.project_h(q, xy + d) - G.project_h(q, xy))[0] for d in (np.array([[1.0, 0]]), np.array([[0, 1.0]]))])))))
    sc0 = det(np.zeros((1, 2)))
    tp = peaks(M.tip, 0.3, 4)[:12]
    out["V1"] = []
    for t in tp:
        ax = contact_axis(M, t[:2], sc0)
        out["V1"].append(dict(uv=M.native(t[:2]), conf=t[2], curv=t[3], body=body(ax), axis=ax))
    out["V2"] = []
    for t in peaks(M.vis, 0.3, 4)[:12]:
        ax = contact_axis(M, t[:2], sc0)
        if ax is not None:
            ax["base"] = contact_ellipse(pose, q, M.native(t[:2]), ax["a"])
        # Nur V2 kennt ein Spitzenende: Liegt der Punkt dort, und beginnt davor wirklich das Brett?
        end = [0.0, 1.0, 1.0] if ax is None or not np.isfinite(ax["se"]) else [1.0, min(abs(ax["se"] + ax["base"]), 5.0) / 5, float(ax["front"])]
        out["V2"].append(dict(uv=M.native(t[:2]), conf=t[2], curv=t[3], axis=ax, body=body(ax) + end))
    out["V3"], out["V4"], out["V6"] = [], [], []
    rng = np.random.default_rng(seed)
    bs = barrels(M, sc0)
    out["nbarrel"] = len(bs)
    out["barrels"] = [dict(uv0=M.native(b["m"] + b["b0"] * b["a"]), a=b["a"], front=b["front_point"]) for b in bs]
    for b in bs:
        b["scale"] = sc0
        r3 = axis3d(pose, M, b, dims)
        if r3 is not None:
            out["V3"].append(r3)
            r6 = silhouette(pose, M, b, dims, radii, r3["x"])
            if r6 is not None:
                out["V6"].append(r6)
        r4 = shadow_cross(M, b, rng)
        if r4 is not None:
            r4["uv"], r4["a"] = M.native(r4.pop("p")), b["a"]
            out["V4"].append(r4)
    return out
