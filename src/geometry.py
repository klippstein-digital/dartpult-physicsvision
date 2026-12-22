"""Brettgeometrie: Nachbau des Bestands (4 Punkte) und Ringmetrik (Profilmessung an Ringen und Sektordrähten)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from scene import CAL_IDX, ORDER, RING, field_name

K0 = np.array([[1390.0, 0, 540], [0, 1390.0, 960], [0, 0, 1]])  # Nennwerte, in der App je Bild von der Kamera geliefert
H_WIRE, H_WIRE_SD = 1.0, 0.23  # Drahthöhe über der Faserfläche: Annahme, auf echten Brettern zu messen


# ---------- Bestand (HomographyMapper.swift / CameraBoardGeometry.swift, Stand cc11532) ----------
def board_point(r, deg):
    a = np.radians(deg)
    return np.array([r * np.sin(a), r * np.cos(a)])


CAL_BOARD = np.array([board_point(170.0, i * 18.0 + 9.0) for i in CAL_IDX])


def dlt4(src, dst):
    a, b = np.zeros((8, 8)), np.zeros(8)
    for i in range(4):
        (x, y), (u, v) = src[i], dst[i]
        a[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        a[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i], b[2 * i + 1] = u, v
    try:
        return np.append(np.linalg.solve(a, b), 1).reshape(3, 3)
    except np.linalg.LinAlgError:
        return None


def swift_calibration(pts):
    """pts: Liste aus 4 Bildpunkten oder None. Fehlt genau einer, ergänzt der Bestand ihn als Parallelogramm."""
    k = [i for i in range(4) if pts[i] is not None]
    if len(k) < 3:
        return None
    p = [None if q is None else np.asarray(q, float) for q in pts]
    if len(k) == 3:
        m = ({0, 1, 2, 3} - set(k)).pop()
        a, b, c = {0: (1, 3, 2), 1: (0, 2, 3), 2: (1, 3, 0), 3: (0, 2, 1)}[m]
        p[m] = p[a] + p[b] - p[c]
    return dlt4(np.array(p), CAL_BOARD)


def swift_reprojection(H, pts):
    e = [np.sum((apply(H, np.asarray(q)[None])[0] - CAL_BOARD[i]) ** 2) for i, q in enumerate(pts) if q is not None]
    return float(np.sqrt(np.mean(e))) if len(e) >= 3 else None


def apply(H, p):
    p = np.atleast_2d(p)
    q = p @ H[:, :2].T + H[:, 2]
    return q[:, :2] / q[:, 2:3]


def fields(xy, rings=RING, dth=None):
    """Feldnummern (ring, sektor) für Brettpunkte; Grenzen optional verschoben (lokale Drahtreferenz)."""
    xy = np.atleast_2d(xy)
    r = np.hypot(xy[:, 0], xy[:, 1])
    ring = np.sum(r[:, None] > rings[None], 1)
    st = np.pi / 10
    a = np.arctan2(xy[:, 0], xy[:, 1]) % (2 * np.pi)
    i = np.minimum((a // st).astype(int), 19)
    off = 0 if dth is None else dth[i]
    return ring, np.where(a - (i + 0.5) * st - off > 0, (i + 1) % 20, i)


def names(ring, sec):
    return [field_name(int(a), int(b)) for a, b in zip(ring, sec)]


def wire_distance(xy, rings=RING, dth=None):
    xy = np.atleast_2d(xy)
    r = np.hypot(xy[:, 0], xy[:, 1])
    best = np.min(np.abs(r[:, None] - rings[None]), 1)
    st = np.pi / 10
    a = np.arctan2(xy[:, 0], xy[:, 1]) % (2 * np.pi)
    i = np.minimum((a // st).astype(int), 19)
    off = 0 if dth is None else dth[i]
    return np.where(r > rings[1], np.minimum(best, np.abs(r * (a - (i + 0.5) * st - off))), best)


# ---------- Startlage aus den Drahtkreuzen ----------
def _rod(w):
    t = np.linalg.norm(w)
    if t < 1e-12:
        return np.eye(3)
    k = w / t
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * Kx + (1 - np.cos(t)) * Kx @ Kx


_ANG = (np.arange(20) + 0.5) * np.pi / 10
CROSS = np.stack([170 * np.sin(_ANG), 170 * np.cos(_ANG)], 1)


def _icp(pk, R0, t0, lims):
    par = np.r_[0, 0, 0, t0]

    def proj(q, P=CROSS):
        R = _rod(q[:3]) @ R0
        X = P @ R[:, :2].T + q[3:]
        return X[:, :2] / X[:, 2:] * 1390 + [540, 960]

    for lim in lims:
        uv = proj(par)
        dist = np.linalg.norm(pk[:, None] - uv[None], axis=2)
        j = dist.argmin(1)
        ok = (dist[np.arange(len(pk)), j] < lim) & (dist.argmin(0)[j] == np.arange(len(pk)))
        if ok.sum() < 6:
            return None
        A, B = CROSS[j[ok]], pk[ok]
        f = lambda q: ((proj(q, A) - B) / 2).ravel()
        r0 = f(par)
        J = np.stack([(f(par + h) - r0) / h[k] for k, h in enumerate(np.diag([1e-4, 1e-4, 1e-4, 0.05, 0.05, 0.05]))], 1)
        w = 1 / np.sqrt(1 + np.repeat((r0.reshape(-1, 2) ** 2).sum(1), 2) / 4)
        par = par - np.linalg.lstsq(np.vstack([J * w[:, None], np.diag([1, 1, 1, 0.002, 0.002, 0.002])]), np.append(r0 * w, np.zeros(6)), rcond=None)[0]
        if not np.all(np.isfinite(par)) or par[5] < 100:
            return None
    dist = np.linalg.norm(pk[:, None] - proj(par)[None], axis=2).min(0)
    return float(np.minimum(dist, 5).sum()), int((dist < 5).sum()), _rod(par[:3]) @ R0, par[3:]


def _conic(p):
    """Kegelschnitt durch Punkte (kleinste Quadrate, normierte Koordinaten), als symmetrische 3×3-Matrix."""
    m, s = p.mean(0), max(p.std(), 1e-6)
    x, y = ((p - m) / s).T
    c = np.linalg.svd(np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], 1))[2][-1]
    A = np.array([[c[0], c[1] / 2, c[3] / 2], [c[1] / 2, c[2], c[4] / 2], [c[3] / 2, c[4] / 2, c[5]]])
    N = np.array([[1 / s, 0, -m[0] / s], [0, 1 / s, -m[1] / s], [0, 0, 1]])
    return N.T @ A @ N


def _sampson(C, p):
    h = np.c_[p, np.ones(len(p))]
    g = h @ C
    return np.abs((g * h).sum(1)) / (2 * np.hypot(g[:, 0], g[:, 1]) + 1e-12)


def circle_pose(C, r):
    """Lage eines Kreises mit Radius r aus seinem Bild C (Chen, Wu, Wada 2004). Zwei Lösungen je Ellipse."""
    Q = K0.T @ C @ K0
    w, V = np.linalg.eigh(Q)
    if (w > 0).sum() == 1:
        w, V = -w[::-1], V[:, ::-1]
    if (w > 0).sum() != 2:
        return []
    l3, l2, l1 = w  # l1 >= l2 > 0 > l3
    V = V[:, ::-1]
    g, h = np.sqrt((l1 - l2) / (l1 - l3)), np.sqrt((l2 - l3) / (l1 - l3))
    z0 = l2 * r / np.sqrt(-l1 * l3)
    out = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            n = V @ np.array([s2 * g, 0, -s1 * h])
            c = z0 * V @ np.array([s2 * (l3 / l2) * g, 0, -s1 * (l1 / l2) * h])
            if c[2] < 0:
                c, n = -c, -n
            if n[2] > 0:
                n = -n  # Brettnormale zeigt zur Kamera
            out.append((n, c))
    return out


def start_pose(peaks, conf):
    """Lage des Bretts aus den Drahtkreuzen: robuste Ellipse, geschlossene Kreislage, Drehlage aus dem 18-Grad-Raster.
    Das Raster wiederholt sich alle 18 Grad. Aufgelöst wird das über die Annahme, dass die 20 im Bild oben liegt."""
    if len(peaks) < 8:
        return None
    o = np.argsort(-conf)[:30]
    pk, cf = peaks[o], conf[o]
    rng = np.random.default_rng(0)
    best = None
    pr = np.sqrt(cf) / np.sqrt(cf).sum()
    for _ in range(400):
        C = _conic(pk[rng.choice(len(pk), 5, replace=False, p=pr)])
        if np.linalg.det(C[:2, :2]) <= 0:
            continue
        inl = _sampson(C, pk) < 2.5
        v = cf[inl].sum()
        if best is None or v > best[0]:
            best = (v, inl)
    if best is None or best[1].sum() < 8:
        return None
    inl = best[1]
    for _ in range(3):
        C = _conic(pk[inl])
        inl = _sampson(C, pk) < 2.5
        if inl.sum() < 8:
            return None
    ray = np.c_[(pk[inl] - [540, 960]) / 1390, np.ones(inl.sum())]
    sol = []
    for n, c in circle_pose(C, 170.0):
        y = np.cross([1.0, 0, 0], n)  # Brettsenkrechte ohne Verrollung: kein Anteil in Bildzeilenrichtung
        y /= -np.sign(y[1]) * np.linalg.norm(y)
        x = np.cross(y, n)  # rechtshändig: x × y = n
        P = ray * ((n @ c) / (ray @ n))[:, None] - c
        rad = np.linalg.norm(P, axis=1)
        a = np.arctan2(P @ x, P @ y)
        m = np.mean(np.exp(1j * 20 * a))
        off = np.angle(m) / 20 - np.pi / 20  # Grenzen liegen bei 9 + 18 k Grad
        off = (off + np.pi / 20) % (np.pi / 10) - np.pi / 20
        sol.append((abs(m) - np.std(rad) / 170, off, x, y, n, c))
    if not sol:
        return None
    res = None
    for q, off, x, y, n, c in sorted(sol, key=lambda t: -t[0])[:2]:
        co, si = np.cos(off), np.sin(off)
        # Brett um off im Uhrzeigersinn drehen
        R = np.column_stack([co * x - si * y, si * x + co * y, n])
        s = _icp(pk, R, c, (12, 8, 6, 6))
        if s is not None and (res is None or s[0] < res[0]):
            res = s
    if res is None or res[1] < 9:
        return None
    return K0 @ np.column_stack([res[2][:, 0], res[2][:, 1], res[3]])


def colour_parity(img, x0, y0, q):
    """Unabhängige Prüfung der Drehlage: Triple und Doppel müssen abwechselnd rot (20, 18, ...) und grün sein. Erwartet > 0."""
    a = np.arange(20) * np.pi / 10
    v = []
    for r in (103.0, 166.0):
        uv = project_h(q, np.stack([r * np.sin(a), r * np.cos(a)], 1))
        c = bilinear(img.astype(np.float32), uv[:, 0] - x0, uv[:, 1] - y0)
        v.append((c[:, 0] - c[:, 1]) / (c[:, 0] + c[:, 1] + 1))
    v = np.concatenate(v)
    v = v - np.median(v)
    return float(np.mean(np.sign(v) * np.tile([1, -1], 20)))


# ---------- Profilmodell Stufe + Steg ----------
_HALF, _STEP = 4.0, 0.5
_T = np.arange(-_HALF, _HALF + 1e-9, _STEP)
_U = np.arange(-2.6, 2.61, 0.1)
_WPX = np.array([0.6, 0.9, 1.3, 1.8, 2.4, 3.1])


def _bank(sig=0.95):
    M = np.zeros((len(_WPX), len(_U), len(_T), 3))
    for a, w in enumerate(_WPX):
        for b, u in enumerate(_U):
            left = 1 - ndtr((_T - u + w / 2) / sig)
            right = ndtr((_T - u - w / 2) / sig)
            B = np.stack([left, right, 1 - left - right], 1)
            M[a, b] = np.linalg.qr(B)[0]
    return M


_M = _bank()


def bilinear(img, x, y):
    h, w = img.shape[:2]
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    fx, fy = (x - i)[..., None], (y - j)[..., None]
    return (img[j, i] * (1 - fx) + img[j, i + 1] * fx) * (1 - fy) + (img[j + 1, i] * (1 - fx) + img[j + 1, i + 1] * fx) * fy


def _samples():
    S = []
    for j, n in ((0, 20), (1, 32), (2, 100), (3, 100), (4, 120), (5, 120)):
        for a in (np.arange(n) + 0.5) * 2 * np.pi / n:
            if j >= 2 and abs(((np.degrees(a) - 9) + 9) % 18 - 9) * np.pi / 180 * RING[j] < 5:  # Abstand zum Sektordraht
                continue
            S.append((j, -1, RING[j] * np.sin(a), RING[j] * np.cos(a), np.sin(a), np.cos(a)))
    for i in range(20):
        a = _ANG[i]
        for r in np.r_[np.arange(30, 95, 6.0), np.arange(112, 158, 5.0)]:
            S.append((-1, i, r * np.sin(a), r * np.cos(a), np.cos(a), -np.sin(a)))
    return np.array(S)


_S = _samples()
_RI, _SI, _XY, _NB = _S[:, 0].astype(int), _S[:, 1].astype(int), _S[:, 2:4], _S[:, 4:6]
_R = np.hypot(_XY[:, 0], _XY[:, 1])
SC = np.array([1, 1, 1e-2, 1, 1, 1e-2, 1e-3, 1e-3])  # Skalierung der Homographie-Parameter


def h_vec(H):
    H = H / H[2, 2]
    return H.ravel()[:8]


def project_h(q, P):
    """Brettpunkte -> Bild: Homographie (8) und radiale Restverzeichnung (1)."""
    H = np.append(q[:8], 1).reshape(3, 3)
    u = apply(H, P)
    d = (u - [540, 960]) / 1390
    return [540, 960] + (u - [540, 960]) * (1 + q[8] * (d**2).sum(1, keepdims=True))


def ring_fit(img, x0, y0, H0, board_ok=None):
    """Ausgleich aller Drahtmessungen. Unbekannte: 8 Homographie, 1 Verzeichnung, 6 Ringabweichungen, 20 Drahtwinkel."""
    img = img.astype(np.float32)
    q = np.append(h_vec(H0), 0.0)
    step = np.array([1e-5, 1e-5, 1e-3, 1e-5, 1e-5, 1e-3, 1e-8, 1e-8, 1e-4])
    out = None
    for it in range(4):
        p = project_h(q, _XY)
        n = project_h(q, _XY + 0.5 * _NB) - project_h(q, _XY - 0.5 * _NB)
        s = np.linalg.norm(n, axis=1)
        n = n / s[:, None]
        px = p[:, None] + _T[None, :, None] * n[:, None]
        inside = ((px[..., 0] > x0 + 1) & (px[..., 0] < x0 + img.shape[1] - 2) & (px[..., 1] > y0 + 1) & (px[..., 1] < y0 + img.shape[0] - 2)).all(1)
        if board_ok is not None:
            inside &= bilinear(board_ok[..., None], px[..., 0] - x0, px[..., 1] - y0)[..., 0].min(1) > 0.7
        prof = bilinear(img, px[..., 0] - x0, px[..., 1] - y0)
        if out is None:  # Drahtbreite einmal je Bild wählen
            tot = []
            for wmm in (0.7, 1.1, 1.5):
                lv = np.abs(_WPX[None] - (wmm * s)[:, None]).argmin(1)
                rs = _residuals(prof, lv)
                tot.append(np.median(rs.min(1)[inside]) if inside.any() else 1e9)
            wmm = (0.7, 1.1, 1.5)[int(np.argmin(tot))]
        lv = np.abs(_WPX[None] - (wmm * s)[:, None]).argmin(1)
        rs = _residuals(prof, lv)
        k = np.clip(rs.argmin(1), 1, len(_U) - 2)
        a, b, c = rs[np.arange(len(k)), k - 1], rs[np.arange(len(k)), k], rs[np.arange(len(k)), k + 1]
        cur = np.maximum(a - 2 * b + c, 1e-6)
        m = _U[k] + 0.1 * 0.5 * (a - c) / cur
        noise = np.maximum(b / (3 * len(_T) - 10), 2.0)
        sig = np.sqrt(2 * noise / (cur / 0.01))  # Streuung der Kantenlage aus Krümmung und Restfehler
        ok = inside & (sig < 0.6) & (k > 1) & (k < len(_U) - 2) & (_RI != 0)
        if ok.sum() < 120:
            return None
        sig = np.hypot(sig, 0.12)
        # Linearisierung
        J = np.zeros((len(_S), 9 + 6 + 20))
        for z in range(9):
            dq = q.copy(); dq[z] += step[z]
            J[:, z] = ((project_h(dq, _XY) - p) * n).sum(1) / step[z]
        rr, ss = _RI >= 0, _SI >= 0
        J[np.nonzero(rr)[0], 9 + _RI[rr]] = s[rr]            # Ring um 1 mm größer
        J[np.nonzero(ss)[0], 15 + _SI[ss]] = (s * _R)[ss]    # Draht um 1 rad gedreht
        A, y = J[ok] / sig[ok, None], m[ok] / sig[ok]
        col = np.r_[1 / SC * np.array([1, 1, 1, 1, 1, 1, 1, 1]), 1, np.ones(6), np.ones(20)]
        prior = np.r_[np.zeros(8), 1 / 0.02, 1 / 0.12, 1 / 0.15, np.full(4, 1 / 0.3), np.full(20, 1 / np.radians(0.15))]
        dev = np.r_[np.zeros(8), q[8], np.zeros(26)]
        scale = np.r_[np.array([1e-2, 1e-2, 1, 1e-2, 1e-2, 1, 1e-5, 1e-5]), 1e-3, np.ones(6), np.full(20, 1e-3)]
        x = np.zeros(35)
        w = np.ones(len(y))
        for _ in range(6):
            r = y - A @ x
            sg = max(1.4826 * np.median(np.abs(r)), 0.3)
            w = 1 / np.sqrt(1 + (r / (2.0 * sg)) ** 2)
            Aw = np.vstack([A * w[:, None], np.diag(prior)]) * scale
            yw = np.append(y * w, -prior * dev)
            N = Aw.T @ Aw + 1e-12 * np.eye(35)
            x = np.linalg.solve(N, Aw.T @ yw) * scale
        r = y - A @ x
        chi = float(np.sum((w * r) ** 2) / max(np.sum(w**2) - 9, 1))
        q = q + x[:9]
        out = dict(q=q, delta_r=x[9:15].copy(), delta_t=x[15:35].copy(), n=int(ok.sum()), chi=chi, wire_mm=wmm)
    C = np.linalg.inv(N) * np.outer(scale, scale) * max(chi, 1.0)
    out["cov"] = C
    # Feinabgleich: gemessene Lage der einzelnen Ringe und Drähte bleibt relativ zur zuletzt gelösten Homographie
    out["res_mm"] = float(np.sqrt(np.average((r * sig[ok] / s[ok]) ** 2, weights=w**2)))
    return out


def _residuals(prof, lv):
    rs = np.empty((len(prof), len(_U)))
    for a in range(len(_WPX)):
        m = lv == a
        if m.any():
            y = prof[m]
            z = np.tensordot(y.transpose(0, 2, 1), _M[a], axes=([2], [1]))  # n, Kanal, Lage, Basis
            rs[m] = (y**2).sum((1, 2))[:, None] - (z**2).sum((1, 3))
    return rs


# ---------- Bild -> Faserfläche, mit Drahthöhe und Kovarianz ----------
def undistort(q, uv):
    d = (np.atleast_2d(uv) - [540, 960]) / 1390
    x = d.copy()
    for _ in range(4):
        x = d / (1 + q[8] * (x**2).sum(1, keepdims=True))
    return x * 1390 + [540, 960]


def fibre_homography(q, h=H_WIRE):
    """Drahtkäfig-Homographie in die Faserfläche verschieben: H0 = Hw - h * K r3 (Zwei-Ebenen-Modell)."""
    Hw = np.append(q[:8], 1).reshape(3, 3)
    B = np.linalg.solve(K0, Hw)
    lam = 2 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
    if B[2, 2] < 0:
        lam = -lam
    B = B * lam
    r3 = np.cross(B[:, 0], B[:, 1])
    r3 /= np.linalg.norm(r3)
    H = B.copy()
    H[:, 2] -= h * r3
    return K0 @ H, B, r3


def to_board(q, uv, h=H_WIRE):
    H, _, _ = fibre_homography(q, h)
    return apply(np.linalg.inv(H), undistort(q, uv))


def board_cov(fit, uv, cov_px, use_theta=True):
    """Kovarianz des Brettpunkts: Bildmessung + Geometrie + Drahthöhe."""
    q = fit["q"]
    c = to_board(q, uv)[0]
    e = 0.05
    Jp = np.stack([(to_board(q, uv + d)[0] - to_board(q, uv - d)[0]) / (2 * e) for d in np.eye(2) * e], 1)
    S = Jp @ cov_px @ Jp.T
    if use_theta:
        st = np.array([1e-5, 1e-5, 1e-3, 1e-5, 1e-5, 1e-3, 1e-8, 1e-8, 1e-4])
        Jt = np.stack([(to_board(q + d, uv)[0] - c) / d[k] for k, d in enumerate(np.diag(st))], 1)
        S = S + Jt @ fit["cov"][:9, :9] @ Jt.T
    jh = (to_board(q, uv, H_WIRE + 0.1)[0] - to_board(q, uv, H_WIRE - 0.1)[0]) / 0.2
    return c, S + np.outer(jh, jh) * H_WIRE_SD**2, Jp


def two_conics(E1, E2, r1, r2):
    """Selbsttest: Eigenwerte von E1^-1 E2 zweier konzentrischer Kreisbilder sind (1, 1, (r2/r1)^2) bis auf Skalierung."""
    w, V = np.linalg.eig(np.linalg.solve(E1, E2))
    w = np.real(w)
    k = int(np.argmax([min(abs(w[i] - w[(i + 1) % 3]), abs(w[i] - w[(i + 2) % 3])) for i in range(3)]))
    o = [i for i in range(3) if i != k]
    c = np.real(V[:, k])
    return float(np.sqrt(abs(w[k] / np.mean(w[o])))), c[:2] / c[2]
