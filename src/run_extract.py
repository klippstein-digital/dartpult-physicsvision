"""Stufe 1: Bilder erzeugen, Netze rechnen, Rohmessungen ablegen. Aufruf: run_extract.py <satz> <teil> <teile>"""
import pickle, sys, time

import cv2
import jax, jax.numpy as jnp
import numpy as np

import data, methods, net
import scene as S

SETS = {  # Name: (Startwert, Anzahl, Bereich) – disjunkte Zufallsbereiche, Training liegt bei 5/6 Mio.
    "dev": (100_000, 400, "grund"),
    "kal": (200_000, 1200, "grund"),
    "test": (300_000, 1500, "grund"),
    "v_brett": (400_000, 400, "brett"),
    "v_licht": (500_000, 400, "licht"),
    "v_optik": (600_000, 400, "optik"),
}
fwd = jax.jit(net.forward)


def run_net(p, im, m):
    h, w = im.shape[:2]
    H, W = -(-h // m) * m, -(-w // m) * m
    x = np.pad(im, ((0, H - h), (0, W - w), (0, 0)), mode="reflect")
    return np.asarray(fwd(p, jnp.asarray(x[None], jnp.float32)))[0, :h, :w]


def render(seed, dom):
    sc, cam = S.make_scene(seed, dom), S.cam_params(seed, dom)
    x0, y0, w, h = S.board_crop(sc)
    x1, y1 = -(-(x0 + w) // 27) * 27, -(-(y0 + h) // 24) * 24
    x0, y0 = x0 // 27 * 27, y0 // 24 * 24
    return sc, S.shoot(sc, cam, x0, y0, x1 - x0, y1 - y0), x0, y0


def analyse(seed, dom, pH, pL):
    sc, im, x0, y0 = render(seed, dom)
    h, w = im.shape[:2]
    lo = cv2.resize(im, (w // 27 * 16, h // 3), interpolation=cv2.INTER_AREA)
    M = methods.Maps(run_net(pH, im, 96), x0, y0)
    ML = methods.Maps(run_net(pL, lo, 64), x0 // 27 * 16, y0 // 3, data.SX, data.SY)
    d = sc.d[0]
    r = methods.extract(im, x0, y0, M, ML, (sc._Lp, d.Lb, d.Ls + d.Lf), (d.rp, d.rb, d.rs), data.cross_points(sc)[S.CAL_IDX], seed)
    r.update(seed=seed, truth=S.truth(sc), wire=(sc.wire_w, sc.wire_h), dr=np.array(sc.dr[:]), dth=np.array(sc.dth[:]), cam=(np.array(sc.O[:]), sc.f, sc.k1))
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)  # Prüfgitter für den reinen Geometriefehler
    P = np.concatenate([np.stack([q * np.sin(a), q * np.cos(a), 0 * a], 1) for q in (40, 103, 166)])
    r["grid"] = (P[:, :2], S.project(sc, P))
    return r


if __name__ == "__main__":
    name, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    start, n, dom = SETS[name]
    pH, pL = (pickle.load(open(f"/home/claude/pv_data/{t}.pkl", "rb")) for t in ("hr", "lr"))
    out, t0 = [], time.time()
    for i in range(part, n, parts):
        out.append(analyse(start + i, dom, pH, pL))
        if len(out) % 50 == 0:
            print(name, part, len(out), "%.2f s/Bild" % ((time.time() - t0) / len(out)), flush=True)
    pickle.dump(out, open(f"/home/claude/pv_data/mess_{name}_{part}.pkl", "wb"))
    print(name, part, "fertig", flush=True)
