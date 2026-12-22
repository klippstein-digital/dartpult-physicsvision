"""Beispielbild für die Studie: Messung, Fehlerellipse und Entscheidung an einer eigenen synthetischen Szene."""
import json, pickle, sys, warnings
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import data, decide as D, geometry as G, methods as M, run_extract as RE, scene as S

warnings.filterwarnings("ignore")
seed, out, tau = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
pH, pL = (pickle.load(open(f"/home/claude/pv_data/{t}.pkl", "rb")) for t in ("hr", "lr"))
m = D.train_models(D.load("dev"))
sc, im, x0, y0 = RE.render(seed, "grund")
rec = [RE.analyse(seed, "grund", pH, pL)]
D.raw_conf(rec); D.apply_conf(rec, m)
r = rec[0]
hs = D.hits(r, "K", m)
a = D.match(hs, r["truth"])
q = r["fit"]["q"]
Z = 4
big = cv2.resize(im, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
P = lambda uv: tuple(np.round((np.asarray(uv) - [x0, y0] + 0.5) * Z).astype(int).tolist())
lay = big.copy()
t = np.linspace(0, 2 * np.pi, 361)
for ro in S.RING:
    pts = np.round((G.project_h(q, np.stack([ro * np.sin(t), ro * np.cos(t)], 1)) - [x0, y0] + 0.5) * Z).astype(np.int32)
    cv2.polylines(lay, [pts], False, (0, 220, 255), 2, cv2.LINE_AA)
for b in G._ANG:
    p = G.project_h(q, np.array([[15.9 * np.sin(b), 15.9 * np.cos(b)], [170 * np.sin(b), 170 * np.cos(b)]]))
    cv2.line(lay, P(p[0]), P(p[1]), (0, 220, 255), 2, cv2.LINE_AA)
big = cv2.addWeighted(big, 0.35, lay, 0.65, 0)
pose = M.Pose(q)
info = []
for i, tr in enumerate(r["truth"]):
    k = np.nonzero(a == i)[0]
    h = hs[k[0]] if len(k) else None
    if h is not None:
        X = h["X"]; mu = X.mean(0); C = np.cov(X.T)
        w, V = np.linalg.eigh(C)
        e = mu + (V @ (np.sqrt(w * 5.99)[:, None] * np.stack([np.cos(t), np.sin(t)]))).T
        uv, _ = pose.proj(np.c_[e, 0 * t])
        ok = h["S"] >= tau
        cv2.polylines(big, [np.round((uv - [x0, y0] + 0.5) * Z).astype(np.int32)], True, (255, 0, 255), 2, cv2.LINE_AA)
        info.append((tr, h, ok))
    else:
        info.append((tr, None, False))
    print(tr["field"], "sichtbar", tr["contact_visible"], "Draht %.1f mm" % tr["wire"], None if h is None else (h["f"], round(h["S"], 3), "Fehler %.2f mm" % np.hypot(h["x"] - tr["x"], h["y"] - tr["y"])))
F = lambda s, b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), s)
H0 = 1080
s = H0 / big.shape[0]
left = Image.fromarray(cv2.resize(big, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
cv = Image.new("RGB", (left.width + 24 + 640, H0), (250, 250, 248))
cv.paste(left, (0, 0))
dr = ImageDraw.Draw(cv)
y = 0
for i, (tr, h, ok) in enumerate(info):
    c = P(tr["uv"]); half = 15 * Z
    pad = np.pad(big, ((half, half), (half, half), (0, 0)), mode="edge")
    ins = Image.fromarray(cv2.resize(pad[c[1]:c[1] + 2 * half, c[0]:c[0] + 2 * half], (344, 344), interpolation=cv2.INTER_CUBIC))
    cv.paste(ins, (left.width + 24, y))
    px, py = c[0] * s, c[1] * s
    dr.ellipse([px - 17, py - 17, px + 17, py + 17], outline=(255, 0, 255), width=3)
    dr.text((px + 20, py - 38), str(i + 1), font=F(28, True), fill=(255, 0, 255), stroke_width=3, stroke_fill=(255, 255, 255))
    tx = left.width + 24 + 344 + 22
    dr.text((tx, y + 40), "Dart %d" % (i + 1), font=F(30, True), fill=(30, 30, 30))
    if not tr["contact_visible"]:
        L = ["Kontakt verdeckt", "nicht bestimmbar"]
    elif h is None or h["S"] == 0:
        L = ["Kontakt sichtbar,", "aber nicht erkannt"]
    else:
        L = ["Feld %s" % h["f"], "Sicherheit %d %%" % np.floor(100 * h["S"])]
    for j, z in enumerate(L):
        dr.text((tx, y + 92 + 38 * j), z, font=F(25), fill=(60, 60, 60))
    dr.text((tx, y + 188), "zählen" if ok else "nachfragen", font=F(30, True), fill=(0, 120, 60) if ok else (190, 70, 0))
    y += 368
cv.save(out)
json.dump(dict(seed=seed), open("/tmp/bild.json", "w"))
