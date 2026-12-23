"""Bildtafel: drei der sechs falsch angenommenen Scheinpunkte von V1 und K (Testsatz)."""
import pickle, sys, warnings
import cv2
import numpy as np
import decide as D, geometry as G, run_extract as RE

warnings.filterwarnings("ignore")
T, m = pickle.load(open(D.DATA + "/tabellen.pkl", "rb"))
test = {r["seed"]: r for r in D.load("test")}
out = []
for s, v in ((301277, "K"), (300371, "V1"), (300593, "K")):
    r = test[s]; D.raw_conf([r]); D.apply_conf([r], m)
    hs = D.hits(r, v, m); a = D.match(hs, r["truth"])
    h = max((h for h, k in zip(hs, a) if k < 0), key=lambda h: h["S"])
    uv = G.project_h(r["fit"]["q"], np.array([[h["x"], h["y"]]]))[0]
    sc, im, x0, y0 = RE.render(s, "grund")
    R, Z = 75, 6
    c = np.round(uv - [x0, y0]).astype(int) + R
    p = cv2.copyMakeBorder(im, R, R, R, R, cv2.BORDER_REPLICATE)[c[1] - R:c[1] + R, c[0] - R:c[0] + R]
    p = np.ascontiguousarray(cv2.resize(p, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC))
    cv2.circle(p, (R * Z, R * Z), 26, (255, 0, 255), 5, cv2.LINE_AA)
    out += [p, np.full((p.shape[0], 24, 3), 250, np.uint8)]
W = cv2.resize(np.hstack(out[:-1]), None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA)
cv2.imwrite(sys.argv[1], cv2.cvtColor(W, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(W.shape)
