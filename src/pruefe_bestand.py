"""Nebenbefunde am Bestand nachstellen: Einheiten der YOLOX-Rohausgabe, Dateiendung beim Export, NMS-Radius."""
import json
import numpy as np
import scene as S, geometry as G

out = {}
# 1. suggestCalibration rechnet x*1080, y*1920. handleFrame lässt Werte > 1,5 unverändert. Rohausgaben liegen in 0..640.
hit = tot = far = 0
for seed in range(60000, 60300):
    sc = S.make_scene(seed)
    net = lambda uv: uv * [640 / 1080, 640 / 1920]
    cal = net(S.project(sc, np.c_[G.CAL_BOARD, np.zeros(4)])) * [1080, 1920]
    H = G.swift_calibration(list(cal))
    for t in S.truth(sc):
        b = G.apply(H, net(t["uv"])[None])[0]
        tot += 1; far += np.hypot(*b) > 178
        hit += G.names(*G.fields(b[None]))[0] == t["field"]
out["einheiten"] = dict(darts=tot, ausserhalb_178mm=int(far), feld_richtig=int(hit))
# 2. Zwei Spitzen näher als 8 Netzpixel gelten im Bestand als eine
d = []
for seed in range(60000, 61500):
    sc = S.make_scene(seed)
    t = S.truth(sc)
    for i in range(len(t)):
        for j in range(i):
            a = (t[i]["uv"] - t[j]["uv"]) * [640 / 1080, 640 / 1920]
            d.append((np.hypot(*a) < 8, np.hypot(t[i]["x"] - t[j]["x"], t[i]["y"] - t[j]["y"])))
d = np.array(d)
m = d[:, 0] == 1
out["nms"] = dict(paare=len(d), verschmolzen=int(m.sum()), groesster_abstand_mm=float(d[m, 1].max()), median_abstand_mm=float(np.median(d[m, 1])))
# 3. ML-Programm mit Endung .mlmodel sichern
try:
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3))])
    def p(x):
        return mb.relu(x=x)

    ct.convert(p, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17).save("/tmp/DartpultYOLOX.mlmodel")
    out["endung"] = "gespeichert"
except Exception as e:
    out["endung"] = str(e)[:200]
json.dump(out, open("../ergebnisse/nebenbefunde.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
