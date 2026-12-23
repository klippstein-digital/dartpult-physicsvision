"""Machbarkeitsprobe: dasselbe Netz als Core-ML-Programm (.mlpackage) mit flexibler Eingabegröße.
Prüft nur die Umwandelbarkeit. Laufzeit und Zahlengleichheit müssen auf einem echten iPhone gemessen werden."""
import pickle, sys
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb

src, dst = sys.argv[1], sys.argv[2]
P = [(np.transpose(k, (3, 2, 0, 1)).astype(np.float32), b.astype(np.float32)) for k, b in pickle.load(open(src, "rb"))]
SHAPES = [(1, 3, 768, 768), (1, 3, 1056, 1056)]


def conv(x, i, s=1, act=True):
    w, b = P[i]
    pad = [0, 0, 0, 0] if w.shape[2] == 1 else ([1, 1, 1, 1] if s == 1 else [0, 1, 0, 1])  # wie "SAME" im Training
    y = mb.conv(x=x, weight=w, bias=b, strides=[s, s], pad_type="custom", pad=pad)
    return mb.relu(x=y) if act else y


up = lambda x: mb.upsample_nearest_neighbor(x=x, scale_factor_height=2, scale_factor_width=2)


@mb.program(input_specs=[mb.TensorSpec(shape=SHAPES[0])], opset_version=ct.target.iOS18)
def prog(bild):
    x = mb.sub(x=mb.mul(x=bild, y=np.float32(1 / 255)), y=np.float32(0.45))
    a = conv(x, 0)
    b = conv(conv(a, 1, 2), 2)
    c = conv(conv(b, 3, 2), 4)
    d = conv(conv(c, 5, 2), 6)
    d = mb.add(x=d, y=conv(d, 7))
    c = conv(mb.add(x=up(conv(d, 8)), y=c), 9)
    b = conv(mb.add(x=up(conv(c, 10)), y=b), 11)
    y = conv(mb.add(x=up(conv(b, 12)), y=a), 13)
    o = conv(y, 14, act=False)
    k, h, r = mb.split(x=o, split_sizes=[5, 3, 2], axis=1)
    return mb.softmax(x=k, axis=1, name="klassen"), mb.sigmoid(x=h, name="karten"), mb.identity(x=r, name="richtung")


m = ct.convert(prog, minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
m.short_description = "PhysicsVision Forschungsnetz: Pixelkarten für Pfeilteile, Schatten, Kontakt und Drahtkreuze. Gibt keine Felder aus."
m.save(dst)
macs, sz, h = 0, 768 * 768, [1, 4, 4, 16, 16, 64, 64, 64, 64, 16, 16, 4, 4, 1, 1]
for (w, b), q in zip(P, h):
    macs += w.size * sz / q
print("Parameter", sum(w.size + b.size for w, b in P), "| Rechenoperationen bei 768×768: %.1f Mrd. MAC" % (macs / 1e9))
