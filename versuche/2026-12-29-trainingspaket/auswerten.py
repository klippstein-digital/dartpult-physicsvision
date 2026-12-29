"""Misst ein Ergebnis des Trainingspakets auf den echten Fotos, gleiches Verfahren wie bei V3.

python auswerten.py ergebnis.zip ausgabe.json      (Pfade der Fotos wie in versuche/2026-12-29-echtfotos)"""
import io, json, os, sys, zipfile
HIER = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HIER, "paket", "teile")]
import numpy as np, torch
import netz
sys.path[:0] = ["/home/claude/fotos1/skripte", "/home/claude/fotos1/gen"]
import echtheit as E

z = zipfile.ZipFile(sys.argv[1])
w = np.load(io.BytesIO(z.read("gewichte.npz")))
prot = json.loads(z.read("protokoll.json"))
n = netz.Netz()
n.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files}, strict=True)
n.eval()


def fwd(_, x):
    x = np.asarray(x)
    h, b = x.shape[1:3]
    x = np.pad(x, ((0, 0), (0, -h % 32), (0, -b % 32), (0, 0)), mode="edge")
    with torch.no_grad():
        return n(torch.from_numpy(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).numpy()[:, :h, :b]


E.fwd = fwd
ein = E.einstellen(None, n=int(sys.argv[3]) if len(sys.argv) > 3 else 300)
r = E.fotos(None, ein)
d = [v for v in r.values() if v["dart"]]
ok = [v for v in d if v["ab"] is not None and v["ab"] < 3]
falsch = sum(v["falsch"] for v in r.values()) / len(r)
print(f"Schritte {prot['schritt']} von {prot['gesamt']}, Gerät {prot['geraet']}, {prot['stunden']} h")
print(f"gefunden {len(ok)} von {len(d)}, richtiges Feld {sum(v['feld'] == v['wahr'] for v in ok)}, falsche je Foto {falsch:.2f}, Abstand Median {np.median([v['ab'] for v in ok]) if ok else float('nan'):.2f} mm")
print("Bewertung:", "trägt" if len(ok) >= 38 and falsch <= 1 else "teilweise" if len(ok) >= 24 and falsch <= 1 else "trägt nicht")
json.dump(dict(gefunden=len(ok), darts=len(d), falsch_je_foto=falsch, fotos=r, protokoll=prot), open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
