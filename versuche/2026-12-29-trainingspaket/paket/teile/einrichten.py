"""Installiert PyTorch, NumPy und OpenCV in den Ordner werkzeug und prüft, ob die Grafikkarte wirklich rechnet."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

HIER = os.path.dirname(os.path.abspath(__file__))
PAKET = os.path.dirname(HIER)
ARBEIT = os.environ.get("DARTPULT_ARBEIT") or os.path.join(PAKET, "arbeit")
MERKER = os.path.join(PAKET, "werkzeug", "eingerichtet.json")
GRUND = ["numpy>=2,<3", "opencv-python-headless>=4.10"]
# Laufzeitdateien von Microsoft, die das aktuelle PyTorch braucht. Sie kommen nur in den Ordner dieses Pakets, Windows selbst bleibt unverändert.
# Am 29.12.2026 geprüft: Inhalt passt zur Signatur, Zertifikatskette führt zum Microsoft-Stammzertifikat (Sperrliste nicht abrufbar). Hier zählt die Prüfsumme.
LAUFZEIT = "msvc-runtime==14.51.36231"
LAUFZEIT_DATEIEN = {
    "msvcp140.dll": "7c26614e1d733892c2deac7e245ce115504b1d80592dd0a01b08e3e5a55f89ca",
    "msvcp140_1.dll": "206c931bf90fdad8816de3b5e2ef80b2bcaa9406c89ecc05fe6fddffe251e982",
    "msvcp140_2.dll": "d50d7883f20d1dc6191768d3746f52dd9cac89c346ffaed5be1f110c2f34a838",
    "msvcp140_atomic_wait.dll": "3d0cbfaa1bf3eecf5a3f4491d2960ee803cb994f30292c6adc4a07c498f60e2b",
    "msvcp140_codecvt_ids.dll": "8a65c7596ef2e6938731f5a1058e7e40145b6d97967cc649231a076b9a608d78",
    "vcruntime140_threads.dll": "40f39e8cee5f5a531b4010e18b807e8fe265b908dc58f959ecb7ebc6ea6cb11a",
}
PROBE = """
import sys, torch
a = sys.argv[1]
if a == "cuda":
    if not torch.cuda.is_available():
        print("keine CUDA-Karte erkannt"); sys.exit(2)
    print(torch.cuda.get_device_name(0))
if a == "mps" and not torch.backends.mps.is_available():
    print("Apple-Grafikeinheit nicht nutzbar"); sys.exit(2)
x = torch.randn(4, 8, 32, 32, device=a, requires_grad=True)
y = torch.nn.functional.conv2d(x, torch.randn(8, 8, 3, 3, device=a), padding=1).relu().sum(); y.backward()
assert torch.isfinite(x.grad).all().item()
print("PyTorch", torch.__version__)
"""


def melde(t):
    print(t, flush=True)
    os.makedirs(ARBEIT, exist_ok=True)
    with open(os.path.join(ARBEIT, "einrichtung.txt"), "a", encoding="utf-8") as f:
        f.write(t + "\n")


def probe(a):
    try:
        r = subprocess.run([sys.executable, "-c", PROBE, a], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    except subprocess.TimeoutExpired:
        return False, "keine Antwort"
    return r.returncode == 0, " ".join((r.stdout + " " + r.stderr[-400:]).split())


def hole(uv, pakete, *mehr):
    return subprocess.run([uv, "pip", "install", "--python", sys.executable, *mehr, *pakete]).returncode == 0


def laufzeit(uv):
    """Legt die Laufzeitdateien neben python.exe, dort sucht Windows zuerst."""
    if not hole(uv, [LAUFZEIT]):
        return False
    for name, summe in LAUFZEIT_DATEIEN.items():
        von, nach = os.path.join(sys.prefix, name), os.path.join(sys.base_prefix, name)
        with open(von, "rb") as f:
            inhalt = f.read()
        if hashlib.sha256(inhalt).hexdigest() != summe:
            melde(f"Die Prüfsumme von {name} stimmt nicht.")
            return False
        if not os.path.exists(nach):
            with open(nach, "wb") as f:
                f.write(inhalt)
    return True


def main():
    uv = sys.argv[1]
    if os.path.exists(MERKER):
        return 0
    frei = shutil.disk_usage(PAKET).free / 2 ** 30
    noetig = 15 if sys.platform == "win32" else 4
    if frei < noetig:
        melde(f"Zu wenig Platz: frei sind {frei:.0f} GB, gebraucht werden {noetig} GB.")
        return 1
    art = "cpu"
    if sys.platform == "win32":
        melde("Die Rechenprogramme werden geladen, je nach Grafikkarte etwa 3 GB. Das kann eine Weile dauern …")
        if not hole(uv, GRUND) or not laufzeit(uv):
            melde("Laden fehlgeschlagen. Bitte die Internetverbindung prüfen und neu starten.")
            return 1
        smi = shutil.which("nvidia-smi")
        if not smi:
            melde("Es wurde kein NVIDIA-Treiber gefunden. Bitte zuerst den Treiber installieren (nvidia.com/drivers oder NVIDIA App), danach neu starten.")
            return 1
        r = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
        melde("Grafikkarte: " + " ".join(r.stdout.split()))
        geladen = False
        # „auto“ wählt nach dem Grafiktreiber. Passt das nicht, folgen die Fassungen, die RTX-50-Karten unterstützen.
        for wahl in ("auto", "cu132", "cu130", "cu128"):
            if not hole(uv, ["torch"], "--torch-backend", wahl, "--reinstall-package", "torch"):
                melde(f"Fassung {wahl}: nicht verfügbar.")
                continue
            geladen = True
            ok, text = probe("cuda")
            melde(f"Fassung {wahl}: {text}")
            if ok:
                art = "cuda"
                break
        else:
            if not geladen:
                melde("PyTorch ließ sich nicht laden. Bitte die Internetverbindung prüfen und neu starten.")
                return 1
            melde("Die Grafikkarte lässt sich nicht nutzen. Meist hilft ein neuer NVIDIA-Treiber (nvidia.com/drivers oder NVIDIA App). Danach neu starten.")
            melde("Wenn es danach noch nicht geht: bitte die Datei arbeit\\einrichtung.txt an Claude schicken.")
            return 1
    else:
        melde("Die Rechenprogramme werden geladen …")
        if not hole(uv, GRUND + ["torch"]):
            melde("Laden fehlgeschlagen. Bitte die Internetverbindung prüfen und neu starten.")
            return 1
        for a in (("mps", "cpu") if sys.platform == "darwin" else ("cuda", "cpu")):
            ok, text = probe(a)
            melde(f"{a}: {text}")
            if ok:
                art = a
                break
        else:
            return 1
    with open(MERKER, "w", encoding="utf-8") as f:
        json.dump(dict(geraet=art, python=sys.version.split()[0]), f)
    melde("Einrichtung fertig.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
