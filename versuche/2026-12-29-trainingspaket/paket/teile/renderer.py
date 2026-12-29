"""Lädt den Bildrechner (render2.c). Windows: beiliegende renderer.dll. Mac und Linux: wird beim ersten Start auf dem Gerät übersetzt."""
import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import sys

HIER = os.path.dirname(os.path.abspath(__file__))
ARBEIT = os.environ.get("DARTPULT_ARBEIT") or os.path.join(os.path.dirname(HIER), "arbeit")


def _pfad() -> str:
    if sys.platform == "win32":
        return os.path.join(HIER, "renderer.dll")
    with open(os.path.join(HIER, "render2.c"), "rb") as f:
        k = hashlib.sha256(f.read()).hexdigest()[:12]
    return os.path.join(ARBEIT, f"renderer-{k}" + (".dylib" if sys.platform == "darwin" else ".so"))


def uebersetzen() -> str:
    ziel = _pfad()
    if os.path.exists(ziel):
        return ziel
    if sys.platform == "win32":
        raise RuntimeError("Die Datei teile\\renderer.dll fehlt. Bitte das Paket noch einmal vollständig entpacken.")
    os.makedirs(ARBEIT, exist_ok=True)
    tmp = ziel + ".neu"
    rest = ["-O3", "-ffast-math", "-shared", "-fPIC", os.path.join(HIER, "render2.c"), "-o", tmp, "-lm"]
    wege = [[c] for c in ("clang", "gcc", "cc") if shutil.which(c)]
    fehler = []
    for w in wege:
        for ziel_cpu in (["-mcpu=native"] if sys.platform == "darwin" else ["-march=native"], []):
            try:
                r = subprocess.run(w + ziel_cpu + rest, capture_output=True, text=True, timeout=300)
            except (OSError, subprocess.TimeoutExpired) as e:
                fehler.append(f"{w[0]}: {e}")
                break
            if r.returncode == 0:
                os.replace(tmp, ziel)
                return ziel
            fehler.append(f"{w[0]}: {(r.stderr or r.stdout).strip()[-300:]}")
    raise RuntimeError("Der Bildrechner ließ sich nicht übersetzen. Auf dem Mac hilft meist: xcode-select --install\n" + "\n".join(fehler[-2:]))


def laden() -> ct.CDLL:
    p = uebersetzen()
    try:
        return ct.CDLL(p)
    except OSError as e:
        raise RuntimeError(f"Der Bildrechner lässt sich nicht laden ({e}). Unter Windows blockiert das eventuell die „Intelligente App-Steuerung“ oder ein Virenschutz.") from e
