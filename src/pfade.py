"""Speicherorte. Zwischenstände: Ordner aus der Umgebungsvariable PV_DATA, sonst ../daten. Netze: zuerst dort, sonst die mitgelieferten."""
import os

HIER = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("PV_DATA") or os.path.normpath(os.path.join(HIER, "..", "daten"))
os.makedirs(DATA, exist_ok=True)


def netz(name):
    p = os.path.join(DATA, name + ".pkl")
    return p if os.path.exists(p) else os.path.normpath(os.path.join(HIER, "..", "netze", name + ".pkl"))
