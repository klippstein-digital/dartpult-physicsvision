"""Dartpult PhysicsVision: Training des Erkennungsnetzes nur mit berechneten Bildern. Läuft auf Windows (NVIDIA) und Mac (Apple-Chip).

Unterbrechen: Strg+C. Weitermachen: dieselbe Startdatei noch einmal starten."""
# torch darf hier oben nicht stehen: Unter Windows lädt jeder Hilfsprozess diese Datei mit und würde sonst mehrere Gigabyte belegen.
import argparse
import json
import math
import os
import platform
import sys
import threading
import time
import zipfile

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
PAKET = os.path.dirname(HIER)
ARBEIT = os.environ.get("DARTPULT_ARBEIT") or os.path.join(PAKET, "arbeit")
FASSUNG = "P1"
STAPEL, LR, LR_ENDE, ANLAUF, GLAETTUNG = 64, 1e-3, 1e-5, 500, 0.9995
SCHRITTE, MIN_SCHRITTE, MAX_SCHRITTE, MAX_STUNDEN = 40_000, 6_000, 120_000, 9.0
MEHRFACH = 10  # so oft darf ein Ausschnitt im Mittel höchstens verwendet werden
LOG = None


def sage(t: str = "") -> None:
    print(t, flush=True)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%d.%m. %H:%M:%S  ") + t + "\n")


def zahl(x: float, n: int = 0) -> str:
    return f"{x:,.{n}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def dauer(s: float) -> str:
    m = max(1, round(s / 60))
    if m == 1:
        return "1 Minute"
    return f"{m} Minuten" if m < 90 else f"{m // 60} Stunden {m % 60:02d} Minuten"


def ram_gb() -> float:
    if os.name == "nt":
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [("n", ctypes.c_ulong), ("last", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in "abcdefg"]
        m = M(n=ctypes.sizeof(M))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.a / 2 ** 30
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30


def wach_bleiben() -> None:
    """Verhindert den Ruhezustand, solange das Programm läuft. Der Bildschirm darf ausgehen."""
    try:
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.SetThreadExecutionState(ctypes.c_uint(0x80000000 | 0x00000001))
            # Ein Klick ins Fenster würde das Programm sonst anhalten („Markieren“)
            k.GetStdHandle.restype = ctypes.c_void_p
            h, m = ctypes.c_void_p(k.GetStdHandle(-10)), ctypes.c_ulong()
            if k.GetConsoleMode(h, ctypes.byref(m)):
                k.SetConsoleMode(h, ctypes.c_ulong((m.value & ~0x0040) | 0x0080))
        elif sys.platform == "darwin":
            import subprocess
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    except Exception as e:
        sage(f"Hinweis: Ruhezustand ließ sich nicht sperren ({e}).")


def geraet(wunsch: str = ""):
    import torch
    if wunsch:
        return torch.device(wunsch)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def geraetename(dev) -> str:
    import torch
    if dev.type == "cuda":
        return torch.cuda.get_device_name(0)
    if dev.type == "mps":
        try:
            import subprocess
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() + " (Grafikeinheit)"
        except OSError:
            return "Apple-Grafikeinheit"
    return "Prozessor (keine Grafikkarte gefunden)"


def rechenart(dev):
    """Halbe Genauigkeit nur dort, wo sie erprobt und ohne Skalierung stabil ist."""
    import contextlib
    import torch
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext


def selbsttest(dev) -> dict:
    """Vergleicht Bildrechner und Netz auf diesem Gerät mit gespeicherten Werten beziehungsweise mit dem Prozessor."""
    import torch
    import bilder
    import netz
    P = np.load(os.path.join(HIER, "pruefbild.npz"))
    b = {k: np.stack(x) for (k, _, _), x in zip(bilder.TEILE, zip(*bilder.ausschnitte(int(P["seed"]))))}
    grau = float(np.abs(b["im"].astype(float) - P["im"]).mean())
    klassen = float((b["cls"] == P["cls"]).mean())
    punkte = float(max(np.abs(b["tips"] - P["tips"]).max(), np.abs(b["X"] - P["X"]).max()))
    if grau > 1.5 or klassen < .995 or punkte > .05:
        raise RuntimeError(f"Selbsttest Bildrechner: Abweichung zu groß (Helligkeit {grau:.2f}, Klassen {klassen:.4f}, Punkte {punkte:.3f}).")
    torch.manual_seed(1)
    n = netz.Netz()
    with torch.no_grad():
        for m in n.modules():
            if isinstance(m, netz.Block):
                m.g.fill_(.3)
    werte = []
    for d in ("cpu", dev):
        n = n.to(d)
        n.zero_grad(set_to_none=True)
        T = netz.auf_geraet(b, d)
        H, V = netz.ziele(T["inst"], T["tips"], T["X"])
        o = n(T["im"])
        l, _ = netz.verlust(o, T["cls"], H, V)
        l.backward()
        werte.append((o.detach().cpu(), float(l.detach()), torch.cat([p.grad.detach().cpu().flatten() for p in n.parameters()])))
    (o1, l1, g1), (o2, l2, g2) = werte
    ab, gr = float((o1 - o2).abs().max() / o1.abs().max()), float((g1 - g2).norm() / g1.norm())
    if not (ab < .01 and abs(l1 - l2) < .01 * l1 and gr < .02):
        raise RuntimeError(f"Selbsttest Netz: {dev} rechnet anders als der Prozessor (Ausgabe {ab:.4f}, Verlust {l1:.4f}/{l2:.4f}, Lernrichtung {gr:.4f}).")
    return dict(helligkeit=grau, klassen=klassen, punkte=punkte, ausgabe=ab, lernrichtung=gr)


def pruefsatz(n_szenen: int, prozesse: int) -> dict:
    """Feste Prüfbilder aus Szenen, die im Training nicht vorkommen, ohne Zusatz dunkler Pfeile."""
    import bilder
    ziel = os.path.join(ARBEIT, f"pruefsatz-{n_szenen}.npz")
    if os.path.exists(ziel):
        with np.load(ziel) as z:
            return {k: z[k] for k in z.files}
    r = bilder.Ringspeicher(n_szenen * bilder.JE_SZENE, prozesse, bilder.START_PRUEFUNG, 0.0)
    try:
        while r.gefuellt < r.groesse:
            if r.fehler:
                raise RuntimeError(r.fehler)
            time.sleep(.2)
        with r.sperre:
            D = {k: v.copy() for k, v in r.D.items()}
    finally:
        r.schliessen()
    np.savez(ziel + ".neu.npz", **D)
    os.replace(ziel + ".neu.npz", ziel)
    return D


def pruefe(n, D: dict, dev, art) -> dict:
    import torch
    import netz
    n.eval()
    g = d = f = 0
    v = []
    with torch.no_grad():
        for i in range(0, len(D["im"]), STAPEL):
            T = netz.auf_geraet({k: x[i:i + STAPEL] for k, x in D.items()}, dev)
            H, V = netz.ziele(T["inst"], T["tips"], T["X"])
            with art():
                o = n(T["im"])
            l, _ = netz.verlust(o, T["cls"], H, V)
            v.append(float(l) * len(T["im"]))
            a, b, c = netz.spitzen(o, T["tips"])
            g, d, f = g + a, d + b, f + c
    n.train()
    return dict(verlust=sum(v) / len(D["im"]), gefunden=g, vorhanden=d, falsch=f, bilder=len(D["im"]))


def frage_stunden(vorschlag: str, sekunden: int = 60) -> float | None:
    sage(vorschlag)
    if not sys.stdin or not sys.stdin.isatty():
        return None
    antwort = []

    def lesen():
        try:
            antwort.append(input("Eingabetaste = so starten. Oder eine Zahl eingeben, wie viele Stunden es höchstens dauern darf: "))
        except (EOFError, OSError):
            antwort.append("")
    t = threading.Thread(target=lesen, daemon=True)
    t.start()
    t.join(sekunden)
    if not antwort:
        sage("\nKeine Eingabe, es geht mit dem Vorschlag los.")
        return None
    try:
        h = float(antwort[0].strip().lower().replace("stunden", "").replace("h", "").replace(",", "."))
        return h if .1 <= h <= 72 else None
    except ValueError:
        return None


class Rueckweg:
    """Merkt sich nach jeder guten Prüfung den Stand. Kippt das Lernen, geht es dort mit halber Lernrate weiter."""

    def __init__(self, n, glatt, opt, faktor: float = 1.0):
        self.teile, self.faktor, self.beste, self.stand, self.zahl = (n, glatt, opt), faktor, (math.inf, math.inf), None, 0

    def merken(self, *verlust: float) -> None:
        import copy
        self.beste = tuple(min(a, b) for a, b in zip(self.beste, verlust))
        self.stand = [copy.deepcopy(t.state_dict()) for t in self.teile]

    def schlecht(self, *verlust: float) -> bool:
        """Verglichen werden Prüfung und Training: Das geglättete Netz merkt ein Kippen erst später."""
        return self.stand is not None and any(not v < 1.5 * b for v, b in zip(verlust, self.beste))

    def zurueck(self) -> bool:
        self.zahl += 1
        if self.stand is None or self.zahl > 6:
            return False
        import copy
        for t, z in zip(self.teile, self.stand):
            t.load_state_dict(copy.deepcopy(z))
        self.faktor *= .5
        sage(f"   Das Lernen ist gekippt. Es geht mit dem letzten guten Stand und kleinerer Lernrate weiter (Faktor {zahl(self.faktor, 3)}).")
        return True


def lernrate(s: int, gesamt: int) -> float:
    if s < ANLAUF:
        return LR * (s + 1) / ANLAUF
    q = min(1.0, (s - ANLAUF) / max(1, gesamt - ANLAUF))
    return LR_ENDE + (LR - LR_ENDE) * .5 * (1 + math.cos(math.pi * q))


def sichern(pfad: str, stand: dict) -> None:
    import torch
    torch.save(stand, pfad + ".neu")
    torch.load(pfad + ".neu", map_location="cpu", weights_only=True)  # erst ersetzen, wenn die neue Datei nachweislich lesbar ist
    for i in range(20):  # ein Virenschutz kann die Datei kurz festhalten
        try:
            if os.path.exists(pfad):
                os.replace(pfad, pfad + ".alt")
            os.replace(pfad + ".neu", pfad)
            return
        except PermissionError:
            time.sleep(.5)
    raise RuntimeError("Der Zwischenstand ließ sich nicht speichern (Datei ist gesperrt).")


def laden(pfad: str):
    import torch
    da = [p for p in (pfad, pfad + ".alt") if os.path.exists(p)]
    for p in da:
        try:
            return torch.load(p, map_location="cpu", weights_only=True)
        except Exception as e:
            sage(f"Zwischenstand {os.path.basename(p)} ist nicht lesbar ({type(e).__name__}).")
    if da:  # nie stillschweigend von vorn anfangen und den alten Stand überschreiben
        raise RuntimeError("Der gespeicherte Zwischenstand lässt sich nicht lesen. Es wurde nichts überschrieben.")
    return None


def ergebnis(gewichte: dict, protokoll: dict, fertig: bool) -> str:
    ziel = os.path.join(PAKET, "ergebnis.zip" if fertig else "ergebnis-zwischenstand.zip")
    w = os.path.join(ARBEIT, "gewichte.npz")
    np.savez(w, **{k: v.detach().cpu().float().numpy() for k, v in gewichte.items()})
    with zipfile.ZipFile(ziel + ".neu", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(w, "gewichte.npz")
        z.writestr("protokoll.json", json.dumps(protokoll, indent=1, ensure_ascii=False))
        if LOG and os.path.exists(LOG):
            z.write(LOG, "verlauf.txt")
    os.replace(ziel + ".neu", ziel)
    return ziel


def zeigen(pfad: str) -> None:
    import subprocess
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", pfad])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", pfad])
    except OSError:
        pass


def main() -> int:
    global LOG
    p = argparse.ArgumentParser()
    p.add_argument("--stunden", type=float, help="höchstens so viele Stunden rechnen")
    p.add_argument("--schritte", type=int, help="feste Schrittzahl")
    p.add_argument("--selbsttest", action="store_true", help="nur prüfen, nicht trainieren")
    p.add_argument("--geraet", default="", help="cuda, mps oder cpu erzwingen")
    p.add_argument("--prozesse", type=int, default=0)
    p.add_argument("--stapel", type=int, default=STAPEL)
    p.add_argument("--speicher", type=int, default=0, help="Ausschnitte im Arbeitsspeicher")
    p.add_argument("--probe", type=float, default=60, help="Dauer der Geschwindigkeitsmessung in Sekunden")
    p.add_argument("--pruefszenen", type=int, default=256)
    p.add_argument("--pruefalle", type=int, default=1000)
    a = p.parse_args()
    import signal

    def abbruch(*_):
        for x in ("SIGINT", "SIGTERM", "SIGHUP"):  # ein zweites Strg+C darf das Sichern nicht stören
            if hasattr(signal, x):
                signal.signal(getattr(signal, x), signal.SIG_IGN)
        raise KeyboardInterrupt
    for x in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, x):
            signal.signal(getattr(signal, x), abbruch)
    os.makedirs(ARBEIT, exist_ok=True)
    LOG = os.path.join(ARBEIT, "verlauf.txt")
    sage()
    sage("Dartpult PhysicsVision – Training")
    import torch
    import bilder
    import netz
    import renderer
    renderer.uebersetzen()
    dev = geraet(a.geraet)
    art = rechenart(dev)
    kerne = os.cpu_count() or 2
    proz = a.prozesse or max(1, min(24, kerne - 2))
    ram = ram_gb()
    sage(f"Gerät: {geraetename(dev)}, {kerne} Prozessorkerne, {zahl(ram)} GB Arbeitsspeicher, PyTorch {torch.__version__}")
    if dev.type == "cpu":
        sage("ACHTUNG: Es wurde keine nutzbare Grafikkarte gefunden. So dauert das Training viele Tage. Bitte die Datei arbeit/verlauf.txt an Claude schicken.")
    t = time.time()
    test = selbsttest(dev)
    sage(f"Selbsttest bestanden ({zahl(time.time() - t, 0)} s).")
    if a.selbsttest:
        return 0
    wach_bleiben()
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    pfad = os.path.join(ARBEIT, "zwischenstand.pt")
    st = laden(pfad)
    if st and st.get("fassung") != FASSUNG:
        raise RuntimeError("Der Zwischenstand gehört zu einer anderen Fassung. Bitte den Ordner arbeit löschen und neu starten.")
    if st and st["schritt"] >= (st["gesamt"] or 1e9):
        sage("Dieses Training ist bereits abgeschlossen. Das Ergebnis liegt in ergebnis.zip.")
        zeigen(os.path.join(PAKET, "ergebnis.zip"))
        return 0
    torch.manual_seed(20261229)
    n = netz.Netz().to(dev)
    glatt = netz.Netz().to(dev)
    glatt.load_state_dict(n.state_dict())
    gross = [q for q in n.parameters() if q.ndim > 1]
    klein = [q for q in n.parameters() if q.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=gross, weight_decay=1e-4), dict(params=klein, weight_decay=0.0)], lr=LR)
    s, gesamt, saat, verlauf, gerechnet, bisher, starts = 0, 0, bilder.START_TRAINING, [], 0.0, 0, 1
    if st:
        n.load_state_dict(st["netz"])
        glatt.load_state_dict(st["glatt"])
        opt.load_state_dict(st["opt"])
        s, gesamt, saat, verlauf, gerechnet, bisher, starts = st["schritt"], st["gesamt"], st["saat"] + 1, st["verlauf"], st["sekunden"], st["ausschnitte"], st["starts"] + 1
        sage(f"Es geht weiter bei Schritt {zahl(s)}" + (f" von {zahl(gesamt)}." if gesamt else "."))
    rueck = Rueckweg(n, glatt, opt, st.get("faktor", 1.0) if st else 1.0)
    rng = np.random.default_rng([20261229, s, starts])
    sage("Prüfbilder werden berechnet …")
    pruef = pruefsatz(a.pruefszenen, proz)
    groesse = a.speicher or (20_000 if ram > 14 else 8_000)
    ring = bilder.Ringspeicher(groesse, proz, saat)
    beginn, letzte_sicherung, vorlauf = time.time(), time.time(), min(2_000, groesse // 2)
    protokoll = lambda fertig: dict(fassung=FASSUNG, fertig=fertig, schritt=s, gesamt=gesamt, stapel=a.stapel, lernrate=[LR, LR_ENDE, ANLAUF], dunkel=bilder.DUNKEL, ausschnitte=bisher + ring.erzeugt, stunden=round((gerechnet + time.time() - beginn) / 3600, 3),
                                    starts=starts, lernfaktor=rueck.faktor, saat=[bilder.START_TRAINING, ring.hoechster], geraet=geraetename(dev), system=platform.system() + " " + platform.release(), torch=str(torch.__version__), numpy=np.__version__, prozesse=proz, selbsttest=test, verlauf=verlauf)

    def stand_sichern():
        sichern(pfad, dict(fassung=FASSUNG, netz=n.state_dict(), glatt=glatt.state_dict(), opt=opt.state_dict(), schritt=s, gesamt=gesamt, saat=int(ring.hoechster) + proz, verlauf=verlauf, sekunden=gerechnet + time.time() - beginn, ausschnitte=bisher + ring.erzeugt, starts=starts, faktor=rueck.faktor))

    schlecht = 0

    def schritt():
        nonlocal s, schlecht
        T = netz.wenden(netz.auf_geraet(ring.stapel(rng, a.stapel), dev), rng)
        H, V = netz.ziele(T["inst"], T["tips"], T["X"])
        lr = lernrate(s, gesamt or SCHRITTE) * rueck.faktor
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with art():
            o = n(T["im"])
        l, teile = netz.verlust(o, T["cls"], H, V)
        l.backward()
        norm = torch.nn.utils.clip_grad_norm_(n.parameters(), 1.0)
        if not math.isfinite(float(norm)):  # wartet zugleich auf die Grafikkarte
            schlecht += 1
            if schlecht > 20:
                if not rueck.zurueck():
                    raise RuntimeError("Das Training ist instabil geworden.")
                schlecht = 0
            return None
        schlecht = 0
        opt.step()
        s += 1
        d = min(GLAETTUNG, (1 + s) / (10 + s))
        with torch.no_grad():
            torch._foreach_lerp_(list(glatt.parameters()), list(n.parameters()), 1 - d)
        return torch.cat([l.detach()[None], teile])

    unterbrochen = False
    try:
        sage("Die ersten Trainingsbilder werden berechnet …")
        while ring.gefuellt < vorlauf:
            if ring.fehler:
                raise RuntimeError(ring.fehler)
            time.sleep(.2)
        if not gesamt:
            sage("Geschwindigkeit wird gemessen, das dauert etwa zwei Minuten …")
            for _ in range(10):
                schritt()
            t0, s0, e0 = time.time(), s, ring.erzeugt
            while time.time() - t0 < a.probe and s - s0 < ANLAUF:
                schritt()
            je = (time.time() - t0) / max(1, s - s0)
            rate = max(.1, (ring.erzeugt - e0) / (time.time() - t0))
            je_ges = max(je, a.stapel / (MEHRFACH * rate)) * 1.04
            sage(f"Gemessen: {zahl(1 / je, 1)} Lernschritte und {zahl(rate)} neue Bilder je Sekunde.")
            gesamt = SCHRITTE
            if gesamt * je_ges > MAX_STUNDEN * 3600:
                gesamt = int(MAX_STUNDEN * 3600 / je_ges)
            gesamt = max(MIN_SCHRITTE, gesamt)
            if a.schritte:
                gesamt = a.schritte
            else:
                h = a.stunden or frage_stunden(f"Vorschlag: {zahl(gesamt)} Schritte, das dauert etwa {dauer(gesamt * je_ges)}." + (" Auf dem MacBook Air kann es länger dauern, wenn es warm wird." if dev.type == "mps" else ""))
                if h:
                    gesamt = int(np.clip(h * 3600 / je_ges, MIN_SCHRITTE, MAX_SCHRITTE))
                    if gesamt * je_ges > h * 3600 * 1.05:
                        sage(f"In dieser Zeit reicht es nicht für ein brauchbares Ergebnis. Das Mindeste sind {zahl(gesamt)} Schritte, etwa {dauer(gesamt * je_ges)}.")
            sage(f"Los geht es: {zahl(gesamt)} Schritte. Unterbrechen mit Strg+C, später einfach neu starten.")
        summe, anz, takt, zeit0, schritt0 = None, 0, time.time(), time.time(), s
        while s < gesamt:
            while s * a.stapel > MEHRFACH * (bisher + ring.erzeugt) and not ring.fehler:
                time.sleep(.02)
            w = schritt()
            if w is not None:
                summe, anz = w if summe is None else summe + w, anz + 1
            if time.time() - takt > 30 and anz:
                m = (summe / anz).tolist()
                rest = (gesamt - s) * (time.time() - zeit0) / max(1, s - schritt0)
                sage(f"Schritt {zahl(s)} von {zahl(gesamt)} ({zahl(100 * s / gesamt)} %), noch etwa {dauer(rest)}. Fehlermaß {zahl(m[0], 3)}")
                takt = time.time()
                if s - schritt0 > 4000:
                    zeit0, schritt0 = time.time() - (time.time() - zeit0) / 2, s - (s - schritt0) // 2
            if s % a.pruefalle == 0 or s == gesamt:
                m = (summe / anz).tolist() if anz else [math.inf] * 4
                r = pruefe(glatt, pruef, dev, art)
                if rueck.schlecht(r["verlust"], m[0]):
                    if not rueck.zurueck():
                        raise RuntimeError("Das Training ist instabil geworden.")
                    r = pruefe(glatt, pruef, dev, art)
                else:
                    rueck.merken(r["verlust"], m[0])
                verlauf.append(dict(schritt=s, stunden=round((gerechnet + time.time() - beginn) / 3600, 3), training=[round(x, 4) for x in m], ausschnitte=bisher + ring.erzeugt, **r))
                sage(f"   Prüfung an unbekannten Computerbildern: {r['gefunden']} von {r['vorhanden']} Spitzen gefunden ({zahl(100 * r['gefunden'] / max(1, r['vorhanden']))} %), {r['falsch']} falsche in {r['bilder']} Ausschnitten")
                summe, anz = None, 0
            if time.time() - letzte_sicherung > 300 and schlecht == 0:
                stand_sichern()
                letzte_sicherung = time.time()
    except KeyboardInterrupt:
        unterbrochen = True
        sage("\nWird gesichert …")
    try:
        if s:
            stand_sichern()
        z = ergebnis(glatt.state_dict(), protokoll(not unterbrochen), not unterbrochen)
        if unterbrochen:
            sage(f"\nUnterbrochen und gesichert bei Schritt {zahl(s)}. Zum Weitermachen dieselbe Startdatei noch einmal starten.")
        else:
            sage(f"\nFERTIG nach {dauer(gerechnet + time.time() - beginn)}. Bitte diese Datei an Claude schicken: {os.path.basename(z)}")
            zeigen(z)
    finally:
        ring.schliessen()
    return 130 if unterbrochen else 0


if __name__ == "__main__":
    try:
        code = main()
    except KeyboardInterrupt:
        code = 130
    except Exception as e:
        import traceback
        sage(f"\nFEHLER: {e}")
        if LOG:
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(traceback.format_exc())
        sage("Bitte die Datei arbeit/verlauf.txt an Claude schicken.")
        code = 1
    try:
        import multiprocessing.util
        multiprocessing.util._exit_function()  # räumt Hilfsprozesse und Warteschlangen ordentlich ab
    except Exception:
        pass
    sys.stdout.flush()
    os._exit(code)  # Hilfsprozesse und wartende Eingabe halten das Programm sonst offen
