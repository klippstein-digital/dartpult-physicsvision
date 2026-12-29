"""Laufende Erzeugung von Trainingsausschnitten: Hilfsprozesse rechnen Bilder, ein Ringspeicher im Arbeitsspeicher hält die neuesten."""
import os
import queue
import threading

import numpy as np

N = 128
TEILE = (("im", (N, N, 3), np.uint8), ("cls", (N, N), np.uint8), ("inst", (N, N), np.uint8), ("tips", (4, 3), np.float32), ("X", (20, 2), np.float32))
JE_SZENE = 4
START_TRAINING, START_PRUEFUNG = 100_000_000, 90_000_000
DUNKEL = 0.35  # Anteil der Szenen mit dunklen Pfeilen: daran scheiterten die bisherigen Netze auf den echten Fotos


def szene(seed: int, dunkel: float):
    import scene2 as S
    sc, r = S.make_scene(seed), np.random.default_rng(seed + 31)
    ist = r.random() < dunkel
    if ist:
        g = lambda a, b: float(np.exp(r.uniform(np.log(a), np.log(b))))
        cb, cs, cp = g(.018, .11), g(.02, .12), g(.04, .3)
        st = r.uniform(.94, 1.06, 3)
        for i in range(sc.nd):
            d = sc.d[i]
            d.cb = S.D3(*(cb * st))
            if r.random() < .6:
                d.cs = S.D3(*(cs * st))
            if r.random() < .5:
                d.cp = S.D3(*(cp * st))
    return sc, ist


def ausschnitte(seed: int, dunkel: float = DUNKEL) -> list:
    """JE_SZENE Ausschnitte einer Zufallsszene. Beschriftet werden nur Bildpunkte, nie Felder."""
    import scene2 as S
    r = np.random.default_rng(seed + 77)
    (sc, ist), cam = szene(seed, dunkel), S.cam_params(seed)
    tr = S.truth(sc)
    a = (np.arange(20) + .5) * np.pi / 10 + np.array(sc.dth[:])
    q = 170 + sc.dr[5]
    X = S.project(sc, np.stack([q * np.sin(a), q * np.cos(a), np.full(20, sc.wire_h)], 1))
    schwarz = [i for i, t in enumerate(tr) if 15.9 < np.hypot(t["x"], t["y"]) and (np.hypot(t["x"], t["y"]) > 170 or (t["field"][0] == "S" and S.ORDER.index(int(t["field"][1:])) % 2 == 0))]
    out = []
    for _ in range(JE_SZENE):
        q = r.random()
        if q < .60 and tr:
            i = schwarz[r.integers(len(schwarz))] if ist and schwarz and r.random() < .6 else r.integers(len(tr))
            t = tr[i]["uv"] + r.uniform(-45, 45, 2)
        elif q < .72 and tr:
            d = sc.d[int(r.integers(sc.nd))]
            t = S.project(sc, np.array(d.C[:]) + r.uniform(.3, 1) * (d.sp + d.Lb + d.Ls + d.Lf) * np.array(d.a[:]))[0] + r.uniform(-25, 25, 2)
        elif q < .84:
            t = X[r.integers(20)] + r.uniform(-40, 40, 2)
        else:
            an, ra = r.uniform(0, 2 * np.pi), 205 * np.sqrt(r.random())
            t = S.project(sc, [[ra * np.sin(an), ra * np.cos(an), 0]])[0]
        x0, y0 = int(np.clip(t[0] - N / 2, 0, S.W - N)), int(np.clip(t[1] - N / 2, 0, S.H - N))
        cls, inst = S.labels(sc, x0, y0, 1, 1, N, N)
        tips = np.full((4, 3), -999, np.float32)
        for j, d in enumerate(tr):
            tips[j, :2], tips[j, 2] = d["uv"] - [x0, y0], d["contact_visible"]
        out.append((S.shoot(sc, cam, x0, y0, N, N), cls, inst, tips, (X - [x0, y0]).astype(np.float32)))
    return out


def _arbeiter(nr: int, anzahl: int, start: int, schlange, ende, dunkel: float):
    import multiprocessing as mp
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Strg+C behandelt nur das Hauptprogramm
    lebt = lambda: mp.parent_process() is None or mp.parent_process().is_alive()
    s = start + nr
    try:
        while not ende.is_set() and lebt():
            teil = [np.stack(x) for x in zip(*ausschnitte(s, dunkel))]
            while not ende.is_set():
                try:
                    schlange.put((s, teil), timeout=2)
                    break
                except queue.Full:
                    if not lebt():
                        return
            s += anzahl
    except Exception as e:  # sonst bliebe das Training ohne Meldung stehen
        import traceback
        schlange.put((None, f"{e}\n{traceback.format_exc()[-1500:]}"))
    finally:
        schlange.cancel_join_thread()


class Ringspeicher:
    def __init__(self, groesse: int, prozesse: int, start: int, dunkel: float = DUNKEL):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.D = {k: np.zeros((groesse, *f), t) for k, f, t in TEILE}
        self.groesse, self.gefuellt, self.pos, self.erzeugt, self.hoechster, self.fehler = groesse, 0, 0, 0, start, None
        self.sperre, self.ende, self.schlange = threading.Lock(), ctx.Event(), ctx.Queue(maxsize=4 * prozesse)
        alt = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
        os.environ.update({k: "1" for k in alt})
        self.P = [ctx.Process(target=_arbeiter, args=(i, prozesse, start, self.schlange, self.ende, dunkel), daemon=True) for i in range(prozesse)]
        for p in self.P:
            p.start()
        for k, v in alt.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
        self.faden = threading.Thread(target=self._holen, daemon=True)
        self.faden.start()

    def _holen(self):
        while not self.ende.is_set():
            try:
                s, teil = self.schlange.get(timeout=1)
            except queue.Empty:
                tot = [p.exitcode for p in self.P if p.exitcode is not None]
                if tot and not self.ende.is_set():
                    self.fehler = f"Ein Hilfsprozess für die Bilder ist beendet (Code {tot[0]})."
                    return
                continue
            except (EOFError, OSError, ValueError):
                return
            if s is None:
                self.fehler = teil
                return
            with self.sperre:
                for j in range(len(teil[0])):
                    for (k, _, _), x in zip(TEILE, teil):
                        self.D[k][self.pos] = x[j]
                    self.pos = (self.pos + 1) % self.groesse
                    self.gefuellt = min(self.gefuellt + 1, self.groesse)
                self.erzeugt += len(teil[0])
                self.hoechster = max(self.hoechster, s)

    def stapel(self, rng, n: int) -> dict:
        if self.fehler:
            raise RuntimeError(self.fehler)
        with self.sperre:
            b = rng.integers(0, self.gefuellt, n)
            return {k: self.D[k][b] for k, _, _ in TEILE}

    def schliessen(self):
        self.ende.set()
        for p in self.P:
            p.join(timeout=5)
        for p in self.P:
            if p.is_alive():
                p.terminate()
