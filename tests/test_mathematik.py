"""Prüft die Gleichungen der Studie numerisch gegen den Bildgenerator. Aufruf: python3 -m unittest tests.test_mathematik -v"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import geometry as G
import methods as M
import scene as S


def pose(sc):
    R = np.array(sc.R[:]).reshape(3, 3)
    t = -R @ np.array(sc.O[:])
    K = np.array([[sc.f, 0, sc.cx], [0, sc.f, sc.cy], [0, 0, 1]])
    return K, R, t


def ideal(seed):
    sc = S.make_scene(seed)
    sc.k1, sc.f, sc.cx, sc.cy = 0.0, 1390.0, 540.0, 960.0
    for i in range(6):
        sc.dr[i] = 0
    for i in range(20):
        sc.dth[i] = 0
    return sc


class Kreisgeometrie(unittest.TestCase):
    def test_eigenwerte_mittelpunkt_fluchtlinie(self):
        for seed in range(50):
            sc = ideal(seed)
            K, R, t = pose(sc)
            H = K @ np.column_stack([R[:, 0], R[:, 1], t])
            C = lambda r: np.linalg.inv(H).T @ np.diag([1, 1, -r * r]) @ np.linalg.inv(H)
            ratio, centre = G.two_conics(C(107) * 3.7, C(170) * -0.2, 107, 170)
            self.assertAlmostEqual(ratio, 170 / 107, places=5)
            np.testing.assert_allclose(centre, S.project(sc, [[0, 0, 0]])[0], atol=1e-3)
            w, V = np.linalg.eig(np.linalg.solve(C(107), C(170)))
            line = np.linalg.inv(H).T @ [0, 0, 1]  # Fluchtlinie der Brettebene
            k = np.argsort(np.abs(np.real(w) - np.median(np.real(w))))[:2]
            for j in k:
                v = np.real(V[:, j]); self.assertLess(abs(v @ line) / np.linalg.norm(v) / np.linalg.norm(line), 1e-6)

    def test_kreise_sind_drehsymmetrisch(self):
        a = 0.7
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        Q = np.diag([1, 1, -170.0**2])
        np.testing.assert_allclose(R.T @ Q @ R, Q, atol=1e-9)

    def test_ellipsenmitte_ist_nicht_das_bull(self):
        d = []
        for seed in range(200):
            sc = ideal(seed)
            a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
            uv = S.project(sc, np.stack([170 * np.sin(a), 170 * np.cos(a), 0 * a], 1))
            A = np.c_[uv[:, 0]**2, uv[:, 0] * uv[:, 1], uv[:, 1]**2, uv] / [1e6, 1e6, 1e6, 1e3, 1e3]
            c = np.linalg.lstsq(A, np.ones(400), rcond=None)[0] / [1e6, 1e6, 1e6, 1e3, 1e3]
            m = np.linalg.solve([[2 * c[0], c[1]], [c[1], 2 * c[2]]], -c[3:])
            d.append(np.linalg.norm(m - S.project(sc, [[0, 0, 0]])[0]))
        print("\n  Ellipsenmitte neben Bull: Median %.1f px, größter Wert %.1f px" % (np.median(d), max(d)))
        self.assertGreater(np.median(d), 3)


class ZweiEbenen(unittest.TestCase):
    def test_faserhomographie(self):
        for seed in range(30):
            sc = ideal(seed)
            K, R, t = pose(sc)
            Hw = K @ np.column_stack([R[:, 0], R[:, 1], t + 1.0 * R[:, 2]])
            q = np.append(G.h_vec(Hw), 0.0)
            P = np.array([[0, 103.0, 0], [-80, 30, 0], [120, -60, 0]])
            np.testing.assert_allclose(G.to_board(q, S.project(sc, P), 1.0), P[:, :2], atol=1e-4)

    def test_versatz_h_mal_tangens(self):
        for seed in range(30):
            sc = ideal(seed)
            K, R, t = pose(sc)
            Hw = K @ np.column_stack([R[:, 0], R[:, 1], t + 1.0 * R[:, 2]])
            q = np.append(G.h_vec(Hw), 0.0)
            c = G.to_board(q, S.project(sc, [[0, 0, 0]]), 0.0)[0]  # Faserpunkt fälschlich in der Drahtebene gelesen
            O = np.array(sc.O[:])
            self.assertAlmostEqual(np.hypot(*c), np.hypot(O[0], O[1]) / O[2], delta=0.01)


class Pfeilachse(unittest.TestCase):
    def test_doppelverhaeltnis(self):
        sc = ideal(3)
        d = sc.d[0]
        s = np.array([0.0, 25.0, 73.0, 150.0])
        P = np.array(d.C[:]) + s[:, None] * np.array(d.a[:])
        uv = S.project(sc, P)
        e = (uv[3] - uv[0]) / np.linalg.norm(uv[3] - uv[0])
        u = (uv - uv[0]) @ e
        cr = lambda x: (x[0] - x[2]) * (x[1] - x[3]) / ((x[1] - x[2]) * (x[0] - x[3]))
        self.assertAlmostEqual(cr(u), cr(s), places=8)

    def test_perspektivische_kruemmung(self):
        D, L, phi, f = 900.0, 140.0, np.radians(45), 1390.0
        p = lambda s: f * s * np.sin(phi) / (D - s * np.cos(phi))  # Pfeil kommt auf die Kamera zu
        bend = abs(p(L / 2) - (p(0) + p(L)) / 2)
        print("\n  Krümmung durch Perspektive: %.1f px, Näherung f L² sin cos / (4 D²) = %.1f px" % (bend, f * L**2 * np.sin(phi) * np.cos(phi) / (4 * D**2)))
        self.assertLess(abs(bend - 4.2), 1.2)

    def test_hoehenfehler_eines_spitzenpunkts(self):
        for seed in range(30):
            sc = ideal(seed)
            K, R, t = pose(sc)
            H = K @ np.column_stack([R[:, 0], R[:, 1], t])
            c = G.apply(np.linalg.inv(H), S.project(sc, [[10.0, 20.0, 5.0]]))[0] - [10, 20]
            O = np.array(sc.O[:])
            v = (O[:2] - [10, 20]) / (O[2] - 5.0)
            np.testing.assert_allclose(c, -5.0 * v, atol=1e-3)


class Bestand(unittest.TestCase):
    def test_kalibrierpruefung_ist_ohne_aussage(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            pts = list(np.array([[300, 500], [800, 520], [820, 1400], [280, 1380]]) + rng.normal(0, 60, (4, 2)))  # absichtlich grob falsch
            self.assertLess(G.swift_reprojection(G.swift_calibration(pts), pts), 1e-6)


if __name__ == "__main__":
    unittest.main()
