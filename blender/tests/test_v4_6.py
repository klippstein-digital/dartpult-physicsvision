#!/usr/bin/env python3
"""Tests für den Generator V4.6 und die Abnahmeprüfung. Baut echte Szenen in Blender, rendert aber nichts.

    blender -b --python blender/tests/test_v4_6.py
    python3 blender/tests/test_v4_6.py            (mit dem Paket bpy 5.3.1)
"""
import copy, glob, importlib.util, json, os, shutil, sys, tempfile, unittest
import bpy

HERE = os.path.dirname(os.path.abspath(__file__)); BLENDER = os.path.dirname(HERE)


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(BLENDER, name + ".py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


generator, pruefung = load("dart_generator_v4_6"), load("pruefe_szenen")


def generate(out, *options):
    saved = sys.argv; sys.argv = ["generator", "--", "--out", out, "--no-render", *map(str, options)]
    try: generator.run()
    finally: sys.argv = saved
    return [json.load(open(p, encoding="utf8")) for p in sorted(glob.glob(os.path.join(out, "image_????.json")))]


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(); cls.folder = os.path.join(cls.root, "szenen"); cls.scenes = generate(cls.folder, "--count", 12)
        cls.curves = len(bpy.data.curves)

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.root)

    def test_generator_zwoelfSzenen_bestehenAbnahme(self):
        r = pruefung.check_folder(self.folder)
        self.assertEqual({k: v for k, v in r["fehler"].items() if v}, {})
        self.assertGreater(r["zahlen"]["darts"], 12)

    def test_generator_jedeZehnteSzene_hatKeineDarts(self):
        self.assertEqual([s["seed"] for s in self.scenes if not s["darts"]], [20261230])
        self.assertEqual([s["seed"] for s in self.scenes if s["empty"]], [20261230])

    def test_generator_nachZwoelfSzenen_keineResteImSpeicher(self):
        self.assertLess(self.curves, 60)          # V4.5: rund 6.000 je Szene

    def test_generator_neustartMittendrin_gleicheSzene(self):
        out = os.path.join(self.root, "ab_fuenf"); again = generate(out, "--start", 5, "--count", 1)
        self.assertEqual(os.path.basename(glob.glob(os.path.join(out, "image_????.json"))[0]), "image_0005.json")
        self.assertEqual(again[0]["darts"], self.scenes[5]["darts"])
        self.assertEqual(again[0]["camera"], self.scenes[5]["camera"])

    def test_generator_trainingUndKontrolle_eigeneStartwerte(self):
        a = generate(os.path.join(self.root, "t"), "--split", "train", "--count", 1, "--no-ply")[0]
        b = generate(os.path.join(self.root, "k"), "--split", "control", "--count", 1, "--no-ply")[0]
        self.assertEqual((a["split"], b["split"]), ("train", "control"))
        self.assertGreaterEqual(b["seed"] - a["seed"], generator.SPLIT_SIZE)
        self.assertNotEqual(a["geometry_parameters_sha256"], b["geometry_parameters_sha256"])

    def test_generator_splitMitEigenemStartwert_wirdAbgelehnt(self):
        with self.assertRaises(SystemExit): generate(os.path.join(self.root, "x"), "--split", "train", "--seed", 1)


class PruefungTests(unittest.TestCase):
    """Jede Prüfung muss den Fehler finden, für den es sie gibt."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(); cls.good = os.path.join(cls.root, "gut")
        generate(cls.good, "--count", 3)

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.root)

    def broken(self, change):
        folder = tempfile.mkdtemp(dir=self.root); shutil.copytree(self.good, folder, dirs_exist_ok=True); path = os.path.join(folder, "image_0000.json")
        s = json.load(open(path, encoding="utf8")); change(s); json.dump(s, open(path, "w", encoding="utf8"))
        return {k for k, v in pruefung.check_folder(folder)["fehler"].items() if v}

    def test_pruefung_unveraenderteSzenen_findetNichts(self): self.assertEqual(self.broken(lambda s: None), set())

    def test_pruefung_falschesFeld_wirdGefunden(self): self.assertEqual(self.broken(lambda s: s["darts"][0].update(field="T20")), {"felder"})

    def test_pruefung_verschobenerFusspunkt_wirdGefunden(self):
        def change(s): s["darts"][0]["foot_pixel"][0] += 1
        self.assertEqual(self.broken(change), {"pixel"})

    def test_pruefung_falscheSichtbarkeit_wirdGefunden(self): self.assertEqual(self.broken(lambda s: s["darts"][0].update(visibility="partial")), {"sichtbarkeit"})

    def test_pruefung_verdrehtesBrett_wirdGefunden(self):
        def change(s):
            j = s["double_outer_wire_junctions_px"]; j["5/20"], j["1/18"] = j["1/18"], j["5/20"]
        self.assertEqual(self.broken(change), {"ausrichtung"})

    def test_pruefung_fehlenderDart_wirdGefunden(self): self.assertEqual(self.broken(lambda s: s["darts"].clear()), {"ohne_dart"})


if __name__ == "__main__":
    result = unittest.main(argv=["test_v4_6"], exit=False, verbosity=2).result
    sys.stdout.flush(); sys.stderr.flush(); sys.exit(0 if result.wasSuccessful() else 1)
