# PhysicsVision – Forschungsprototyp

Isolierter Vergleich von Verfahren, die aus **einem** Einzelbild den Kontaktpunkt eines Darts und sein Feld bestimmen.
Kein Produktcode, keine Verbindung zu Dartpult. Der Bestand wurde nur gelesen (Stand `cc11532`) und in Python nachgebaut.

**Beweiskraft:** Alle Bilder sind synthetisch. Die Ergebnisse vergleichen Verfahren unter gleichen Bedingungen.
Sie sagen nichts darüber, wie genau die App auf einem echten Brett zählt.

## Ergebnis in Kürze

Testsatz mit 1.500 Bildern und 3.354 Darts, einmal ausgewertet:

| Verfahren | Ortsfehler (Median) | Selbst gezählt | Davon falsch | Obere 95-%-Grenze |
| --- | --- | --- | --- | --- |
| Bestand, 640×640, heutige Regel | 1,66 mm | 48,4 % | 125 von 1.684 | 8,56 % |
| Bestand, nativ, heutige Regel | 1,02 mm | 68,7 % | 156 von 2.411 | 7,36 % |
| V1 Ringmetrik | 0,48 mm | 47,9 % | 4 von 1.611 | 0,57 % |
| K Kombination | 0,50 mm | 46,7 % | 3 von 1.568 | 0,49 % |

Bestätigt: H1, H2, H4, H7. Widerlegt: H3, H5, H8, H9. Verfehlt: H6 (Abdeckung), H10. Entscheidung nach Plan: überarbeiten.

## Inhalt

| Datei | Zweck |
| --- | --- |
| `HYPOTHESEN.md` | Hypothesen und Kriterien, vor dem ersten Code festgeschrieben, mit allen Abweichungen |
| `src/pfade.py` | Speicherorte |
| `src/render.c`, `src/scene.py` | Bildgenerator mit exakter Wahrheit: Lochkamera, erhabene Drähte, 3D-Darts, Schatten |
| `src/data.py`, `src/net.py`, `src/train.py` | Trainingsausschnitte und kleines eigenes Netz (Zufallsstart, 186.810 Parameter) |
| `src/geometry.py` | Bestand (4 Punkte) und Ringmetrik mit Zwei-Ebenen-Modell und Kovarianz |
| `src/methods.py` | Messstufe: Rohmessungen aller Verfahren aus einem Bild |
| `src/decide.py` | Unsicherheit, Feldwahrscheinlichkeit, Kontaktprior, Schwellen |
| `src/run_extract.py`, `src/auswerten.py` | Lauf über alle Sätze und Auswertung der Hypothesen |
| `src/kurven.py` | Fehler gegen Abdeckung |
| `src/explorativ.py` bis `explorativ4.py` | Ursachenanalysen, nicht vorab festgelegt |
| `src/mc_bestand.py`, `mc_achse.py`, `mc_sichtbarkeit.py` | Monte-Carlo-Rechnungen ohne Bilder |
| `src/pruefe_bestand.py` | stellt Einheitenfehler, Exportfehler und Spitzenabstand des Bestands nach |
| `src/export_coreml.py` | Machbarkeitsprobe der Core-ML-Umwandlung |
| `src/bild.py`, `src/scheinpunkte.py` | Abbildungen der Studie |
| `tests/` | prüft die geometrischen Gleichungen gegen den Bildgenerator |
| `ergebnisse/` | Zahlen der Studie als JSON |
| `netze/` | die beiden trainierten Netze |
| `blender/` | Blender-Generator V4.6 mit Abnahmeprüfung, siehe `blender/README.md` |

## Ausführen

Voraussetzungen: Python 3.11 oder neuer, ein C-Compiler, dazu `numpy scipy opencv-python-headless pillow jax optax coremltools`.
Zwischenstände landen in `daten/` oder in dem Ordner, den die Umgebungsvariable `PV_DATA` nennt. Alle Skripte aus `src/` starten.

Schneller Einstieg mit den mitgelieferten Netzen:

```
cd src
cc -O3 -march=native -ffast-math -shared -fPIC render.c -o librender.so -lm
python3 -m unittest discover -s ../tests -v
python3 run_extract.py dev 0 1            # Entwicklungssatz messen, rund 10 Minuten
python3 bild.py 721799 beispiel.jpg 0.9306
```

Vollständige Auswertung:

```
for s in dev kal test v_brett v_licht v_optik; do python3 run_extract.py $s 0 1; done
python3 auswerten.py
python3 kurven.py; python3 explorativ.py; python3 explorativ2.py; python3 explorativ3.py; python3 explorativ4.py
```

Netze neu trainieren:

```
python3 data.py
python3 train.py hr 3800; python3 train.py lr 3800
python3 data.py nach
python3 train.py hr 1600 nach; python3 train.py lr 1600 nach
mv ../daten/hr_neu.pkl ../daten/hr.pkl; mv ../daten/lr_neu.pkl ../daten/lr.pkl
```

Training und Auswertung zusammen dauern auf zwei Prozessorkernen rund drei Stunden.

## Rechte

Alle Bilder, Label und Gewichte sind in diesem Projekt erzeugt. Fremde Datensätze, Gewichte oder Dart-Projekte wurden nicht verwendet.
Vor jeder Veröffentlichung zuerst entscheiden, ob ein Schutzrecht angemeldet werden soll. Eine Veröffentlichung kann das ausschließen.
