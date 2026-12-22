# PhysicsVision – Forschungsprototyp

Isolierter Vergleich von Verfahren, die aus **einem** Einzelbild den Kontaktpunkt eines Darts und sein Feld bestimmen.
Kein Produktcode, keine Verbindung zu Dartpult. Der Bestand wurde nur gelesen (Stand `cc11532`) und in Python nachgebaut.

**Beweiskraft:** Alle Bilder sind synthetisch. Die Ergebnisse vergleichen Verfahren unter gleichen Bedingungen.
Sie sagen nichts darüber, wie genau die App auf einem echten Brett zählt.

## Inhalt

| Datei | Zweck |
| --- | --- |
| `HYPOTHESEN.md` | Hypothesen und Kriterien, vor dem ersten Code festgeschrieben, mit allen Abweichungen |
| `src/render.c`, `src/scene.py` | Bildgenerator mit exakter Wahrheit: Lochkamera, erhabene Drähte, 3D-Darts, Schatten |
| `src/data.py`, `src/net.py`, `src/train.py` | Trainingsausschnitte und kleines eigenes Netz (Zufallsstart, 187.000 Parameter) |
| `src/geometry.py` | Bestand (4 Punkte) und Ringmetrik mit Zwei-Ebenen-Modell und Kovarianz |
| `src/methods.py` | Messstufe: Rohmessungen aller Verfahren aus einem Bild |
| `src/decide.py` | Unsicherheit, Feldwahrscheinlichkeit, Kontaktprior, Schwellen |
| `src/run_extract.py`, `src/auswerten.py` | Lauf über alle Sätze und Auswertung der Hypothesen |
| `src/mc_bestand.py`, `src/mc_achse.py` | Monte-Carlo-Rechnungen ohne Bilder |
| `src/export_coreml.py` | Machbarkeitsprobe der Core-ML-Umwandlung |
| `tests/` | prüft die Gleichungen der Studie gegen den Bildgenerator |
| `ergebnisse/` | Zahlen der Studie als JSON |
| `netze/` | die beiden trainierten Netze |

## Ausführen

Voraussetzungen: Python 3.11 oder neuer, `gcc`, dazu `numpy scipy opencv-python-headless jax optax coremltools`.
Zwischenstände liegen in `/home/claude/pv_data`. Den Pfad bei Bedarf in den Skripten anpassen.

```
cd src
gcc -O3 -march=native -ffast-math -shared -fPIC render.c -o librender.so -lm
python3 -m unittest discover -s ../tests -v

python3 data.py                       # Trainingsausschnitte
python3 train.py hr 3800              # Netz in nativer Auflösung
python3 train.py lr 3800              # Netz für 640×640 wie im Bestand
python3 data.py nach                  # Nachtraining, danach *_neu.pkl übernehmen
python3 train.py hr 1600 nach
python3 train.py lr 1600 nach

for s in dev kal test v_brett v_licht v_optik; do python3 run_extract.py $s 0 1; done
python3 auswerten.py
```

Der vollständige Lauf dauert auf zwei Prozessorkernen mehrere Stunden. Die Gleichungstests brauchen wenige Sekunden.

## Rechte

Alle Bilder, Label und Gewichte sind in diesem Projekt erzeugt. Fremde Datensätze, Gewichte oder Dart-Projekte wurden nicht verwendet.
Vor jeder Veröffentlichung zuerst entscheiden, ob ein Schutzrecht angemeldet werden soll. Eine Veröffentlichung kann das ausschließen.
