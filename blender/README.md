# Blender-Generator

Erzeugt synthetische Dartbilder mit Labels. Alles prozedural, keine fremden Modelle, Fotos oder Texturen.
Läuft in Blender 5.3.1. Die Bilder sind noch nicht für das Training freigegeben: Es fehlt die Kamera-Stufe nach dem Rendern.

| Datei | Zweck |
| --- | --- |
| `dart_generator_v4_6.py` | aktueller Generator |
| `dart_generator_v4_5.py` | Vorgänger, unverändert, nur zum Vergleich |
| `pruefe_szenen.py` | Abnahme, rechnet unabhängig vom Generator an JSON und PLY nach |
| `tests/test_v4_6.py` | 12 Tests, bauen echte Szenen in Blender |

## Abnahme auf dem Mac

Rendert nichts und dauert rund 10 Minuten. Aus dem Ordner des Repos:

```bash
B=/Applications/Blender.app/Contents/MacOS/Blender
"$B" -b --python blender/dart_generator_v4_6.py -- --out daten/abnahme --count 100 --no-render &&
"$B" -b --python blender/pruefe_szenen.py -- daten/abnahme
```

Am Ende muss `ABNAHME BESTANDEN` stehen. Einzelheiten liegen in `daten/abnahme/abnahme.json`.

Tests: `"$B" -b --python blender/tests/test_v4_6.py`

## Bilder erzeugen

```bash
"$B" -b --python blender/dart_generator_v4_6.py -- --out daten/train   --split train   --count 1000 --no-ply
"$B" -b --python blender/dart_generator_v4_6.py -- --out daten/control --split control --count 300  --no-ply
```

| Schalter | Wirkung |
| --- | --- |
| `--split train` / `control` | eigener Bereich von Startwerten, Training und Kontrolle teilen keine Szene |
| `--start 400` | macht bei Bild 400 weiter, die Szenen bleiben dieselben |
| `--empty-every 10` | jede zehnte Szene ohne Dart, 0 schaltet das ab |
| `--no-render` | nur Labels und Geometrie |
| `--no-ply` | ohne Geometriedatei, spart rund 2,8 MB je Bild |
| `--passes` | Tiefen- und Objektbild als EXR, rund 66 MB je Bild |

## Was V4.6 ändert

| Änderung | V4.5 | V4.6 |
| --- | --- | --- |
| Szenenaufbau | wird mit jeder Szene langsamer, auf dem Mac 17 bis 198 Sekunden | rund 3 Sekunden, bleibt gleich |
| Szenen ohne Dart | keine | jede zehnte |
| Sichtbarer Fußpunkt | fehlt | `foot_mm`, `foot_pixel`, `foot_offset_mm` |
| Sichtbarkeit | ein Strahl auf die Mitte der Spitze | `visible`, `partial`, `hidden` aus drei Strahlen auf ihre Oberfläche |
| Spitze im Draht (100 Szenen) | 22 von 199 Darts | 0 von 177 |
| Darts ineinander (100 Szenen) | 17 von 130 Paaren | 0 von 112 |
| Ausrichtung | 9° im Uhrzeigersinn verdreht | 20 mittig oben |
| Startwerte | jeder Lauf beginnt gleich | Bereiche für Training und Kontrolle |

Gemessen mit `pruefe_szenen.py` in Blender 5.3.1 unter Linux. V4.5 fällt bei der Abnahme durch, V4.6 besteht.

### Der Fußpunkt

`contact_*` liegt auf der Achse des Darts und damit im Inneren der Spitze. Auf einem Foto sieht man nur ihre Vorderseite.
`foot_*` ist der Punkt auf der Vorderseite, an dem die Spitze im Brett verschwindet. Er liegt im Bild auf der Mittellinie der Spitze.
Am gerenderten Bild nachgemessen, 3 Darts: höchstens 0,5 Pixel vor dem sichtbaren Ende, der Achspunkt dagegen 2,1 bis 2,5 Pixel.

Regel für echte Fotos: immer diesen sichtbaren Punkt anklicken. Trainiert wird auf `foot_pixel`, die Geometrie rechnet danach den halben Spitzendurchmesser zurück.

### Entfallene Angaben im JSON

`contact_visible_excluding_own_dart`, `contact_visibility_class` und `visibility_evidence` sind durch `visibility` und `visibility_blockers` ersetzt.
Neu sind `split`, `scene_id`, `empty`, `rendered` und `double_outer_wire_junctions_mm`.

## Grenzen

- Flights dürfen andere Darts weiterhin berühren oder durchdringen. Sie werden nicht geprüft.
- Die Darts haben Abstand zu den Drähten. In Wirklichkeit lehnt eine Spitze auch am Draht und steckt dann schräg. Trefferquoten auf V4.6 fallen deshalb günstiger aus als auf V4.5 und sind nicht vergleichbar.
- Die Spitze ist ein Zylinder ohne Verjüngung.
- Brettfarben, Wand und Belichtung sind fest, die Lampen schwanken um 15 %.
- Der Markertest (`dart_marker_render_v3.py`) erwartet mindestens einen Dart je Szene. Eine leere Szene meldet er als Fehler.
