# Bildgenerator V2 und Messung auf echten Fotos (29.12.2026)

Netze nur mit Computerbildern trainiert, gemessen auf den 56 Fotos vom 29.12.2026. Gefunden heißt: Vorschlag mit Pfeilkörper, höchstens 3 mm neben dem markierten Punkt.

| Netz | Echte Fotos im Training | Gefunden, 47 Darts | Falsche je Foto | Synthetisch V2, 431 Kontakte |
| --- | --- | --- | --- | --- |
| Studie (nur Spitzenbild, ohne Echtheitsprüfung) | nein | 1 | 1,4 | nicht gemessen |
| V2, 0,19 Mio. Parameter | nein | 19 | 0,41 | 215 |
| V3, 0,58 Mio. Parameter | nein | 21 | 0,31 | 270 |

**Kriterium verfehlt.** Vorab festgelegt war „teilweise“ ab 24 von 47. V3 liegt bei 21.

- Drahtkreuze: 98 % gefunden, vorher 1 %.
- Von den 21 gefundenen Darts liegen 20 im richtigen Feld. Ortsfehler im Median 1,3 mm, das Ziel sind 0,5 mm.
- Der Abstand zwischen Computerbild (63 %) und Foto (45 %) ist viel kleiner als vorher, aber nicht weg. Auch auf Computerbildern ist das Netz noch schwach. Es fehlt also vor allem Training.
- Verpasst werden fast nur Darts auf dunklem Grund.
- Echte Fotos helfen auf dieser Grundlage noch nicht. Gemessen am unbekannten Standort: mit Standort 1 und 2 trainiert 4 von 14 (V3: 3), mit Standort 3 trainiert 19 von 33 (V3: 18).

## Grenzen

- Die Farbbereiche des Generators sind an diesen 56 Fotos gemessen. Die Zahlen sind für dieses Brett also eher günstig und kein unabhängiger Test.
- Ein Brett, ein Raum, ein Handy, kleine Zahlen. Bei 47 Darts liegt der 95-%-Bereich für V3 bei etwa 31 bis 59 %.
- Echtheitsprüfung (`contact_axis` und `body` aus der Studie) kam nach der ersten Messung dazu, siehe Nachtrag in `PLAN.md`. Gewichte und Schwelle stammen nur aus 300 Computerbildern.
- Die Aufdrucke im Generator sind erfunden, keine Marken.

## Benutzen

```
cc -O3 -march=native -ffast-math -shared -fPIC render2.c -o librender2.so -lm
python3 stuecke.py 73000000 5000 v2.pkl      # 20.000 Ausschnitte, 9 Minuten auf zwei Kernen
```

Die übrigen Skripte enthalten feste Pfade der Arbeitsumgebung. `messen.py` ersetzt hier die Fassung aus `2026-12-29-echtfotos` und kennt zusätzlich das größere Netz.
