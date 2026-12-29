# Erste Messung auf echten Fotos (29.12.2026)

56 Fotos von Michael, iPhone 13, ein Brett, ein Raum, zwei Sätze Darts, drei Standorte (75 cm/22°, 74 cm/6°, 114 cm/47°). Aufgenommen mit der Debug-Version aus PR 15 in `dartpult`.
Die Fotos liegen nicht im Repo. Zip bei Michael, SHA-256 `05c8023c449aca3d55db8606066178ba4c09a694ab788fa2e2373948f505ac15`.

## Ergebnis

| Netz | Standort 1 und 2 (33 Darts) | Standort 3 (14 Darts) | Fehlspitzen je Foto |
| --- | --- | --- | --- |
| Studie, unverändert | 1 | 0 | 1,6 / 0,9 |
| Streuung vom 23.12., unverändert | 0 | 0 | 1,0 / 0,3 |
| nur synthetisch, Farbe stark gestreut (B1) | 11 | 2 | 40 / 16 |
| nachtrainiert mit Standort 1 und 2 (C2a) | 31, eigene Trainingsfotos | **5** | 17 / 11 |
| nachtrainiert mit Standort 3 (C2b) | **16** | 13, eigene Trainingsfotos | 28 / 11 |

Gefunden heißt: Heatmap über 0,3 im Umkreis von 3 mm. Bei vielen Fehlspitzen ist ein Teil davon Zufall. Fett sind die Zahlen auf Fotos, die das Netz nicht kannte.

- Gegenprobe: Dasselbe Skript findet mit dem Netz der Studie 69 von 72 synthetischen Kontakten. Der Messweg stimmt.
- Farbe ist ein großer Teil der Lücke. Drahtkreuze: 1 bis 3 % ohne, 53 bis 84 % mit angeglichener Farbe. Das Netz hielt die warm beleuchteten hellen Felder für Dartschäfte.
- Die Spitzen überträgt keins der Netze brauchbar. Ein Brett und zwei Dartsätze reichen dafür nicht.
- Die Geometrie trägt: Die sechs Brettpunkte passen auf 0,1 bis 0,5 mm, alle 48 markierten Darts liegen im eingetippten Feld (nach Berichtigung von vier Eingaben).

## Daten

- `label_berichtigt.json`: Brettpunkte je Foto (Handpunkte von Michael, Verschiebung je Foto gerechnet) und Dartpunkte. **Die Dartpunkte hat Claude nach Augenschein gesetzt**, mit geschätzter Unsicherheit. Auf schwarzem Grund bis 4 Pixel.
- Berichtigt: 0028, 0053, 0054 waren als leer eingetragen, dort steckt ein Dart. 0031 hatte drei Einträge, dort steckt einer. 0028, 0029, 0040 trugen die Brettpunkte des vorigen Standorts.
- Nicht ausgewertet: 0026 und 0027 (fast schwarz), 0011 (neben dem Brett).
- Nicht unabhängig: derselbe Dart in 0010 (zweimal), 0028/0029 und 0051 bis 0055.
- Diese Fotos sind durch die Versuche verbraucht und dürfen nicht mehr als Testsatz dienen.

`PLAN.md` wurde vor dem ersten Trainingslauf geschrieben, C2a und C2b sind als Nachtrag gekennzeichnet. Die Skripte enthalten feste Pfade der Arbeitsumgebung.
