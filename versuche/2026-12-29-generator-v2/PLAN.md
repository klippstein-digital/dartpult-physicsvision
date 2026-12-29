# Versuch Generator V2, festgelegt am 29.12.2026 vor dem Training

Frage: Findet ein Netz Darts auf echten Fotos, wenn es nur Computerbilder gesehen hat, die den Fotos ähnlicher sind?

Generator: `scene2.py` und `render2.c`. Gegenüber der Studie neu: warmes Licht und kräftige Farben, matte Drähte mit Überstand, Zahlenring und erfundene Aufdrucke, dunkle Barrels mit Rillen, kurze sichtbare Nadel, durchscheinende und gestreifte Flights, zwei weiche Lichter, Kontrastkurve, Sättigung, Nachschärfung, JPEG, 0 bis 3 Darts.
Die Bereiche umschließen die an den 56 Fotos gemessenen Werte. Die Fotos sind damit Entwicklungssatz, kein unabhängiger Test. **Keine echten Fotos im Training.**

Netz: unverändert (186.810 Parameter), Start bei A2_0. 20.000 Ausschnitte aus 5.000 Szenen, 5.000 Schritte, Stapel 16. Bewertet wird das Netz nach dem letzten Schritt, keine Auswahl nach den Fotos.

Messung auf den 56 Fotos wie bisher: Schwelle 0,3, Umkreis 3 mm, Fehlspitzen weiter als 6 mm entfernt und auf dem Brett. Zusätzlich 100 unbekannte V2-Bilder als Gegenprobe.

Bewertung:
- trägt: mindestens 38 von 47 Darts (80 %) und höchstens 1 Fehlspitze je Foto
- teilweise: mindestens 24 von 47 (50 %) und höchstens 3 Fehlspitzen je Foto
- sonst: trägt nicht

## Nachtrag nach der ersten Messung (29.12.2026)

Das reine Spitzenbild verfehlt die Kriterien: 29 von 47 Darts, aber 39 Fehlspitzen je Foto. Auf unbekannten V2-Bildern ist es ähnlich (108 von 151, 29 Fehlspitzen je Bild).
Die Klassenkarte trennt Pfeile auf den Fotos dagegen gut. Die Studie prüft jede Spitze zusätzlich darauf, ob ein Pfeilkörper daran hängt (`contact_axis`, `body` in `src/methods.py`). Diese Prüfung fehlte in der Messung.
Nicht vorab geplant: Ich nehme sie dazu. Gewichte und Schwelle kommen aus 300 V2-Bildern (höchstens 0,3 falsche je Bild), die Fotos bleiben dabei unberührt.

## Zweite Stufe V3 (29.12.2026), vor dem Lauf festgehalten

V2 mit Echtheitsprüfung: 19 von 47, 0,41 falsche je Foto, synthetisch 215 von 431. Das Netz ist damit auf beiden Seiten ähnlich schwach, der Abstand zum echten Bild ist klein.
Verpasst werden fast nur Darts auf dunklem Grund. V3 bekommt eine zusätzliche grobe Stufe (Überblick über den ganzen Pfeil, rund 0,6 Mio. Parameter) und 40.000 Ausschnitte, Start bei V2, 6.000 Schritte. Echtheitsprüfung, Schwellenregel und Kriterien bleiben gleich.

## Dritte Stufe W (29.12.2026), vor dem Lauf festgehalten

V3: 21 von 47, 0,31 falsche je Foto, synthetisch 270 von 431.
Frage: Bringen echte Fotos auf dieser Grundlage etwas? Wa startet bei V3 und lernt zusätzlich mit Standort 1 und 2 (Test: Standort 3), Wb mit Standort 3 (Test: Standort 1 und 2). Je 800 Schritte, halb Computerbilder, halb Foto-Ausschnitte. Gewertet wird nur der unbekannte Standort. Echtheitsprüfung wieder nur an Computerbildern eingestellt.
