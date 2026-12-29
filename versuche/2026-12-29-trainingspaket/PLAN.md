# Versuch Trainingspaket P1, festgelegt am 29.12.2026 vor dem Lauf auf der Grafikkarte

Frage: Reicht ein größeres, länger trainiertes Netz mit reinen Computerbildern für die echten Fotos?

- Netz: 5,27 Mio. Parameter, fünf Auflösungsstufen, Restblöcke ohne Normierung, Zufallsstart. V3 hatte 0,58 Mio.
- Bilder: Generator V2, laufend neu berechnet (V3: feste 40.000 Ausschnitte). In 35 % der Szenen sind die Pfeile zusätzlich dunkel, und dort liegen die Ausschnitte häufiger auf Pfeilen in dunklen Feldern. Grund: Fast alle verpassten Darts auf den Fotos waren dunkle Barrels auf schwarzem Grund.
- Szenen: Training ab 100.000.000, Prüfsatz im Paket ab 90.000.000, Echtheitsprüfung ab 75.000.000. Keine Überschneidung. **Keine echten Fotos im Training.** Beschriftet werden nur Bildpunkte.
- Dauer: 40.000 Schritte mit Stapel 64, sonst so viele, wie in die gewählte Zeit passen. Bewertet wird das geglättete Netz nach dem letzten Schritt, keine Auswahl nach den Fotos.
- Messung: `auswerten.py`, gleiches Verfahren wie bei V3 (Echtheitsprüfung und Schwelle nur an 300 Computerbildern eingestellt).

Bewertung auf den 56 Fotos (54 auswertbar, 47 Darts):

- trägt: mindestens 38 von 47 und höchstens 1 falsche Spitze je Foto
- teilweise: mindestens 24 von 47 und höchstens 1 falsche Spitze je Foto
- sonst: trägt nicht

Die Fotos sind Entwicklungssatz. Ein gutes Ergebnis muss danach auf neuen Fotos mit anderem Brett, anderen Darts und anderem Licht bestätigt werden.
