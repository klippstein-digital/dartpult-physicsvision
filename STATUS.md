# STATUS.md – Dartpult PhysicsVision Forschung

Stand: 29.12.2026

Interner Forschungsstand zur Kamera-Erkennung. Nicht veröffentlichen, nicht in die App übernehmen.
Übersicht, Erkenntnisse und Dokumente: Confluence KD, Seite „Dartpult PhysicsVision Forschung“ (14385175).

- `src/`, `tests/`, `netze/`, `ergebnisse/`: Studie vom 22.12.2026 (synthetisch), Hypothesen in `HYPOTHESEN.md`.
- `versuche/2026-12-23-domaenenluecke/`: Zusatzversuch zur Domänenlücke (Plan, Skripte, Rohausgaben). Braucht `PV_DATA` mit den Trainingsdaten der Studie, die wegen der Größe (rund 3 GB) nicht im Repo liegen und sich mit `src/data.py` neu erzeugen lassen.

- `versuche/2026-12-23-domaenenluecke/netze/`: die breit gestreute Fassung A2 (zwei Startwerte), für die Messung auf den ersten echten Fotos.
- `versuche/2026-12-29-echtfotos/`: erste Messung auf 56 echten Fotos. Die vorhandenen Netze finden dort höchstens 1 von 47 Darts, synthetisch sind es 69 von 72. Hauptursache Farbe und Licht. Nachtraining auf einem Brett überträgt nicht (5 von 14 und 16 von 33 auf unbekannten Fotos, dazu viele Fehlspitzen).
- `blender/`: Blender-Generator V4.6 mit Abnahmeprüfung und Tests, dazu V4.5 zum Vergleich. Beschreibung in `blender/README.md`.

## Offen

1. Abnahme der V4.6 auf Kristins Mac (Befehl in `blender/README.md`), danach Pull Request zusammenführen und den Generator einfrieren.
2. Trainingsbilder an die echten Fotos angleichen: warmes Licht und kräftige Farben, dünne Drähte, Aufdrucke und Zahlenring, dunkle Barrels, kurze sichtbare Spitze. Dazu die Kamera-Stufe nach dem Rendern. Danach erneut auf den 56 Fotos messen.
3. Erst wenn das trägt: weitere echte Fotos für Training und Test. Mehrere Bretter, Dartsätze und Lichtarten, drei Darts je Foto. Die 56 Fotos sind als Testsatz verbraucht.
4. App: Hinweis bei zu dunklem Foto, neuer Standort automatisch, sobald Brettpunkte neu gesetzt werden.
5. Danach Pilottraining in vier Varianten, Kriterien im Dokument „Dartpult: Nachbewertung nach dem Markertest“.

Repo seit 23.12.2026. Nicht veröffentlichen.
