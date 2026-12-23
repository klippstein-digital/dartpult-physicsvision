# STATUS.md – Dartpult PhysicsVision Forschung

Stand: 23.12.2026

Interner Forschungsstand zur Kamera-Erkennung. Nicht veröffentlichen, nicht in die App übernehmen.
Übersicht, Erkenntnisse und Dokumente: Confluence KD, Seite „Dartpult PhysicsVision Forschung“ (14385175).

- `src/`, `tests/`, `netze/`, `ergebnisse/`: Studie vom 22.12.2026 (synthetisch), Hypothesen in `HYPOTHESEN.md`.
- `versuche/2026-12-23-domaenenluecke/`: Zusatzversuch zur Domänenlücke (Plan, Skripte, Rohausgaben). Braucht `PV_DATA` mit den Trainingsdaten der Studie, die wegen der Größe (rund 3 GB) nicht im Repo liegen und sich mit `src/data.py` neu erzeugen lassen.

- `versuche/2026-12-23-domaenenluecke/netze/`: die breit gestreute Fassung A2 (zwei Startwerte), für die Messung auf den ersten echten Fotos.
- `blender/`: Blender-Generator V4.6 mit Abnahmeprüfung und Tests, dazu V4.5 zum Vergleich. Beschreibung in `blender/README.md`.

## Offen

1. Abnahme der V4.6 auf Kristins Mac (Befehl in `blender/README.md`), danach Pull Request zusammenführen und den Generator einfrieren.
2. 30 echte Fotos (Michael). Vorhandene Netze `netze/hr.pkl` und A2 ohne Training darauf messen.
3. Werkzeug zum Anklicken von Fußpunkten und Brettpunkten.
4. Kamera-Stufe nach dem Rendern: Unschärfe, Rauschen, Weißabgleich, Belichtung, Nachschärfung, JPEG.
5. Danach Pilottraining in vier Varianten, Kriterien im Dokument „Dartpult: Nachbewertung nach dem Markertest“.

Repo seit 23.12.2026. Nicht veröffentlichen.
