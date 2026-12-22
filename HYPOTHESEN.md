# PhysicsVision – Hypothesen und Bewertungskriterien

Festgeschrieben **vor** der ersten Zeile Prototyp-Code. Der Git-Commit dieser Datei liegt zeitlich vor allen Code-Commits.
Spätere Änderungen stehen ausschließlich im Abschnitt „Abweichungen vom Plan“ am Ende, nie als stille Korrektur.

## 1. Gegenstand

Vergleich von Verfahren, die aus **einem** Einzelbild den Kontaktpunkt eines steckenden Darts und daraus das Feld bestimmen.
Kein Produktcode. Kein Zugriff auf das Repository `dartpult` außer lesend (Stand `cc11532`).

## 2. Evidenzstufen

| Stufe | Bedeutung | In dieser Studie |
| --- | --- | --- |
| E0 | Herleitung auf Papier | ja |
| E1 | Monte-Carlo-Rechnung auf Messwertebene | ja |
| E2 | Synthetische Bilder mit exakt bekannter Wahrheit | ja |
| E3 | Echte Bilder im Labor, vermessene Kontaktpunkte | nein, Testplan |
| E4 | Feldbetrieb | nein |

Aussagen gelten nur für die Stufe, auf der sie geprüft wurden. Aus E2 folgt **keine** Genauigkeitszusage für echte Bretter.

## 3. Betriebsbereich der Simulation

Aus dem Bestand übernommen: Bild 1080×1920, Standardkamera (rund 1390 px Brennweite), Stativ seitlich versetzt, 60–120 cm vor dem Brett.

| Größe | Grundbereich |
| --- | --- |
| Abstand | 600–1200 mm |
| Blickwinkel | seitlich 15–50° (links/rechts), Höhe −10 bis +25°, Verrollung ±5° |
| Unschärfe / Rauschen | 0,5–1,0 px / 1,5–5 Graustufen |
| Draht | 0,6–1,6 mm breit, 0,6–1,4 mm über der Faserfläche |
| Fertigungstoleranz | Ringe 0,3 mm, Sektordrähte 0,15° (je 1 Sigma) |
| Restverzeichnung | k1 zwischen −0,005 und +0,005 |
| Darts je Bild | 1–3 |

Verschiebungen (nie im Training, nie in der Schwellenwahl):
**V-Brett** abgenutztes Brett, 2,5-fache Toleranzen · **V-Licht** Rauschen 8–14, Unschärfe 1,2–2,0 px · **V-Optik** k1 bis ±0,03, Brennweite ±15 % falsch angenommen.

## 4. Verfahren

| Kürzel | Verfahren |
| --- | --- |
| B0-640 | Bestand: 640×640 gestaucht, 4 Kalibrierpunkte, Spitze als Keypoint, Produktionsregel |
| B0-nativ | wie B0, aber native Auflösung |
| V1 | Ringmetrik: Brettgeometrie aus Kreisbildern und Drähten statt aus 4 Punkten |
| V2 | Kontaktsaum: Segmentierung der Stahlspitze, Kontaktpunkt auf der Pfeilachse |
| V3 | Doppelverhältnis: 3D-Pfeilachse aus bekannten Pfeilmaßen, Schnitt mit der Brettebene |
| V4 | Schattenschnitt: Schnitt von Pfeilachse und Schattenachse (berührt die Vorgabe „keine Triangulation“, nur Untersuchung) |
| V5 | Lokale Drahtreferenz: Messung gegen den tatsächlich sichtbaren Draht statt gegen das Brettmodell |
| V6 | Silhouetten-Synthese: Anpassung eines parametrischen Pfeilmodells |
| K | Kombination V1 + V2 + Wahrscheinlichkeitsentscheidung, optional V5 |

Alle Verfahren sehen dieselben Testbilder. Alle Verfahren außer B0-640 nutzen dieselben Netzausgaben.

## 5. Messgrößen

- **Stille Fehlannahme**: automatisch angenommen und Feld falsch (auch: angenommener Treffer ohne echten Dart).
- **Rate der stillen Fehlannahmen** = stille Fehlannahmen / automatisch angenommene Treffer. Berichtet mit einseitiger oberer 95-%-Grenze nach Clopper-Pearson.
- **Abdeckung** = richtig oder falsch angenommene echte Darts / alle echten Darts (auch verdeckte).
- **Ortsfehler** in mm in der Brettebene, Median und 95. Perzentil.
- **Überdeckung** des vorhergesagten 95-%-Bereichs.

Schwellen werden nur auf einem getrennten Kalibriersatz gewählt (obere 95-%-Grenze < 1 %), danach einmal auf dem Testsatz ausgewertet.
B0 wird doppelt ausgewertet: mit der unveränderten Produktionsregel und mit derselben Schwellenkalibrierung wie die neuen Verfahren. Sonst würde ein Effekt der Kalibrierung dem Verfahren zugeschrieben.

## 6. Hypothesen

| Nr. | Hypothese | Bestätigt, wenn | Widerlegt, wenn |
| --- | --- | --- | --- |
| H1 | Das Stauchen auf 640×640 kostet messbar Genauigkeit | Median-Ortsfehler B0-640 ≥ 1,5 × B0-nativ | Faktor < 1,5 |
| H2 | Ringmetrik schlägt 4 Punkte | mittlerer Geometriefehler ≤ 50 % der 4-Punkt-Lösung | > 50 % |
| H3 | Kontaktsaum mit Achse schlägt den Keypoint | Median-Ortsfehler ≤ 80 % des Keypoints bei gleicher Auflösung und Geometrie | > 80 % |
| H4 | Die vorhergesagte Unsicherheit stimmt | 92–98 % der sichtbaren Kontakte liegen im 95-%-Bereich | außerhalb |
| H5 | Der physikalische Kontaktprior (Spitze kann nicht im Draht stecken) hilft | Abdeckung +5 Prozentpunkte bei gleicher Risikogrenze | weniger |
| H6 | Die Kombination erreicht das Ziel im Grundbereich | stille Fehlannahmen: obere 95-%-Grenze < 1 % **und** Abdeckung ≥ 80 % **und** ≥ 10 Punkte mehr als B0-nativ mit gleicher Kalibrierung | eines verfehlt |
| H7 | Verdeckte Kontakte sind aus einem Einzelbild nicht verlässlich bestimmbar | kein Verfahren hat auf verdeckten Kontakten < 1 % stille Fehlannahmen bei > 50 % Abdeckung; K nimmt ≤ 5 % davon an | ein Verfahren schafft beides |
| H8 | Das Doppelverhältnis ist praktisch brauchbar | Median-Ortsfehler ≤ 2 mm bei exakt bekannten Pfeilmaßen | > 2 mm |
| H9 | Der Schattenschnitt ist brauchbar, wenn der Schatten sichtbar ist | Median ≤ 1 mm bei Schnittwinkel ≥ 20° | > 1 mm |
| H10 | Die Schwelle hält auch bei Verschiebung | obere 95-%-Grenze < 1 % in allen drei Verschiebungen | in einer verfehlt |

## 7. Entscheidungsregel

- **Weiter zu E3 (echte Bilder)**, wenn H2, H3, H4 und H6 bestätigt sind.
- **Überarbeiten**, wenn H4 oder H6 verfehlt wird.
- **Abbrechen und beim Bestand bleiben**, wenn H2 und H3 widerlegt sind.
- H10 entscheidet nicht über E3, aber über jede spätere Freigabe: Ohne H10 auf echten Daten keine automatische Annahme.

## 8. Eigenständigkeit gegenüber dem Bestand

Als eigenständige Methodik zählt nur, was mindestens zwei von drei Punkten erfüllt:
(a) andere physikalische Messgröße, (b) überbestimmte Schätzung mit prüfbarem Restfehler, (c) Entscheidung aus einer Verteilung statt aus einem Punkt mit festem Abstand.
Das ist ein **technischer** Maßstab. Er sagt nichts über Patentverletzung oder Patentfähigkeit.

## 9. Abweichungen vom Plan

Alle Einträge entstanden vor der ersten Auswertung von Kalibrier- und Testsatz (siehe Zeit der Commits).

1. **Kein YOLOX im Vergleich.** Das Modell `DartpultYOLOX` existiert nicht. Den Bestand vertritt ein gleich großes, gleich lange trainiertes eigenes Netz. Geometrie und Annahmeregel des Bestands sind eins zu eins aus dem Swift-Code übertragen.
2. **Konfidenz kalibriert.** Die Netzwerte werden für alle Verfahren und auch für den Bestand am Entwicklungssatz auf Trefferwahrscheinlichkeiten abgebildet. Ohne diesen Schritt wäre die Schwelle 0,75 des Bestands bedeutungslos. Das begünstigt den Bestand.
3. **Zuordnung der 4 Kalibrierpunkte** im Bestand nutzt die Wahrheit. Verwechslungen kommen dadurch nicht vor. Auch das begünstigt den Bestand.
4. **V5** ist als V1 plus lokale Drahtreferenz umgesetzt. Zusätzlich ausgewertet: K5 (K plus lokale Referenz), Kp (K plus Kontaktprior), K5p (beides). H6 wird wie geplant an K geprüft.
5. **Satzgrößen:** Entwicklung 400, Kalibrierung 1200, Test 1500, Verschiebungen je 400 Bilder.
6. **Schattenklasse:** Schwelle 0,3 statt 0,5, weil Schatten auf schwarzen Feldern kaum sichtbar sind. Das begünstigt V4.
7. **Nachtraining beider Netze** (je 1600 Schritte, 8000 neue Ausschnitte) mit mehr leeren Brettstellen. Anlass waren Fehlalarme auf blanken Drähten in 60 Probebildern (Startwerte 710000–710059). Diese Bilder gehören zu keinem Auswertungssatz.
8. **Gleiche Echtheitsprüfung für alle.** Merkmale des Pfeilkörpers (Fläche, Länge, Schlankheit) fließen bei allen Verfahren in die Konfidenz ein, auch beim Bestand, der sie in der App nicht hat. Das begünstigt den Bestand.
9. **Kontaktprior** (Kp, K5p) wirkt nach Bayes auch auf die Echtheit: Eine Messung mitten im Draht ist eher ein Scheinpunkt als ein Dart.
10. **Zusatzauswertung „Echtheit ideal“** (`src/explorativ.py`): explorativ, nicht vorab festgelegt. Sie wurde vor der Auswertung des Testsatzes geschrieben, nachdem am Entwicklungssatz aufgefallen war, dass die Echtheitserkennung die Abdeckung begrenzt. Sie entscheidet über keine Hypothese.
   Nach dem Öffnen des Testsatzes kamen `src/explorativ2.py` (Ursachen der Nachfragen und Fehler, Bestand ohne 3-Punkt-Notlösung), `src/explorativ3.py` (Verschiebungen) und `src/explorativ4.py` (Wirkung der Drahthöhe) hinzu. Auch sie entscheiden über keine Hypothese. Der Testsatz gilt damit als verbraucht.
