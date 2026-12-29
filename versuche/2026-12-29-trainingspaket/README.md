# Trainingspaket P1 für Windows und Mac (29.12.2026)

Trainiert ein größeres Netz mit Generator V2 auf Michaels Grafikkarte. Plan und Kriterien stehen in `PLAN.md`, die Bedienung in `paket/ANLEITUNG.txt`.

- `paket/`: Inhalt des ZIP. `paket-bauen.sh` ergänzt die Windows-Fassung des Bildrechners und packt `dartpult-training.zip`.
- `auswerten.py`: misst `ergebnis.zip` auf den 56 Fotos, gleiches Verfahren wie bei V3. Braucht PyTorch, JAX, SciPy.
- Das Paket enthält keine Fotos und sendet nichts. Es lädt uv 0.14.0 (Prüfsumme), Python 3.12, PyTorch, NumPy und OpenCV in den eigenen Ordner, unter Windows zusätzlich Laufzeitdateien von Microsoft (Prüfsumme).

## Geprüft (29.12.2026, ohne Grafikkarte)

| Prüfung | Ergebnis |
| --- | --- |
| Zielkarten und Verlust gegen `src/data.py` und `src/net.py` | gleich (Abweichung höchstens 2e-7) |
| Ausschnitte gegen den Generator vom Nachmittag | 64 von 64 bildgleich |
| Bildrechner unter Windows (Wine 9) gegen Linux | bildgleich |
| Windows-Startdatei: Einrichtung, Selbsttest, kurzer Lauf, Ergebnisdatei (Wine, PyTorch 2.16 für Prozessor) | läuft |
| Mac-Startdatei im Linux-Zweig: Einrichtung, Eingabe, Strg+C, Fortsetzen, Ergebnisdatei | läuft |
| Harter Abbruch, beschädigter Zwischenstand | setzt fort beziehungsweise bricht ab, ohne etwas zu überschreiben |
| Absichtlich gekipptes Lernen (Lernrate mal 3000) | kehrt zum letzten guten Stand zurück |
| Lerntest von null: 1.200 Schritte mit Stapel 16 auf 20.000 Ausschnitten | Fehlermaß 1,77 → 0,68, 99 von 366 Spitzen |
| Auswertung | liefert dieselben Zahlen wie der Lerntest |

Vergleichswert mit derselben Prüfung (512 Ausschnitte): V2 245 von 366 bei 661 falschen, V3 260 von 366 bei 479 falschen. Das Paket prüft mit 1.024 Ausschnitten, deshalb zählen dort die Prozente: V3 liegt bei 71 %.

Die Tests fanden drei Fehler, die behoben sind: Zwischenstände waren nicht lesbar, unter Windows fehlte dem aktuellen PyTorch `vcruntime140_threads.dll`, und die Windows-Startdatei machte nach einem Programmabsturz weiter.

## OFFEN, nur auf den echten Geräten prüfbar

- Rechnen auf der NVIDIA-Karte und der Apple-Grafikeinheit. Der Selbsttest vergleicht dort zuerst mit dem Prozessor und bricht bei Abweichungen ab.
- Laden der CUDA-Fassung von `download.pytorch.org` (hier gesperrt), Übersetzen des Bildrechners mit clang auf dem Mac.
- Strg+C, Ruhezustand und Fensterverhalten unter echtem Windows.
- Ob das längere Training auf den Fotos hilft.
