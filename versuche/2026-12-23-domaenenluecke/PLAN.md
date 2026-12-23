# Versuch Domänenlücke, festgelegt am 23.12.2026 vor dem ersten Lauf
Frage: Was schließt die Lücke zu einer fremden Umgebung, breitere Zufallsstreuung oder wenige Bilder aus der Zielumgebung?
Alles synthetisch. "Zielumgebung" = Sätze v_licht (dunkel, unscharf, verrauscht) und v_brett (bespielt).
Start: Netz hr.pkl der Studie. Je Arm 500 Schritte, Stapel 16, gleiche Lernrate, gleicher Zufallsstart.
A0 Netz der Studie unverändert
A1 Kontrolle: 500 Schritte nur Grundbereich
A2 Streuung: halb Grundbereich, halb breit gestreute Kamera- und Brettwerte (750 Szenen, 3.000 Ausschnitte), keine Zielbilder. Bereiche decken das Ziel ab.
A3 50 Zielbilder (25 je Satz, 800 Ausschnitte), halb Grundbereich
A4 A2 und A3 zusammen
Messung: je 100 Bilder aus test, v_licht, v_brett. Anteil sichtbarer Kontakte mit Heatmap-Spitze über 0,3 im Umkreis von 3 mm; Fehlspitzen je Bild (keine Dartspitze im Umkreis von 6 mm).
