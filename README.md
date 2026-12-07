# Welcher Baum? Verzweigung, Fortsetzung und Verzerrung – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-baum-verzweigung-demo.streamlit.app/)**
Quellcode: [github.com/sebastianhanisch-net/baum-verzweigung-demo](https://github.com/sebastianhanisch-net/baum-verzweigung-demo)

Stück 1 der Erweiterung „Mehrere Stufen“ der Linie **Unsicherheit: von EVPI bis rollierend** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Vorgänger sind die einstufigen und rollierenden Stücke der Linie
([rolling-horizon-demo](https://github.com/sebastian-hanisch/rolling-horizon-demo), [saa-demo](https://github.com/sebastian-hanisch/saa-demo), [stichprobenbaum-demo](https://github.com/sebastian-hanisch/stichprobenbaum-demo),
[baum-waechst-demo](https://github.com/sebastian-hanisch/baum-waechst-demo), [entscheidung-verfahrenswahl-demo](https://github.com/sebastian-hanisch/entscheidung-verfahrenswahl-demo)); das Vehikel ist der Ein-Artikel-Bestand mit Rückstand und
Lieferverzug aus `rolling-horizon-demo` (dort lognormale, hier diskretisierte ganzzahlige Nachfrage). Die Aufgabe: einen **Szenariobaum** mit festem Knotenbudget so formen, dass die Entscheidung stimmt.

## Warum dieses Problem

Eine mehrstufige stochastische Optimierung rechnet auf einem Szenariobaum, und der wächst mit jeder Verzweigung. Bei festem Knotenbudget muss man wählen, **wo** man verzweigt: breit und flach (der **Fächer**, k = 1: spätere Stufen
kennen den ganzen Pfad) oder schmal und tief (k = 8: jede Stufe verzweigt wenig, spätere Entscheidungen kennen nur das bisher Beobachtete). Die Kernfrage: **Welche Form ist besser, und woran erkennt man das?**
Die Antwort der Messung ist zweiseitig und hängt davon ab, was man vom Baum verlangt: für die **Entscheidung jetzt**, für die **Anwendung auf neue Pfade** (dafür braucht der Baum eine **Fortsetzung**) oder für den **Optimalwert des Baums**.

## Befunde und Korrekturen gegenüber dem Plan

Der Bau hat alle Zahlen **neu gemessen** (eigener Generator, neue Zufalls-Seeds für Bäume und Pfade, gleiche Instanzfamilien wie im Plan). Die Entscheidungskriterien K1 bis K6 standen vorher im Kopf von `tools/bve_make_tables.py`. Ergebnis: **K1 bis K3 bestätigt, K4 nur teilweise, K5 im Bereich, K6 siehe unten.**
Was sich gegenüber dem Plan geändert hat (geänderte Aussagen zuerst):

* **Wahl nach kleinstem Optimalwert:** Der Plan erwartete „in 9 von 9 Kombinationen nicht besser als ein beliebiger Baum, in 3 deutlich schlechter“. Gemessen (Menge 2, neue Bäume): **in 8 von 9 nicht besser**, in einer Kombination (Fächer, Fortsetzung frisch) −0,04 Punkte, nicht unterscheidbar;
  **in 2 von 9 über zwei Standardfehler schlechter** (Fächer, Erststufen-Regret: +0,05 Punkte, 2,07 Standardfehler, knapp über der Schwelle und in der Größe praktisch ohne Gewicht; 3 der 16 Instanzen haben keine Streuung; k = 8, Erststufen-Regret: +3,29), **in keiner nützlich**. Die in der Vormessung „schädlichen“ Zellen von k = 3 und k = 8 (nächster Knoten, frisch)
  liegen jetzt innerhalb von zwei Standardfehlern, die Richtung (positiv) hielt in 8 von 9 Zellen. Die Kernaussage ist daher **„der Optimalwert des Baums ist hier kein Gütezeichen: in keiner der neun Kombinationen nützlich, in 8 von 9 im Mittel nicht besser als ein beliebiger Baum, in 2 davon über zwei Standardfehler schlechter“** statt „in drei Fällen schädlich“.
* **Beträge der Fortsetzung nächster Knoten:** Fächer 9,0 % (Menge 1) und 22,7 % (Menge 2) statt 11,1 % und 21,5 %; k = 8: 4,9 % und 8,3 % statt 6,5 % und 8,7 %. Die Richtung hielt in beiden Mengen (K2 bestätigt), aber in Menge 1 liegen die **Mediane je Instanz** nahe beieinander (4,0 % gegen 3,9 %):
  die Richtung hält in 13 von 16 Instanzen, der Betrag (Mittel +4,10) kommt aber zu einem großen Teil aus wenigen Instanzen (ohne die drei größten +2,14). Beträge deshalb nur mit Median und Zählung nennen.
* **Reihenfolge der fünf Formen:** streng aufsteigend nur in 7 von 16 Instanzen (600 Knoten) bzw. 9 von 16 (2400); der Plan nannte 4 und 7.
* **Erstbestellung neben dem Optimum:** bei T = 6, k = 6, 8531 Knoten **39 %** (Spanne 0 bis 75) statt 34 %; innerhalb des vorher festgelegten Bereichs 25 bis 40 % für „eine frühere Vormessung (32 %) reproduziert“. Bei T = 8 liegt der Wert für k = 8 mit 47 % (Menge 1) und 61 % (Menge 2) höher, Spanne über die Instanzen 0 bis 100 %: eine Konstante ist die Zahl nicht.
* **Eingang (Experiment 1):** Die Zahlen des Plans (ohne Fixkosten Median 0 %, in 2 von 72 Instanzen über 1 %, Maximum 1,66 %; mit Fixkosten Median 0,21 %, in 20 von 72 über 1 %, Maximum 9,23 %) stimmen überein: es sind dieselben 72 Instanzen, die Rechnung ist deterministisch, es gibt hier keine neue Stichprobe. K6: **mäßiger Gegenfall** (Median unter 1 %, Maximum unter 15 %), und Fixkosten (F = 0,4 bis 0,8 mal mittlere Nachfrage) vergrößern die Lücke in diesen 72 Instanzen (Anteil über 1 %: 20 gegen 2 von 72; gepaart steigt sie in 43 von 72 Instanzen), in 11 sinkt sie. Die Informationslücke der Basis liegt im Median bei 10,1 % (der Plan nannte 10,7 %); sie ist nicht der Wert der Mehrstufigkeit gegen NZ.
* **Unverändert bestätigt:** Fächer vorn bei Erststufen-Regret und frischem Baum (16 von 16 Instanzen in beiden Mengen, K1), Fächer schlechter unter nächstem Knoten (13 und 15 von 16, K2), Fächer-Verzerrung etwa −14 % in Menge 1 bei 600 wie bei 2400 Knoten (K3).
* **Nicht übernommen:** „der Optimalwert des Baums ist zu optimistisch“ als Allaussage (gemessen ist die Verzerrung des Fächers, ein Mittel über Instanzen, und das Vorzeichen in jeder Instanz), „der Baum wächst exponentiell, also ist er schwer“ (Experiment 2 löst Bäume bis 12000 Knoten als ein LP; dass es erst mit der Zustandsdimension schwer wird, ist eine Überlegung, nicht gemessen).

## Modell

**Vehikel (alle Daten erfunden):** ein Artikel, T Stufen. Je Stufe wird bestellt (Menge x, höchstens Q Einheiten, Preis je Einheit schwankt), danach kommt die Nachfrage; Bestand wird gelagert (Kosten h je Einheit), Fehlmenge bleibt als
Rückstand liegen (Kosten b je Einheit und Stufe; in der letzten Stufe kostet ein Rückstand das Vierfache, Endstrafe). Bei Lieferverzug L = 1 trifft die Bestellung erst eine Stufe später ein. Die Nachfrage ist ein diskretisierter, ganzzahliger AR(1)-Prozess mit Persistenz ρ (ρ = 0: stufenweise unabhängig).
**Wahrheit** ist die exakte dynamische Optimierung (DP) auf dem ganzzahligen Gitter; die Erweiterte Form eines Baums ist ein einziges lineares Programm (`highspy`, zweite Prüfung mit `scipy.linprog` in den Tests).

| Name | Bedeutung | Werte in den Instanzen |
|---|---|---|
| Q | Bestellgrenze je Stufe, ⌈κ · mittlere Nachfrage⌉, ganzzahlig | 7 bis 22 |
| δ | Streuung der Nachfrage (Variationskoeffizient) | 0,25 bis 0,45 (Mengen 1 bis 3), 0,2 bis 0,45 (Gegenfall) |
| κ | Spielraum der Grenze | 1,17 bis 2,49 |
| ρ | Persistenz der Nachfrage (AR(1), diskretisiert, ganzzahlig, mittlere Nachfrage 5 bis 9); ρ = 0 stufenweise unabhängig | 0,5 bis 0,85 und 0 (vier der 16 Instanzen je Menge, im Gegenfall fünf von zwölf) |
| T | Stufen | 8 (Mengen 1 und 2), 6 (Menge 3), 4 (Gegenfall) |
| L | Lieferverzug (Bestellung trifft sofort bzw. eine Stufe später ein) | 0 oder 1 |
| c, h, b, F | Bestellpreis (Schwankung 0 bis ±25 %), Lagerkosten, Rückstandskosten, Fixkosten je Bestellung | h 0,06 bis 0,40; b 0,5 bis 3,0; F = 0 oder das 0,4- bis 0,8-Fache der mittleren Nachfrage (Gegenfall) |

**Bäume:** gezogen, bedingt auf die Nachfrage des Elternknotens (Gewicht 1/b je Kind). **Form k:** b Kinder in den ersten k Stufen, danach genau 1 (k = 1 ist der Fächer). Die Knotenzahlen der Formen sind bei gleichem Budget **nicht gleich**. Die Verzweigung je Form legt `shape_branching` fest (größte Knotenzahl unter dem Budget; Profil je Stufe, T = 8, Budget 600): Fächer 74, danach 1 (593 Knoten); k = 4: 4, 3, 3, 3, danach 1 (593); k = 8: überall 2 (511). Bei Budget 2400: Fächer 299 (2393), k = 8: 3, 3, 3, 2, 2, 2, 2, 2 (1714).
**Doppelbelegung der Buchstaben:** *b* heißt in der Tabelle oben Rückstandskosten je Einheit und Stufe, in der Knotenzahl und im Gewicht 1/b dagegen die Zahl der Kinder je Knoten; *Q* heißt Bestellgrenze, im Erststufen-Regret dagegen Q(x) die Erwartungskosten einer Erstbestellung x. Der 📐-Expander der App weist beides aus.
**Fortsetzung nächster Knoten:** je Stufe das Bestellniveau (Position + Bestellung) des Baumknotens gleicher Tiefe mit der ähnlichsten letzten Nachfrage; zensierte Knoten gelten nur als Schranke. **Fortsetzung frisch:** je Stufe ein neuer Baum gleicher Form
(k′ = min(k, Reststufen), 600 Knoten), nur die Entscheidung der aktuellen Stufe zählt. Beide sind **zwei von mehreren möglichen** Fortsetzungen. Der **Erststufen-Regret** (Q(x₀) − V*)/V* braucht keine Fortsetzung.
**Neuplanung zweistufig (NZ)** (Experiment 1): in jedem Zustand ein zweistufiges Problem mit allen Pfaden lösen (jetzt entscheiden, danach alles wissen), nur die Entscheidung jetzt umsetzen; **MS** = die exakte mehrstufige Lösung, **WS** = Wait-and-see.
Formeln im 📐-Expander der App.

## Methodik

* **Zellen:** Instanz × Form × Knotenbudget, je 12 gezogene Bäume (eigene Zufalls-Seeds je Baum, SplitMix64). Ein Wert je Instanz ist das Mittel über die 12 Bäume; „Mittel (Standardfehler)“ ist das Mittel dieser Instanzwerte mit Standardfehler über die
  16 Instanzen einer Menge; „gepaart“ ist die Differenz je Instanz, danach Mittel und Standardfehler. Die Mengen 1 und 2 werden getrennt ausgewiesen, nie vermischt.
* **Mehrkosten** (in Prozent von V*) auf 300 Pfaden (nächster Knoten) bzw. 40 Pfaden mit gemeinsamen Zufallszahlen (frisch), gepaart gegen die exakte Politik auf denselben Pfaden.
* **Auswahl nach kleinstem z:** Differenz „Baum mit kleinstem Optimalwert z minus Mittel der 12 Bäume“ je Instanz; **schädlich**, wenn das Mittel über +2 Standardfehlern liegt, **nützlich** unter −2, sonst **unwirksam**. Rangkorrelation nach Spearman (mittlere Ränge) je Zelle, „nicht bestimmbar“ ohne Streuung.
* **Entscheidungskriterien K1 bis K6** standen **vor den Läufen** im Kopf von `tools/bve_make_tables.py` (Datei und Kriterien gehören zusammen; die Zahlen des Plans galten als Erwartung, nicht als Ergebnis).
* **Eingefroren** (`data/bve_tables.json`): Menge 1 (T = 8, 16 Instanzen, Formen 1, 2, 3, 4, 8, Budgets 600 und 2400, frische Fortsetzung für Formen 1, 3, 8 bei 600), Menge 2 (andere 16 Instanzen, Formen 1, 3, 8, Budget 600, frisch für alle),
  Menge 3 (T = 6, Formen 1, 3, 6, Budgets 600 und 10000), Gegenfall (72 Instanzen × ohne und mit Fixkosten, T = 4). `tools/bve_make_tables.py --check` rechnet alles neu und vergleicht (relative Toleranz 1e-6).
  **Live** in der App: dasselbe Verfahren (`bve_measure`), nur mit weniger Bäumen und eigenen Zufallsströmen.

## Befunde (gemessen, keine Behauptungen)

Alle Werte sind **Prozent von V*** (exaktem Optimalwert der DP), außer Experiment 1 (Prozent der mehrstufigen Kosten). Voraussetzungen: ein Artikel, T = 8, gezogene Bäume, 12 Bäume je Zelle, 16 Instanzen je Menge; „Mittel (Standardfehler)“ über die Instanzen. Jede Zahl steht in `tests/test_claims.py`.

| Frage | Befund (mit Voraussetzung) | Test |
|---|---|---|
| **Entscheidung jetzt:** Fächer gegen k = 8, Erststufen-Regret, 600 Knoten | Menge 1: 0,08 % gegen 1,14 %, gepaart −1,06 Punkte (Standardfehler 0,20), Fächer besser in 16 von 16 Instanzen; Menge 2: 0,07 % gegen 1,53 %, −1,45 (0,50), 16 von 16. Bei 2400 Knoten (Menge 1): 0,04 % gegen 0,98 %, −0,94 (0,18), 16 von 16. | `test_k1_entscheidung_jetzt` |
| **Fortsetzung frisch**, 600 Knoten | Mehrkosten Fächer gegen k = 8: Menge 1 0,31 % gegen 2,94 %, gepaart −2,63 (0,50), 16 von 16; Menge 2 0,38 % gegen 3,65 %, −3,26 (0,89), 16 von 16. | `test_k1_fortsetzung_frisch` |
| **Fortsetzung nächster Knoten**, 600 Knoten (eine von mehreren möglichen Fortsetzungen) | Mehrkosten Fächer gegen k = 8: Menge 1 9,0 % gegen 4,9 %, gepaart +4,10 (1,31), Fächer schlechter in 13 von 16, Median je Instanz 4,0 gegen 3,9 %; Menge 2 22,7 % gegen 8,3 %, +14,43 (5,33), 15 von 16, Median 8,3 gegen 5,9 %. Bei 2400 Knoten (Menge 1): 8,2 % gegen 3,4 %, +4,76 (1,42), 15 von 16. **Die Rangfolge der Formen hängt von der Fortsetzung ab.** | `test_k2_naechster_knoten_kehrt_um` |
| **Knotenzahl** erklärt den Vorsprung des Fächers nicht | Fächer 593 gegen k = 8 mit 511 Knoten (600) und 2393 gegen 1714 (2400); der Fächer mit 593 Knoten (Regret 0,08 %) schlägt k = 8 mit 1714 Knoten (0,98 %), unter nächstem Knoten gewinnt k = 8 trotz weniger Knoten (Menge 1). | `test_knotenzahl_erklaert_vorsprung_nicht` |
| **Verzerrung** des Baum-Optimalwerts (z − V*)/V* | Fächer −14,1 % (600 Knoten) und −14,2 % (2400) in Menge 1, k = 8: −7,6 % und −7,7 %; Mittel je Instanz in jeder Instanz negativ (größter −5,5 % bzw. −7,1 %); der Unterschied zwischen 600 und 2400 Knoten (0,1 Punkte) liegt unter zwei Standardfehlern (2,7); gepaart je Instanz (2400 minus 600 Knoten) −0,10 Punkte (Standardfehler 0,21): kein Hinweis, dass die Verzerrung hier mit der Knotenzahl schrumpft. | `test_k3_verzerrung_faecher` |
| **Reihenfolge** der fünf Formen (Menge 1, Erststufen-Regret) | Je Instanz streng aufsteigend nur in 7 von 16 Instanzen (600 Knoten) und 9 von 16 (2400); die Mittel sind geordnet, die einzelne Instanz nicht immer. | `test_reihenfolge_nicht_streng` |
| **Wahl nach kleinstem Optimalwert** (Menge 2, 9 Kombinationen aus Form und Maß) | Im Mittel über 16 Instanzen in 8 von 9 nicht besser als ein beliebiger Baum, in 2 über zwei Standardfehler schlechter (+0,05 und +3,29 Punkte), in 0 nützlich; Rangkorrelation je Zelle: Mittel in 8 von 9 Kombinationen negativ (bis −0,36), aber in 42 von 136 Zellen positiv (bis 0,61). | `test_k4_wahl_nach_kleinstem_z` |
| **Erstbestellung neben dem Optimum** (mehr als 1 Einheit) | k = 8 bei 600 Knoten: 47 % der Bäume in Menge 1 (Spanne über die Instanzen 0 bis 83 %), 61 % in Menge 2 (33 bis 100 %); Fächer 4 % bzw. 10 %. T = 6, k = 6, 8531 Knoten: 39 % (0 bis 75 %). Keine Konstante. | `test_k5_erstbestellung_daneben` |
| **Gegenfall: Wert der Mehrstufigkeit gegen NZ** (Experiment 1; T = 4, höchstens 3 Ausprägungen, NZ mit allen Pfaden) | Ohne Fixkosten: Median 0,00 %, in 2 von 72 Instanzen über 1 %, Maximum 1,66 %. Mit Fixkosten je Bestellung: Median 0,21 %, in 20 von 72 über 1 %, in 4 über 5 %, Maximum 9,23 % (Markov-Nachfrage: Median 0,36 %, 16 von 42 über 1 %; ρ = 0: Median 0,01 %, 4 von 30). Gepaart (gleiche Instanz) steigt die Lücke mit Fixkosten in 43 von 72 Instanzen und sinkt in 11. Die Informationslücke zu Wait-and-see (Median 10,1 % ohne, 8,6 % mit Fixkosten) ist nicht der Wert der Mehrstufigkeit gegen NZ. | `test_k6_gegenfall` |
| **Handbeispiele** (Brüche) | Winzbestand, T = 2: Optimalwert des Fächers 7/4 gegen 23/10 des vollen Baums, Verzerrung −11/46 = −23,9 %, Erststufen-Regret 0. Fixkosten-Gegenfall, T = 2: NZ 4 gegen MS 3. Nested Distance (n = 100): Wasserstein-Abstand 0,01, Nested Distance 1,01, Optimalwerte 1 und 0. | `test_tiny_stock_*`, `test_fixed_cost_*`, `test_nested_*` |
| **Größe des Baums** | b = 3, T = 8: 9841 Knoten bei k = 8, 175 bei k = 3. | `test_size_examples` |

### Formen in Menge 1 (T = 8, 16 Instanzen, „Mittel (Standardfehler)“; Spalte „daneben“: Mittel [kleinster; größter Instanzwert])

| Budget | Form | Knoten | Erststufen-Regret | Mehrkosten nächster Knoten | Mehrkosten frisch | Verzerrung z − V* | Erstbestellung mehr als 1 daneben |
|---|---|---|---|---|---|---|---|
| 600 | k = 1 (Fächer) | 593 | 0,08 (0,02) | 9,0 (2,1) | 0,31 (0,08) | −14,1 (1,3) | 4 % [0; 25] |
| 600 | k = 2 | 577 | 0,25 (0,06) | 8,2 (1,9) | – | −13,0 (1,2) | 20 % [0; 58] |
| 600 | k = 3 | 506 | 0,59 (0,12) | 7,7 (1,7) | 1,44 (0,29) | −12,3 (1,2) | 38 % [0; 75] |
| 600 | k = 4 | 593 | 0,66 (0,15) | 7,2 (1,8) | – | −12,3 (1,3) | 42 % [0; 83] |
| 600 | k = 8 | 511 | 1,14 (0,21) | 4,9 (0,9) | 2,94 (0,47) | −7,6 (0,9) | 47 % [0; 83] |
| 2400 | k = 1 (Fächer) | 2393 | 0,04 (0,01) | 8,2 (2,0) | – | −14,2 (1,3) | 2 % [0; 17] |
| 2400 | k = 2 | 2287 | 0,16 (0,03) | 7,2 (1,7) | – | −13,2 (1,2) | 17 % [0; 50] |
| 2400 | k = 3 | 2115 | 0,48 (0,11) | 6,6 (1,6) | – | −12,0 (1,1) | 34 % [0; 75] |
| 2400 | k = 4 | 2131 | 0,56 (0,09) | 6,0 (1,4) | – | −11,5 (1,2) | 43 % [0; 75] |
| 2400 | k = 8 | 1714 | 0,98 (0,18) | 3,4 (0,7) | – | −7,7 (0,8) | 51 % [0; 83] |

### Formen in Menge 2 (andere 16 Instanzen, neue Zufalls-Seeds)

| Budget | Form | Knoten | Erststufen-Regret | Mehrkosten nächster Knoten | Mehrkosten frisch | Verzerrung z − V* | Erstbestellung mehr als 1 daneben |
|---|---|---|---|---|---|---|---|
| 600 | k = 1 (Fächer) | 593 | 0,07 (0,03) | 22,7 (7,2) | 0,38 (0,23) | −15,6 (1,1) | 10 % [0; 100] |
| 600 | k = 3 | 506 | 0,37 (0,08) | 18,2 (5,5) | 1,38 (0,27) | −14,2 (0,8) | 32 % [0; 83] |
| 600 | k = 8 | 511 | 1,53 (0,50) | 8,3 (2,0) | 3,65 (0,91) | −8,8 (0,8) | 61 % [33; 100] |

### Wahl nach kleinstem Baum-Optimalwert (Menge 2, Budget 600; Kriterium vorab: schädlich über +2 Standardfehler, nützlich unter −2, sonst unwirksam)

| Form | Güte gemessen als | Wahl nach kleinstem z minus Mittel (Punkte) | schlechter / besser / gleich | Urteil | Rangkorrelation je Zelle: Mittel, Spanne, positiv |
|---|---|---|---|---|---|
| k = 1 (Fächer) | Fortsetzung nächster Knoten | 0,59 (SE 0,45) | 11 / 5 / 0 | unwirksam | −0,36, −0,89 bis 0,44, 2 von 16 |
| k = 1 (Fächer) | Fortsetzung frisch | −0,04 (SE 0,03) | 6 / 7 / 3 | unwirksam | 0,15, −0,51 bis 0,61, 9 von 13 |
| k = 1 (Fächer) | Erststufen-Regret | 0,05 (SE 0,03) | 11 / 2 / 3 | schädlich | −0,16, −0,51 bis 0,33, 4 von 13 |
| k = 3 | Fortsetzung nächster Knoten | 1,18 (SE 0,73) | 10 / 6 / 0 | unwirksam | −0,25, −0,70 bis 0,24, 3 von 16 |
| k = 3 | Fortsetzung frisch | 1,10 (SE 0,79) | 11 / 4 / 1 | unwirksam | −0,08, −0,72 bis 0,51, 6 von 15 |
| k = 3 | Erststufen-Regret | 1,22 (SE 0,69) | 10 / 5 / 1 | unwirksam | −0,21, −0,72 bis 0,45, 4 von 15 |
| k = 8 | Fortsetzung nächster Knoten | 4,24 (SE 2,22) | 13 / 3 / 0 | unwirksam | −0,26, −0,73 bis 0,27, 4 von 16 |
| k = 8 | Fortsetzung frisch | 3,10 (SE 1,69) | 14 / 2 / 0 | unwirksam | −0,12, −0,71 bis 0,46, 6 von 16 |
| k = 8 | Erststufen-Regret | 3,29 (SE 1,52) | 14 / 2 / 0 | schädlich | −0,28, −0,71 bis 0,40, 4 von 16 |

### Erstbestellung neben dem Optimum bei T = 6 (Menge 3)

| Budget | Form | Knoten | Erstbestellung mehr als 1 daneben | Erststufen-Regret |
|---|---|---|---|---|
| 600 | k = 1 (Fächer) | 595 | 10 % [0; 67] | 0,08 (0,02) % |
| 600 | k = 3 | 531 | 39 % [0; 83] | 0,71 (0,15) % |
| 600 | k = 6 (schmal-tief) | 418 | 45 % [0; 83] | 1,00 (0,20) % |
| 10000 | k = 1 (Fächer) | 2401 | 4 % [0; 67] | 0,04 (0,02) % |
| 10000 | k = 3 | 9661 | 22 % [0; 75] | 0,25 (0,05) % |
| 10000 | k = 6 (schmal-tief) | 8531 | 39 % [0; 75] | 0,73 (0,14) % |

### Gegenfall zu „Wert der Mehrstufigkeit“ (Experiment 1; Lücke (NZ − MS)/MS in Prozent der MS-Kosten; Kontrollen NZ ≥ MS und WS ≤ MS in allen 144 Zeilen erfüllt)

| Fassung | Teilmenge | Instanzen | Median | Q90 | Maximum | über 0,1 % | über 1 % | über 5 % | exakt gleich | Informationslücke, Median |
|---|---|---|---|---|---|---|---|---|---|---|
| ohne Fixkosten | alle Instanzen | 72 | 0,00 % | 0,24 % | 1,66 % | 17 | 2 | 0 | 50 | 10,1 % |
| ohne Fixkosten | Markov-Nachfrage (ρ > 0) | 42 | 0,00 % | 0,21 % | 0,86 % | 10 | 0 | 0 | 27 | 11,5 % |
| ohne Fixkosten | stufenweise unabhängig (ρ = 0) | 30 | 0,00 % | 0,27 % | 1,66 % | 7 | 2 | 0 | 23 | 8,9 % |
| mit Fixkosten | alle Instanzen | 72 | 0,21 % | 3,69 % | 9,23 % | 44 | 20 | 4 | 23 | 8,6 % |
| mit Fixkosten | Markov-Nachfrage (ρ > 0) | 42 | 0,36 % | 4,86 % | 9,23 % | 31 | 16 | 4 | 8 | 9,8 % |
| mit Fixkosten | stufenweise unabhängig (ρ = 0) | 30 | 0,01 % | 1,62 % | 3,33 % | 13 | 4 | 0 | 15 | 6,9 % |

## Ehrliche Grenzen

* **Negative Befunde stehen gleichberechtigt:** Der Optimalwert des Baums ist in keiner der neun Kombinationen ein nützliches Auswahlzeichen; in einzelnen Zellen ist die Rangkorrelation dennoch positiv (bis 0,61). Der Fächer liegt im Erwartungswert konstruktionsbedingt unter dem wahren Wert (Informationsrelaxation); in allen 960 gezogenen Fächer-Bäumen dieser Messungen war es auch so. Für einen einzelnen gezogenen Baum folgt es nicht allein aus der Konstruktion: bei k = 8 liegen einzelne Bäume über V* (Menge 1, 600 Knoten: 31 von 192). Das ist **keine** Aussage über gezogene Bäume im Allgemeinen.
* **Warum der Fächer bei der Entscheidung jetzt vorn liegt, ist nicht gemessen.** Die Knotenzahl allein erklärt es nicht (Zeile „Knotenzahl“ in den Befunden). Eine Vermutung aus dem Aufbau, kein Befund: Der Fächer verzweigt in der ersten Stufe in 74 Kinder statt in 2 (Budget 600, T = 8) und betrachtet die erste Entscheidung damit in viel mehr Fällen.
* **Nur gezogene Bäume.** Bäume aus Szenarioreduktion oder Momentenanpassung sind **nicht gemessen**; „kein Fall gefunden“ wäre falsch, es gibt keine Messung.
* **Zwei Fortsetzungen von mehreren.** „Die Rangfolge kehrt sich um“ gilt für nächster Knoten gegen frisch und gegen den Erststufen-Regret; andere Fortsetzungen sind nicht gemessen. Eine schlechte Übertragung ist kein Urteil über „den Fächer“: die Entscheidungen der späteren Fächer-Stufen kennen den ganzen Pfad (Deutung aus den Daten gelesen, nicht bewiesen).
* **Die Beträge schwanken** zwischen den Instanzmengen stark (Fächer unter nächstem Knoten 9,0 % in Menge 1 gegen 22,7 % in Menge 2), die Richtungen hielten. In Menge 1 liegen die Mediane je Instanz nahe beieinander; Beträge gelten nur als Spanne und mit Zählung.
* **Ein Artikel, T = 8** (Menge 3: T = 6; Gegenfall: T = 4), diskretisierte AR(1)-Nachfrage, erfundene Daten. Das Sechs-Standorte-Beispiel (einmalige Kapazität, Nachfragevektor je Stufe) passt nicht als Vehikel; nicht gemessen.
* **Gegenfall (Experiment 1):** nur NZ mit allen Pfaden, T = 4, höchstens 3 Ausprägungen je Stufe, Fixkosten dieser Höhe; andere zweistufige Varianten, größere Fixkosten, mehr Stufen und Ausbau-Instanzen sind nicht gemessen. Ein Gegenfall von mäßiger Größe (Maximum 9,23 %), kein Beleg, dass mehrstufiges Planen sich „oft“ oder „nie“ lohnt.
* **Nested Distance:** konstruiertes Beispiel in exakten Brüchen; wie oft gezogene Bäume so weit auseinanderliegen, ist **nicht gemessen**. Satz und Konstanten (Pflug/Pichler) und die genannte Literatur (Keutchayan/Gendreau/Saucier 2017, Mak/Morton/Wood 1999) sind nach Katalog- und Suchseiten eingeordnet, **nicht am Original geprüft**.
* **Laufzeiten** stehen nur als Wanduhr des jeweiligen Laufs in der Anzeige; die Zeit der Baumziehung in der Cloud ist nicht gemessen, kein Test hängt an einer Laufzeit.

## Tests

**269 Tests** (`pytest --collect-only`), in 15 Dateien:

| Datei | Tests | Inhalt |
|---|---|---|
| `test_algorithm.py` | 66 | Einheiten des Kerns an Mini-Instanzen: Zufall, Knotenzahlen, Handbeispiele in Brüchen, Erweiterte Form, Statistik |
| `test_oracle_baum_verzweigung.py` | 32 | Orakel: Erweiterte Form gegen DP und `scipy.linprog`, DP gegen Aufzählung, Fixkosten-MIP, NZ ≥ MS ≥ WS, Spearman gegen scipy |
| `test_claims.py` | 28 | jede Zahl der README und der App, Kriterien K1 bis K6, Tabellen der README Zeile für Zeile |
| `test_app.py` | 25 | AppTest: Standardansicht, alle Experimente, Regler, Presets |
| `test_layout.py` | 25 | Regler, Presets, Permalink, fester Kopf |
| `test_verdicts.py` | 23 | Verdikte und Formatierung |
| `test_modul_frisch.py` | 16 | Neuladen der Hilfsmodule |
| `test_presets.py` | 13 | Presets gegen Regler und Tabellen |
| `test_edge_cases.py` | 12 | Randfälle |
| `test_frozen_tables.py` | 11 | Aufbau der eingefrorenen Tabellen, Nachrechnen einzelner Zellen |
| `test_live.py` | 8 | Live-Rechnungen |
| `test_copies.py` | 4 | eigene Kopien gemeinsamer Module gegen die Vorlage |
| `test_app_smoke.py` | 3 | Rauchtest der App |
| `test_footer.py` | 2 | Fußzeile |
| `test_runtime_imports.py` | 1 | Importe der Laufzeit-Abhängigkeiten |

Kein Test hängt an einer Laufzeit. `tools/bve_make_tables.py --check` (alles neu rechnen) gehört nicht zur Suite.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App: sechs Experimente, Grenzen, 📐-Formulierung |
| `bve_scenario.py` | Vehikel: Instanzgenerator, Nachfrageverteilung, Pfade, Instanzfamilien (Menge 1 bis 3) |
| `bve_tree.py` | Szenariobäume: Knotenzahlen, Form bei festem Budget, Ziehen, voller Baum, Fächer |
| `bve_ef.py` | Erweiterte Form als ein LP (`highspy`), auch mit Fixkosten (MIP) |
| `bve_dp.py` | exakte DP (Wahrheit), auch mit Fixkosten; Simulation der exakten Politik |
| `bve_policy.py` | Fortsetzungen nächster Knoten und frisch |
| `bve_nz.py` | Neuplanung zweistufig, mehrstufige Lösung, Wait-and-see (Experiment 1) |
| `bve_measure.py` | Messung einer Zelle (dieselben Funktionen für Tabellen und Live-Rechnung) |
| `bve_stats.py` | Mittel mit Standardfehler, Ränge, Spearman |
| `bve_tables.py` | Lesen und Auswerten der eingefrorenen Tabellen |
| `bve_live.py` | Live-Rechnungen der Experimente |
| `bve_evaluation.py` | Einstellungen, Zusammenfassungen, alle Verdikte |
| `bve_hand.py` | Handbeispiele in Brüchen (Winzbestand, Fixkosten-Gegenfall, Nested Distance) |
| `bve_rng.py`, `bve_draw.py` | SplitMix64 (unveränderte Kopie der Vorlage) und Blockziehung |
| `bve_constants.py`, `bve_presets.py`, `bve_layout.py`, `bve_visualization.py`, `modul_frisch.py` | Regler und Presets, Permalink, fester Kopf, Abbildungen, Neuladen der Hilfsmodule |
| `data/bve_tables.json` | eingefrorene Messung |
| `tools/bve_make_tables.py` | erzeugt die Tabellen (`--teile`, `--check`), mit den vorab festgelegten Kriterien im Kopf |
| `tests/` | Kern, Handbeispiele, Orakel, Eigenschaften, Kopien, eingefrorene Tabellen, Aussagen, Verdikte, Live, Presets, Layout, App, Footer, Laufzeit-Importe |
| `requirements.txt` | Laufzeit: streamlit, numpy, pandas, plotly, highspy (fest gepinnt, 1.16.1) |
| `requirements-dev.txt` | Laufzeit plus pytest und scipy (Gegenprobe der LP-Werte und der Rangkorrelation) |
| `.github/workflows/tests.yml` | CI mit Python 3.12: Push, Pull Request, wöchentlicher Canary |

## Bewusst nicht umgesetzt

* **Szenarioreduktion und Momentenanpassung:** nicht gemessen; die Aussagen gelten nur für gezogene Bäume (mögliches eigenes Stück).
* **Andere Fortsetzungen** als nächster Knoten und frisch; **andere zweistufige Gegner** als NZ mit allen Pfaden (Mittelwertplan, Quantilplan, Stichproben-Varianten).
* **Ausbau-Instanzen** (unumkehrbare Schritte) und größere Fixkosten, mehr als 3 Ausprägungen je Stufe im Gegenfall, Lieferverzug über 1.
* **Mehrere Artikel oder Standorte:** das Sechs-Standorte-Beispiel (einmalige Kapazität, Nachfragevektor je Stufe) passt nicht als Vehikel; **nicht gemessen**, nur eine Überlegung.
* **Laufzeit als Befund:** Zeiten stehen nur als Wanduhr des jeweiligen Laufs in der Anzeige.
* **Schnittverfahren, Entscheidungsregeln und zeitkonsistente Risikomaße** gehören zu Nachbarstücken der Reihe (SDDP, Entscheidungsregel, Zeitkonsistenz); hier wird nur gesagt, dass der Baum wächst, nicht, dass er unbrauchbar wäre.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
python tools/bve_make_tables.py --check   # rechnet die eingefrorene Messung neu (lange)
```

Gebaut mit Streamlit, Plotly, numpy, pandas und HiGHS (`highspy`).

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Unsicherheit: von EVPI bis rollierend](https://sebastianhanisch.net/konzepte-optimierung-unsicherheit.html).
