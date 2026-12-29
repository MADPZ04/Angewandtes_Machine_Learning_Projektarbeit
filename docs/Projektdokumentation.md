# Projektdokumentation – Thema 1: Data-Centric ML

**Team:** Lennart Heine, Oliver Mann, Mergim Ademaj
**Stand:** 29.12.2026
**Aufgabe:** [docs/topic1_datacentric_ml.md](topic1_datacentric_ml.md), Präzisierungen in [docs/team_01/LIESMICH.md](team_01/LIESMICH.md)

Alle Tabellen und Abbildungen stammen vom Stand des Repositorys vom 29.12.2026: Ablation aus [run_pipeline.py](../run_pipeline.py), Precision und Recall aus [evaluation.py](../evaluation.py) (jeweils drei Seeds, Rohwerte in [results/](../results/)), Abbildungen aus [plots.py](../plots.py).

---

## 1. Problembeschreibung

Gegeben ist eine absichtlich beschädigte Variante des Covertype-Datensatzes. Ziel ist eine Reinigungs-Pipeline `clean(df, schema) -> df`, die die Schäden **automatisch und ohne Referenzdaten** findet und behebt.

- **Problemtyp:** Klassifikation mit 7 Klassen (Waldbedeckungstyp `Cover_Type`).
- **Modell ist fix:** [docs/team_01/festes_modell.py](team_01/festes_modell.py), ein Mittel aus fünf LightGBM-Modellen (Seeds 0–4, je 80 % der Zeilen und Spalten). Verbessert werden darf nur an den Daten.
- **Metrik:** Macro-F1 auf den sauberen Labels der geheimen Bewertungsvariante.
- **Randbedingungen:** keine fest eingetragenen Spaltennamen, Zeilen-IDs oder Schwellwerte aus dem eigenen Datensatz; kein Internet; höchstens 10 Minuten auf einer CPU; Test-Zeilen dürfen weder entfernt noch umsortiert werden.

**Herausforderung:** Die Bewertung läuft auf einer geheimen Variante mit denselben Fehlerarten, aber anderen Fehlerraten und eventuell anderen Spalten. Jede Erkennung muss deshalb aus den Daten und aus `schema.json` abgeleitet werden, nicht aus unserem Datensatz.

## 2. Daten

| Punkt | Wert |
|---|---|
| Basis | Covertype (UCI Machine Learning Repository, Blackard & Dean) |
| Lizenz | Nutzung unbegrenzt erlaubt, wenn der Copyright-Hinweis (Jock A. Blackard, Colorado State University) erhalten bleibt, siehe [covtype.info](basic_dataset/covtype.info) |
| Train | 52 053 Zeilen, 57 Spalten (`row_id`, 55 Features, `Cover_Type`) |
| Test | 20 000 Zeilen, 56 Spalten (ohne Labels) |
| Schema | [docs/team_01/schema.json](team_01/schema.json): 11 numerische und 44 binäre Features |
| Echte NaN | keine (weder Train noch Test) |

Die Features sind 10 numerische Geländemerkmale (z. B. `Elevation`, `Hillshade_3pm`), 4 binäre `Wilderness_Area_*`-Spalten, 40 binäre `Soil_Type_*`-Spalten und eine zusätzliche numerische Spalte `Survey_ID`, die es im Original-Covertype nicht gibt.

**Klassenverteilung im Train** (stark unausgeglichen):

| Klasse | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Zeilen | 23 691 | 20 928 | 2 144 | 473 | 1 200 | 1 311 | 2 306 |
| Anteil | 45,5 % | 40,2 % | 4,1 % | 0,9 % | 2,3 % | 2,5 % | 4,4 % |

Da Macro-F1 jede Klasse gleich gewichtet, zählt Klasse 4 (473 Zeilen) genauso viel wie Klasse 1.

![Klassenverteilung in train.csv](../results/figures/klassenverteilung.png)

**So liest man die Abbildung:** Jeder Balken ist ein Waldtyp, die Höhe ist die Anzahl der Zeilen, darüber steht der Anteil am gesamten Train. Die Klassen 1 und 2 machen zusammen rund 86 % aus. Ein Modell, das nur diese beiden gut erkennt, hätte viele Treffer, aber einen schlechten Macro-F1. Deshalb sind die kleinen Klassen so wichtig.

### Zusammenhang der Features mit dem Waldtyp

![Zusammenhang der Features mit der Zielvariable](../results/figures/korrelation_zielvariable.png)

**Frage:** Welche Features verraten am meisten über den Waldtyp?

**So liest man die Abbildung:** Jeder Balken ist ein Feature, das stärkste steht oben. Die Länge ist das Korrelationsverhältnis η (eta). Es liegt immer zwischen 0 und 1:

- **0:** Das Feature ist in allen Waldtypen im Durchschnitt gleich. Allein über den Durchschnitt sagt es nichts über den Waldtyp aus.
- **1:** Innerhalb eines Waldtyps haben alle Zeilen denselben Wert, nur zwischen den Waldtypen gibt es Unterschiede.

**Was η misst, am Beispiel `Elevation`:** Die Höhen im Datensatz schwanken. Ein Teil davon kommt daher, dass manche Waldtypen typischerweise weiter oben wachsen als andere, der Rest sind Unterschiede innerhalb eines Waldtyps. η² ist der Anteil des ersten Teils an der gesamten Schwankung. Bei `Elevation` ist η = 0,58, also η² ≈ 0,34: Rund 34 % der Höhenunterschiede gehen auf Unterschiede zwischen den Waldtypen zurück. Passend dazu liegt die mittlere Höhe (Median) bei Klasse 7 bei 3 342 m, bei Klasse 1 bei 3 109 m und bei Klasse 3 nur bei 2 564 m.

**Warum nicht die übliche Pearson-Korrelation?** Sie braucht auf beiden Seiten Zahlen mit einer Reihenfolge. Die Klassen 1 bis 7 sind aber nur Namen für Waldtypen, Klasse 4 ist nicht „doppelt so viel“ wie Klasse 2. Mit anderer Nummerierung käme ein anderes Ergebnis heraus. η hängt nicht von der Nummerierung ab.

**Was wir daraus lernen:**

- `Elevation` ist mit Abstand das wichtigste einzelne Feature. Genau diese Spalte enthält die Einheitenfehler, im Test sogar bei 25 % der Zeilen.
- Auf Platz 2 folgt `Wilderness_Area_3` (0,41). Diese Spalte ist in Train und Test unterschiedlich verteilt und wird beim Oversampling angepasst.
- Die übrigen Features haben einzeln einen schwächeren Zusammenhang. Zusammen können sie trotzdem wichtig sein, denn η betrachtet jedes Feature für sich.

### Zusammenhang der numerischen Features untereinander

![Korrelation der numerischen Features](../results/figures/korrelation_features.png)

**Frage:** Welche Features enthalten ähnliche Informationen?

**So liest man die Abbildung:** Jedes Feld gehört zu zwei Features, einem in der Zeile und einem in der Spalte. Die Zahl ist die Pearson-Korrelation zwischen −1 und +1:

- **Nahe +1 (rot):** Ist der eine Wert groß, ist meist auch der andere groß.
- **Nahe −1 (blau):** Ist der eine Wert groß, ist der andere meist klein.
- **Nahe 0 (weiß):** kein linearer Zusammenhang.

Die Diagonale ist immer 1, weil dort jedes Feature mit sich selbst verglichen wird. Die Hälften über und unter der Diagonale sind gleich, es reicht also, eine davon anzusehen.

**Was wir daraus lernen:**

- **`Hillshade_9am` und `Hillshade_3pm` (−0,77):** Hillshade gibt an, wie hell ein Hang beleuchtet ist. Morgens steht die Sonne im Osten, nachmittags im Westen. Ein Hang, der morgens hell ist, liegt nachmittags eher im Schatten.
- **`Aspect` und Hillshade (−0,57 morgens, +0,63 nachmittags):** `Aspect` ist die Himmelsrichtung des Hangs und bestimmt, wann die Sonne darauf scheint.
- **Waagerechter und senkrechter Abstand zum Wasser (+0,61):** Wer weiter vom Wasser entfernt ist, liegt meist auch höher darüber.
- **`Elevation`** hängt mit keinem anderen numerischen Feature stark zusammen (höchstens 0,31). Ihre Information lässt sich also kaum durch andere Spalten ersetzen.

Kein Paar ist so stark korreliert, dass eine Spalte überflüssig wäre. Wir entfernen deshalb keine Spalte wegen ihrer Korrelation.

**Datengrundlage beider Abbildungen:** der reparierte Train ohne Oversampling und ohne Label-Prüfung (50 996 Zeilen). Kopierte Zeilen würden seltene Gruppen zu stark gewichten. Die Label-Prüfung entfernt Zeilen, die nicht zum Modell passen, und ließe den Zusammenhang stärker aussehen, als er ist. Umgekehrt schwächen die noch enthaltenen falschen Labels die Werte etwas ab. Ein Zusammenhang bedeutet außerdem nicht automatisch eine Ursache.

## 3. Gefundene Schäden und Nachweis

Die Tabelle zeigt, was die Pipeline selbst auf dem vollen Train und Test findet.

| Fehlerart | Befund Train | Befund Test | Nachweismethode |
|---|---|---|---|
| Einheitenfehler | 1 834 Zeilen in `Elevation` in Fuß statt Meter (Faktor 3,28084) | 4 998 Zeilen | Lücke in der oberen Wertehälfte + Verhältnis der Gruppen passt zu einem bekannten Faktor |
| Versteckte Fehlwerte | 2 294 × Platzhalter `-999` in `Hillshade_3pm` | 882 | Wert weit außerhalb Q1 − 3·IQR … Q3 + 3·IQR, häufig, Großteil der Ausreißer |
| Falsche Datentypen | 0 | 0 | Spalte laut Schema numerisch/binär, aber als Text gespeichert |
| Kategorische Textspalten | 0 | 0 | Spalte enthält Text statt Zahlen |
| Einzelne unmögliche Werte (discordant values) | 0 | 0 | mehr als 10·IQR außerhalb von Q1 … Q3, höchstens 1 % der Zeilen |
| Fehlende Labels | 0 | – | NaN oder leerer String in der Zielspalte |
| Duplikate | 1 057 Kopien in 1 040 Gruppen | – (Test wird nicht verändert) | gleiche Werte in allen Spalten außer `row_id` und id-ähnlichen Spalten |
| Falsche Labels | 985 widersprüchliche Gruppen (1 981 Zeilen) + 1 435 verdächtige Labels | – | gleiche Features mit verschiedenen Labels; 5-fache Kreuzvalidierung mit LightGBM |
| Leakage | `Survey_ID` | `Survey_ID` | id-ähnlich: mehr als 80 % eindeutige Werte (Survey_ID: 94 %) |
| Verteilungsunterschiede | `Wilderness_Area_3` 1,6 % vs. 6,3 %, `Soil_Type_5` 0,3 % vs. 1,1 %, `Soil_Type_9` 3,4 % vs. 5,6 % | (Referenz) | Anteil der Einsen pro binärer Spalte, Train gegen Test |

Auffällig: Der Anteil der Einheitenfehler ist im Test (25 %) viel höher als im Train (3,5 %). Ohne Umrechnung würde das Modell im Test auf ein Viertel der Zeilen mit unbekannten Höhenwerten treffen.

![Elevation vor und nach clean()](../results/figures/elevation_vorher_nachher.png)

**So liest man die Abbildung:** Waagerecht steht die Höhe, senkrecht die Anzahl der Zeilen mit dieser Höhe. Links sind die Rohdaten, rechts die Daten nach `clean()`, beide mit gleicher Achse. Links gibt es neben dem großen Berg um 3 000 m eine kleine Gruppe um 10 000. Das sind die Zeilen in Fuß: 3 000 m sind rund 9 800 Fuß. Die leere Lücke dazwischen nutzt `find_unit_errors` zur Erkennung. Rechts ist die Gruppe verschwunden, weil die Werte umgerechnet sind. Der linke Rand des grünen Bergs ist höher als vorher, weil das Oversampling Zeilen kleiner Klassen kopiert, die oft tiefer liegen.

### Nachweismethoden im Detail

Alle Funktionen liegen in [clean.py](../clean.py) im Abschnitt „error find“. Die Schwellwerte stehen dort als Konstanten und sind überwiegend relativ formuliert (Verhältnisse, Anteile, IQR), damit sie auf der geheimen Variante funktionieren.

- **`find_wrong_datatypes`:** Spalten, die laut Schema Zahlen enthalten, aber als Text gespeichert sind (z. B. `"6,5"`). Sie werden vor allen anderen Schritten umgewandelt, Zellen ohne Zahl werden zu NaN. In unseren Daten kommt das nicht vor.
- **`find_categorical_values`:** Spalten, die nach der Umwandlung immer noch Text enthalten. Sie werden One-Hot-kodiert. Maßgeblich sind die Kategorien aus dem Train, damit Train und Test dieselben Spalten haben. Spalten mit nur einem Wert oder freiem Text werden entfernt.
- **`find_unit_errors`:** Für jede numerische Spalte wird in der oberen Hälfte der Werte die größte Lücke auf Log-Skala gesucht (mindestens 0,25, also ca. 28 % Sprung). Passt das Median-Verhältnis der beiden Gruppen bis auf 5 % zu einem bekannten Faktor (Fuß/Meter, ×10, cm, mm) und liegt die umgerechnete obere Gruppe im Bereich der unteren, gilt die obere Gruppe als falsche Einheit.
- **`find_missing_values`:** echte NaN plus Platzhalter. Ein Platzhalter liegt außerhalb von 3·IQR, kommt mindestens 20-mal vor und macht mindestens die Hälfte der Ausreißer der Spalte aus. Einzelne seltene Ausreißer werden so nicht als Platzhalter gewertet. Zweite Regel: Ein negativer Wert, der mindestens 20-mal vorkommt, gilt auch innerhalb dieser Grenzen als Platzhalter, wenn die Spalte sonst keine negativen Werte enthält.
- **`find_discordant_values`:** einzelne Werte, die mehr als das Zehnfache des Interquartilsabstands (IQR) außerhalb von Q1 … Q3 liegen. Sie werden auf diese Grenze gekappt. Liegen mehr als 1 % der Zeilen so weit außerhalb, gilt das als eigene Gruppe und bleibt unverändert.
- **`find_duplicates`:** Vergleich aller Spalten außer `row_id` und id-ähnlichen Spalten (die Kopien unterscheiden sich nur dort). Das Label wird mitverglichen, es werden also nur echte Kopien gefunden.
- **`find_wrong_labels`:** zwei Arten. (1) Widersprüchliche Duplikate: gleiche Features, verschiedene Labels. (2) Verdächtige Labels: `cross_val_predict` mit LightGBM (5 Folds); ein Label ist verdächtig, wenn das Modell ihm weniger als 5 % gibt (strenge Variante, Standard). Die vorsichtige Variante (`strict=False`) verlangt zusätzlich mindestens 90 % für eine andere Klasse; sie übersieht deutlich mehr Fehler (siehe Abschnitt 5). Läuft erst nach der Reparatur von Einheiten und Fehlwerten, damit das Modell auf sauberen Features arbeitet.
- **`find_leakages`:** Spalten, in denen fast jeder Wert eindeutig ist (über 80 %). Eine echte Messung wiederholt ihre Werte (nächstes echtes Feature: 10 %).
- **`find_distributional_differences`:** binäre Spalten, deren Anteil in Train und Test um mindestens 0,5 Prozentpunkte **und** mindestens 25 % relativ zum Testanteil abweicht. Numerische Spalten werden nur gemeldet (Median-Abweichung ≥ 10 %), weil ein verschobener Median auch ein echter Unterschied der Gebiete sein kann.

## 4. Aufbau der Pipeline

Einstiegspunkt ist `clean()` in [clean.py](../clean.py) im Wurzelverzeichnis mit der vorgegebenen Schnittstelle:

```python
train_clean = clean(train, schema, test=test)            # Train bereinigen, Test nur zum Vergleich
test_clean  = clean(test, schema, train_clean=train_clean) # Test bereinigen, Train als Referenz
```

Über `skip` lassen sich einzelne Schritte abschalten (Liste aus `get_skip_list()`), das nutzt die Ablation. Mit `quiet=True` unterdrückt `clean()` die Protokollausgaben und meldet nur Start und Ende. Das Ergebnis bleibt gleich.

| Datei | Inhalt |
|---|---|
| [clean.py](../clean.py) | `find_*` (Erkennung, ändert nichts), `repair_*` (Reparatur anhand der Befunde) und `clean()` (Reihenfolge, Unterscheidung Train/Test) |
| [run_pipeline.py](../run_pipeline.py) | erzeugt `predictions.csv` (Wurzelverzeichnis und Kopie in `results/`), Validierungsscore und Ablation über drei Seeds |
| [evaluation.py](../evaluation.py) | baut bekannte Fehler ein und misst Precision/Recall, schreibt nach [results/](../results/) |
| [plots.py](../plots.py) | erzeugt alle Abbildungen in [results/figures/](../results/figures/) |
| [run_all.py](../run_all.py) | führt Tests, Pipeline, Bewertung und Abbildungen nacheinander aus |
| [tests/test_clean.py](../tests/test_clean.py) | 19 Tests, Ergebnisse im [Testreport](team_01/Testreport.md) |

Die Trennung in Finden und Reparieren hält die Schritte einzeln testbar.

### Train

Zuerst werden als Text gespeicherte Zahlen umgewandelt und Textspalten kodiert. Dann werden die Fehler gesucht (Ausreißer und falsche Labels erst direkt vor ihrer Reparatur) und in dieser Reihenfolge repariert:

1. **Duplikate:** Kopien entfernen, das erste Vorkommen bleibt.
2. **Einheitenfehler:** betroffene Zeilen durch den Faktor teilen (ganzzahlig runden, wenn die Spalte sonst ganzzahlig ist).
3. **Fehlwerte:** Platzhalter auf NaN setzen, dann mit dem Median (numerisch) bzw. häufigsten Wert (binär) füllen.
4. **Einzelne unmögliche Werte:** auf die Grenze der Spalte kappen.
5. **Fehlende Labels:** Zeilen entfernen (kein Raten von Labels).
6. **Falsche Labels:** erst jetzt suchen, dann alle Zeilen widersprüchlicher Gruppen und alle verdächtigen Zeilen entfernen. Labels werden nicht korrigiert, damit keine neuen Fehler durch falsche Korrekturen entstehen.
7. **Leakage:** id-ähnliche Spalten entfernen.
8. **Verteilungsunterschiede:** Oversampling (Ziehen mit Zurücklegen, fester Seed). Zuerst werden Zeilen mit Wert 1 in zu seltenen binären Spalten kopiert, bis der Testanteil erreicht ist (höchstens 50 % zusätzliche Zeilen pro Spalte). Danach wird jede Klasse auf mindestens 10 % der größten Klasse angehoben. Es werden nur Train-Zeilen kopiert, nie Test-Zeilen.

![Anteil der Einsen in train, test und train nach clean()](../results/figures/verteilung_train_test.png)

**So liest man die Abbildung:** Pro Spalte gibt es drei Balken mit dem Anteil der Zeilen, in denen die Spalte 1 ist: Rot ist der ursprüngliche Train, Blau der Test, Grün der Train nach `clean()`. Ziel ist, dass Grün möglichst nah an Blau liegt. Vorher war der Anteil im Train deutlich zu klein.

Die Abbildung zeigt aber auch eine Nebenwirkung: Nach beiden Teilschritten liegen die drei Spalten über dem Testanteil (z. B. `Wilderness_Area_3` 10,7 % statt 6,3 %). Das Anheben der kleinen Klassen kopiert Zeilen, in denen diese Spalten häufig 1 sind.

Ergebnis auf dem vollen Train: 52 053 → 47 580 Zeilen nach den Entfernungen, → 56 219 nach dem Oversampling, 56 statt 57 Spalten.

Die Zahl der reparierten Zeilen ist kleiner als die der gefundenen (z. B. 1 794 statt 1 834 bei `Elevation`), weil die Befunde auf den Rohdaten berechnet und Zeilen, die schon als Duplikat entfernt wurden, übersprungen werden.

### Test

Der Test hat keine Labels und muss alle Zeilen in derselben Reihenfolge behalten. Deshalb laufen nur Datentypen, Textspalten, Einheitenfehler, Fehlwerte, einzelne unmögliche Werte und Leakage:

- Fehlwerte werden mit den Werten aus `train_clean` gefüllt, nicht aus dem Test selbst.
- Entfernt werden genau die Spalten, die in `train_clean` fehlen, damit Train und Test dieselben Spalten haben.

`run_pipeline.py` prüft vor dem Schreiben von `predictions.csv`, dass Zeilenzahl und Reihenfolge der `row_id` mit `test.csv` übereinstimmen.

## 5. Validierung und Ablation

### Validierungsaufbau

`test.csv` hat keine Labels. Deshalb wird in `run_pipeline.py` ein Fünftel des Trains als Validierung zurückgehalten (rund 41 650 / 10 400 Zeilen). Die Ablation wiederholt das mit drei Seeds (42, 43, 44), also drei verschiedenen Aufteilungen:

- **stratifiziert:** jede Klasse ist in beiden Teilen,
- **gruppiert** (`StratifiedGroupKFold`): alle Kopien einer Duplikatgruppe landen im selben Teil. Sonst hätte das Modell eine Kopie der Validierungszeile schon gesehen, die Baseline wäre zu gut und das Entfernen von Duplikaten sähe schädlich aus.

Der Validierungsteil wird wie der Test behandelt: Features ohne Labels gehen durch `clean()`, die Labels dienen nur dem Score.

### Ablation (Macro-F1, Mittelwert ± Standardabweichung über 3 Seeds)

| Konfiguration | Macro-F1 | Δ zur Baseline | Train-Zeilen (Mittel) | Spalten |
|---|---|---|---|---|
| Baseline (keine Reparatur) | 0,5813 ± 0,0039 | – | 41 646 | 57 |
| nur Einheitenfehler | 0,5885 ± 0,0083 | +0,0073 ± 0,0095 | 41 646 | 57 |
| nur Fehlwerte | 0,5802 ± 0,0084 | −0,0010 ± 0,0044 | 41 646 | 57 |
| nur fehlende Labels | 0,5813 ± 0,0039 | ±0,0000 ± 0,0000 | 41 646 | 57 |
| nur Duplikate | 0,5780 ± 0,0044 | −0,0033 ± 0,0042 | 40 797 | 57 |
| nur falsche Labels | 0,5788 ± 0,0041 | −0,0024 ± 0,0010 | 39 054 | 57 |
| nur Leakage | 0,5683 ± 0,0078 | −0,0130 ± 0,0086 | 41 646 | 56 |
| nur Verteilungsunterschiede | 0,5856 ± 0,0056 | +0,0044 ± 0,0073 | 45 156 | 57 |
| kumuliert bis Einheitenfehler | 0,5885 ± 0,0083 | +0,0073 ± 0,0095 | 41 646 | 57 |
| kumuliert bis Fehlwerte | 0,5851 ± 0,0095 | +0,0038 ± 0,0106 | 41 646 | 57 |
| kumuliert bis fehlende Labels | 0,5851 ± 0,0095 | +0,0038 ± 0,0106 | 41 646 | 57 |
| kumuliert bis Duplikate | 0,5795 ± 0,0063 | −0,0018 ± 0,0060 | 40 797 | 57 |
| kumuliert bis falsche Labels | 0,5791 ± 0,0090 | −0,0022 ± 0,0088 | 38 222 | 57 |
| kumuliert bis Leakage | 0,5791 ± 0,0058 | −0,0022 ± 0,0067 | 38 222 | 56 |
| **alle Schritte** | **0,5991 ± 0,0052** | **+0,0179 ± 0,0059** | 43 464 | 56 |

![Ablation](../results/figures/ablation.png)

**So liest man die Abbildung:** Jeder Balken zeigt, wie stark sich Macro-F1 gegenüber den unreparierten Daten verändert. Rechts von der Nulllinie ist besser, links schlechter. Blau ist jeweils nur ein einzelner Schritt, Orange sind alle Schritte bis zu diesem zusammen. Die schwarzen Linien sind die Standardabweichung über die drei Seeds: Reicht die Linie über die Null, ist der Effekt nicht verlässlich, er könnte Zufall sein. Beim untersten Balken (alle Schritte) bleibt sie klar rechts von der Null.

Die Differenz wird pro Seed gegen die Baseline derselben Aufteilung berechnet. Tabelle und Rohwerte erzeugt `run_pipeline.py` (`RUN_ABLATION = True`). Falsche Datentypen, Textspalten und einzelne unmögliche Werte fehlen in der Tabelle, weil sie in unseren Daten nicht vorkommen.

### Güte der Erkennung mit eingebauten Fehlern

[evaluation.py](../evaluation.py) baut Fehler mit bekannter Position in saubere Daten ein und vergleicht sie mit den Befunden der `find_*`-Funktionen. Pro Lauf sind das je 300 Einheitenfehler, Platzhalter und Duplikate, 5 % falsche Labels und eine Leakage-Spalte. Gemessen wird mit den Seeds 0, 1 und 2 auf zwei Basen: 50 000 Zeilen des unbeschädigten Original-Covertype und unser mit `clean()` bereinigter Train.

Ergebnisse auf dem Original-Covertype (Mittelwert ± Standardabweichung über 3 Seeds):

| Fehlerart | Precision | Recall | F1 |
|---|---|---|---|
| Einheitenfehler | siehe Text | 0,333 ± 0,577 | 0,333 ± 0,577 |
| Platzhalter | 1,000 ± 0,000 | 1,000 ± 0,000 | 1,000 ± 0,000 |
| Duplikate | 1,000 ± 0,000 | 1,000 ± 0,000 | 1,000 ± 0,000 |
| Leakage | 1,000 ± 0,000 | 1,000 ± 0,000 | 1,000 ± 0,000 |
| Falsche Labels (streng, Standard) | 0,886 ± 0,002 | 0,827 ± 0,004 | 0,855 ± 0,001 |
| Falsche Labels (vorsichtig) | 0,899 ± 0,015 | 0,156 ± 0,006 | 0,266 ± 0,010 |

![Precision und Recall pro Fehlerart](../results/figures/fehlererkennung_precision_recall.png)

**So liest man die Abbildung:** Pro Fehlerart gibt es zwei Balken. **Precision** (blau) fragt: Wie viele der gemeldeten Stellen waren wirklich Fehler? **Recall** (orange) fragt: Wie viele der eingebauten Fehler wurden gefunden? 1,0 ist jeweils perfekt. Bei den falschen Labels sieht man den Unterschied der beiden Varianten: Beide liegen meist richtig, wenn sie etwas melden, aber die vorsichtige übersieht die meisten Fehler (Recall 0,16 statt 0,83).

- **Einheitenfehler:** Das Ergebnis hängt von der zufällig gewählten Spalte ab. In `Hillshade_Noon` wurden alle 300 Fehler gefunden, in `Vertical_Distance_To_Hydrology` und `Slope` keiner. Fehlalarme gab es nicht. In den CSV-Dateien und in der Abbildung steht trotzdem eine mittlere Precision von 0,333, weil Läufe ohne Fund dort mit 0 zählen. `Elevation`, die in unserem Datensatz betroffene Spalte, wurde nicht gezogen.
- **Falsche Labels:** Die strenge Variante findet rund fünfmal so viele Fehler bei fast gleicher Precision. Deshalb ist sie der Standard.
- **Zweite Basis:** Auf dem bereinigten Train ergeben sich ähnliche Werte (streng: Precision 0,914, Recall 0,814). Sie sind weniger aussagekräftig, weil diese Basis vorher mit derselben Label-Prüfung bereinigt wurde.
- **Nicht gemessen** sind falsche Datentypen, Textspalten, einzelne unmögliche Werte, Verteilungsunterschiede und fehlende Labels. Bis auf die fehlenden Labels sind sie durch Tests abgedeckt.

Strenge Label-Prüfung pro Klasse (Original-Covertype, Klasse vor dem Verfälschen):

| Klasse | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Precision | 0,965 | 0,978 | 0,856 | 0,242 | 0,246 | 0,632 | 0,581 |
| Recall | 0,827 | 0,840 | 0,814 | 0,826 | 0,736 | 0,692 | 0,836 |

In den seltenen Klassen 4 und 5 sind rund drei von vier Meldungen Fehlalarme.

### Fehleranalyse des Modells

![Confusion Matrix](../results/figures/confusion_matrix.png)

Die Matrix zeigt den Validierungsteil mit Seed 42 nach allen Schritten (Macro-F1 0,6042). So liest man sie: Links steht der Waldtyp laut Label, unten der vom Modell vorhergesagte, und jede Zeile ergibt zusammen 1. Auf der Diagonale stehen die richtigen Vorhersagen (dunkel = gut), alles daneben sind Verwechslungen. Beispiel: In Zeile 4, Spalte 1 steht 0,40, also hat das Modell 40 % der Zeilen mit Label 4 als Klasse 1 vorhergesagt.

- **Klassen 1 und 2** werden am häufigsten miteinander verwechselt: 27 % der Klasse 1 werden als 2 vorhergesagt, 20 % der Klasse 2 als 1.
- **Kleine Klassen** gehen oft in den großen Klassen 1 und 2 auf. Von Klasse 5 werden 41 % richtig erkannt, von Klasse 6 50 %.
- **Klasse 4** wird kaum erkannt (10 %). Sie hat im Validierungsteil nur 80 Zeilen, und im Train bleiben nach der Label-Prüfung nur wenige übrig.
- **Fehlerhafte Validierungslabels:** Die Labels stammen aus dem beschädigten Train. Ein Teil der scheinbaren Modellfehler sind deshalb vermutlich falsche Labels, besonders in den kleinen Klassen. Auf sauberen Labels dürfte der Score höher liegen.

## 6. Diskussion

**Was am meisten bringt.** Alle Schritte zusammen verbessern Macro-F1 um 0,0179 ± 0,0059, und zwar bei allen drei Seeds. Entscheidend ist die Kombination: Oversampling allein bringt nur 0,0044 ± 0,0073. Die Reparaturen davor bringen zusammen keinen messbaren Gewinn (−0,0022 ± 0,0067). Oversampling nach diesen Reparaturen erhöht den Score dagegen bei jedem Seed um rund 0,02 (0,5791 → 0,5991). Eine mögliche Erklärung (nicht geprüft): Ohne vorherige Reinigung werden auch fehlerhafte Zeilen vervielfacht.

**Einheitenfehler.** Die Umrechnung ist einzeln die beste Maßnahme (+0,0073), schwankt aber stark (± 0,0095) und hilft nur bei zwei von drei Seeds. Im echten Test ist der Nutzen vermutlich größer, weil dort 25 % der Zeilen betroffen sind statt rund 3,5 %.

**Falsche Labels.** Einzeln verschlechtert der Schritt den Score leicht (−0,0024 ± 0,0010), kumuliert ändert er fast nichts. Er entfernt auch richtige, aber schwierige Zeilen: Von 467 Zeilen der Klasse 4 nach dem Entfernen der Duplikate bleiben nur 48 übrig, die das Oversampling anschließend vervielfacht. Außerdem enthält auch der Validierungsteil falsche Labels, sodass ein Teil des Nutzens hier nicht messbar ist.

**Duplikate und Fehlwerte.** Beide Schritte bringen in der Validierung keinen messbaren Gewinn (−0,0033 ± 0,0042 und −0,0010 ± 0,0044). Bei den Fehlwerten wäre eine Alternative, die Platzhalter auf NaN zu setzen und nicht zu füllen, weil LightGBM NaN selbst verarbeiten kann.

**Warum Leakage hier negativ aussieht.** Das Entfernen von `Survey_ID` kostet in der Validierung einzeln 0,0130 ± 0,0086. Das ist erwartbar: Der Validierungsteil stammt aus dem Train, und dort trägt `Survey_ID` Label-Information. Im echten Test nehmen wir an, dass die Spalte nutzlos oder irreführend ist. Die Validierung kann diesen Effekt nicht abbilden, deshalb behalten wir den Schritt trotz negativer Zahl.

**Outlier, Encoding und Skalierung.** Extreme Werte werden nur als Einzelfälle gekappt, weil sie echte Messungen sein können. Textspalten werden bei Bedarf kodiert, kommen laut Schema aber nicht vor. Eine Skalierung ist umgesetzt (`repair_scaling`), aber nicht Teil von `clean()`, weil sie für das feste, baumbasierte Modell praktisch wirkungslos ist.

**Grenzen der Platzhalter-Erkennung.** Die zweite Regel greift nicht, sobald eine Spalte weitere negative Werte enthält. Umgekehrt kann sie echte, häufige negative Werte (z. B. `-1`) für Platzhalter halten. Unsere Daten sind davon nicht betroffen.

**Grenzen der Validierung.**
- Im Validierungsaufbau findet `find_distributional_differences` keine Unterschiede in binären Spalten, weil Train- und Validierungsteil aus derselben Verteilung stammen. Gemessen wird dort nur das Klassen-Oversampling, nicht der Ausgleich zum echten Test.
- Ebenso sind Einheitenfehler im Validierungsteil so häufig wie im Train (ca. 3 %), im echten Test aber 25 %. Der Nutzen der Umrechnung ist auf dem Test vermutlich größer als hier gemessen.
- Die Unterschiede sind klein, und bei den meisten Einzelschritten ist die Streuung größer als der Effekt. Drei Seeds reichen nicht, um solche Effekte sicher zu belegen.

## 7. Reproduzierbarkeit

```bash
pip install -r requirements.txt
python run_pipeline.py      # predictions.csv, Score, Ablation mit 3 Seeds
python evaluation.py        # Precision/Recall mit eingebauten Fehlern
python plots.py             # Abbildungen (liest die CSV-Dateien aus results/)
python tests/test_clean.py  # Tests
python run_all.py           # alles nacheinander, etwa 5 Minuten
```

- Versionen wie bei der Bewertung (Python 3.11, numpy 2.2, pandas 2.3, scikit-learn 1.7, lightgbm 4.7), siehe [requirements.txt](../requirements.txt).
- Feste Seeds: Validierungssplits 42, 43 und 44, Kreuzvalidierung und Oversampling Seed 0, festes Modell Seeds 0–4, eingebaute Fehler Seeds 0–2.
- `run_pipeline.py` schreibt `predictions.csv` (Spalten `row_id,label`, 20 000 Zeilen), gibt den Validierungsscore aus und schreibt die Ablation nach `results/ablation_summary.csv` und `results/ablation_per_seed.csv`. Laut Vorgabe liegt `predictions.csv` im Wurzelverzeichnis, eine Kopie liegt in `results/`.

## 8. Team und KI-Nutzung

- Rollen und Beiträge: [CONTRIBUTIONS.md](../CONTRIBUTIONS.md)
- KI-Nutzung: [AI_USAGE.md](../AI_USAGE.md)
- Code-Konventionen: [docs/CodingGuidelines.md](CodingGuidelines.md)

## 9. Limitationen und Ausblick

- **Einheitenfehler:** Die Erkennung braucht eine klare Lücke zwischen den Wertegruppen und versagt deshalb in manchen Spalten. Ein Test über alle numerischen Spalten würde zeigen, in welchen.
- **Platzhalter:** Die Regel für negative Werte sollte auch mit mehreren negativen Werten in einer Spalte umgehen und den Abstand zum normalen Bereich prüfen.
- **Seltene Klassen:** Eine Obergrenze pro Klasse bei der Label-Prüfung würde verhindern, dass kleine Klassen fast vollständig entfernt werden.
- **Oversampling:** Spalten und Klassen könnten gemeinsam statt nacheinander ausgeglichen werden, damit die Spaltenanteile nicht über den Testanteil steigen.
- **Validierung:** Mehr Seeds und ein Validierungsteil mit sauberen Labels würden kleine Effekte besser sichtbar machen.
