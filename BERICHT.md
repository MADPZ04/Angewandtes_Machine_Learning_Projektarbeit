# Bericht: Data-Centric ML – Rettung des beschädigten Covertype-Datensatzes

**Team 01:** Mergim Ademaj, Lennart Heine, Oliver Mann
**Kurs:** Angewandtes Machine Learning, WS 2026/27
**Stand:** 30.12.2026

## Zusammenfassung

Ziel des Projekts war es, einen absichtlich beschädigten Ausschnitt des Covertype-Datensatzes so zu bereinigen, dass ein fest vorgegebenes LightGBM-Modell bessere Vorhersagen liefert. Am Modell selbst durfte nichts verändert werden, verbessert werden durften nur die Daten. Unsere Pipeline in `clean.py` erkennt und repariert sechs Fehlerarten: Duplikate, Werte in falscher Einheit (Fuß statt Meter), Platzhalterwerte (-999), falsche Labels, eine Leakage-Spalte und Verteilungsunterschiede zwischen Trainings- und Testdaten. Ein Test mit selbst eingebauten Fehlern zeigt, dass Duplikate, Platzhalter und Leakage vollständig gefunden werden und falsche Labels zu etwa 83 %. Einheitenfehler werden dagegen nur in manchen Spalten erkannt. Der Macro-F1 auf unserer Validierung steigt von 0,5813 ohne Bereinigung auf 0,5991 mit allen Schritten (Mittelwert über 3 Seeds).

## 1. Datensatz und vermutete Schadensbilder

### 1.1 Der Datensatz

Grundlage ist der bekannte Covertype-Datensatz des UCI Machine Learning Repository (Blackard & Dean, Colorado State University). Laut `docs/basic_dataset/covtype.info` ist die Nutzung unbegrenzt erlaubt, solange der Copyright-Hinweis für Jock A. Blackard und die Colorado State University erhalten bleibt. Jede Zeile beschreibt ein 30 × 30 m großes Waldstück im Roosevelt National Forest in Colorado (USA). Vorherzusagen ist der Waldtyp (`Cover_Type`) aus kartografischen Merkmalen.

Wir haben zwei Dateien erhalten:

| Datei | Zeilen | Spalten | Labels |
|---|---|---|---|
| `train.csv` | 52.053 | 57 | ja (`Cover_Type`) |
| `test.csv` | 20.000 | 56 | nein |

Laut `schema.json` gibt es neben der ID-Spalte `row_id` und dem Ziel `Cover_Type` folgende Merkmale:

- **10 numerische Geländemerkmale:** Höhe (`Elevation`), Himmelsrichtung (`Aspect`), Steigung (`Slope`), Abstände zu Wasser, Straßen und Brandstellen sowie die Helligkeit zu drei Uhrzeiten (`Hillshade_9am`, `Hillshade_Noon`, `Hillshade_3pm`)
- **44 binäre Spalten:** 4 Schutzgebiete (`Wilderness_Area_0` bis `_3`) und 40 Bodentypen (`Soil_Type_0` bis `_39`), jeweils mit genau einer 1 pro Zeile
- **`Survey_ID`:** eine Vermessungsnummer, die im Originaldatensatz nicht vorkommt

Die sieben Waldtypen sind sehr ungleich verteilt:

| Klasse | Waldtyp | Zeilen in train.csv | Anteil |
|---|---|---|---|
| 1 | Fichte/Tanne | 23.691 | 45,5 % |
| 2 | Küstenkiefer | 20.928 | 40,2 % |
| 3 | Gelbkiefer | 2.144 | 4,1 % |
| 4 | Pappel/Weide | 473 | 0,9 % |
| 5 | Espe | 1.200 | 2,3 % |
| 6 | Douglasie | 1.311 | 2,5 % |
| 7 | Krummholz | 2.306 | 4,4 % |

![Abbildung 1: Klassenverteilung in train.csv](results/figures/klassenverteilung.png)

*Abbildung 1: Anzahl der Zeilen pro Waldtyp in `train.csv`, darüber der Anteil am gesamten Train.*

Diese Ungleichverteilung ist für die Bewertung wichtig. Gemessen wird mit Macro-F1, also dem einfachen Mittelwert der F1-Werte aller sieben Klassen. Die kleinste Klasse mit 473 Zeilen zählt damit genauso viel wie die größte mit 23.691.

### 1.2 Vermutete Schadensbilder

Bei der explorativen Analyse sind uns folgende Auffälligkeiten aufgefallen:

| Fehlerart | Beobachtung | train.csv | test.csv |
|---|---|---|---|
| Duplikate | identische Zeilen, inklusive Label | 1.057 Kopien in 1.040 Gruppen | – |
| Falsche Einheit | `Elevation`-Werte zwischen etwa 6.200 und 12.300. In Colorado gibt es keine Waldstücke auf dieser Höhe, geteilt durch 3,28084 (Fuß → Meter) ergeben sich plausible Werte | 1.834 | 4.998 |
| Platzhalter | der Wert -999 in `Hillshade_3pm`, obwohl die Spalte nur Werte von 0 bis 255 annehmen kann | 2.294 | 882 |
| Falsche Labels | Gruppen mit identischen Merkmalen, aber unterschiedlichem Waldtyp, sowie Zeilen, deren Label laut Modell sehr unwahrscheinlich ist | 985 widersprüchliche Gruppen | – |
| Leakage | `Survey_ID` ist in fast jeder Zeile anders (48.658 verschiedene Werte), verrät im Train aber etwas über das Label | 1 Spalte | 1 Spalte |
| Verteilungsunterschied | einzelne Gebiete und Bodentypen sind im Test deutlich häufiger als im Train | `Wilderness_Area_3`: 1,6 % | 6,3 % |

Leere Zellen, kaputte Binärspalten oder Zeilen mit mehreren angehakten Bodentypen haben wir nicht gefunden.

Ein starkes Indiz für das Ausmaß des Label-Rauschens liefert der Vergleich mit dem Originaldatensatz (`docs/basic_dataset/covtype.data.gz`). Dort kommt Pappel/Weide (Klasse 4) ausschließlich im Schutzgebiet `Wilderness_Area_3` vor, alle 2.747 Zeilen. In unserer `train.csv` liegen nur 77 der 473 Pappel-Zeilen in diesem Gebiet. Die übrigen 396 sind sehr wahrscheinlich falsch gelabelt. Weil zufällige Label-Fehler etwa gleich viele Zeilen jeder Klasse treffen, fallen sie bei kleinen Klassen besonders stark ins Gewicht. Diese Erkenntnis nutzen wir nur zur Einordnung. In `clean.py` ist sie bewusst nicht als feste Regel eingebaut, weil die Pipeline auch auf einer unbekannten Variante des Datensatzes funktionieren muss.

## 2. Nachweismethoden ohne Referenzdaten

Für die Bereinigung haben wir keine saubere Vergleichsversion der Daten. Jede Fehlerart muss deshalb allein aus den Daten erkannt werden. Damit `clean.py` auch auf einer unbekannten Variante des Datensatzes funktioniert, verwenden wir keine festen Spaltennamen und keine festen Werte aus unseren Daten. Welche Spalten es gibt und welchen Typ sie haben, entnimmt die Pipeline ausschließlich `schema.json`. Für jede Fehlerart gibt es eine `find_…`-Funktion, die die Fehler nur meldet, und eine passende `repair_…`-Funktion (Kapitel 3).

### 2.1 Duplikate

Zwei Zeilen gelten als Duplikat, wenn sie in allen Spalten übereinstimmen, einschließlich des Labels. Ausgenommen sind nur die ID-Spalte und ID-ähnliche Spalten wie `Survey_ID`, weil sich die Kopien genau dort unterscheiden. Die erste Zeile einer Gruppe bleibt erhalten, alle weiteren gelten als Kopie. Gruppen mit gleichen Merkmalen, aber unterschiedlichem Label werden hier bewusst nicht gezählt. Sie sind ein Hinweis auf falsche Labels (2.4).

### 2.2 Werte in falscher Einheit

Wenn ein Teil einer Spalte in einer anderen Einheit gespeichert ist, zerfallen die Werte in zwei Gruppen, zwischen denen ein leerer Bereich liegt. Die Funktion sortiert die obere Hälfte der Werte und sucht die größte Lücke zwischen zwei benachbarten Werten. Gemessen wird diese Lücke auf logarithmischer Skala, also als Verhältnis. Eine Spalte gilt als verdächtig, wenn

1. der nächste Wert nach der Lücke mindestens etwa 28 % größer ist (logarithmischer Abstand ≥ 0,25),
2. das Verhältnis der Mediane beider Gruppen höchstens etwa 5 % von einem bekannten Umrechnungsfaktor abweicht (Fuß/Meter 3,28084, ×10, ×100, ×1000) und
3. die obere Gruppe nach der Umrechnung im Wertebereich der unteren Gruppe liegt.

In unseren Daten erfüllt nur `Elevation` diese Bedingungen (logarithmischer Abstand 0,48, bei allen anderen Spalten höchstens 0,15).

![Abbildung 2: Elevation vor und nach clean()](results/figures/elevation_vorher_nachher.png)

*Abbildung 2: Verteilung von `Elevation` in `train.csv`, links roh, rechts nach `clean()`. Links liegt neben dem großen Berg eine kleine Gruppe um 10.000, das sind die Werte in Fuß. Rechts ist sie nach der Umrechnung verschwunden.*

Die Methode hat eine klare Grenze: Sie findet Einheitenfehler nur dann, wenn eine sichtbare Lücke zwischen den beiden Gruppen entsteht. Überlappen die umgerechneten Werte mit den echten, zum Beispiel weil die Spalte bei 0 beginnt und weit streut, bleibt der Fehler unentdeckt. Wie sich das auswirkt, zeigt Kapitel 4.

### 2.3 Fehlende Werte und Platzhalter

Echte leere Zellen (NaN) werden direkt gezählt. Versteckte Platzhalter wie -999 erkennen wir in numerischen Spalten mit zwei Regeln:

- **Ausreißer-Regel:** Ein Wert liegt außerhalb von Q1 − 3·IQR bis Q3 + 3·IQR, kommt mindestens 20-mal vor und macht mindestens die Hälfte aller Ausreißer der Spalte aus. Einzelne seltene Ausreißer gelten so nicht als Platzhalter.
- **Negativ-Regel:** Ein negativer Wert kommt mindestens 20-mal vor, während alle anderen Werte der Spalte nicht negativ sind. Diese Regel haben wir nach dem Fehler-Einbau-Test ergänzt, weil die Ausreißer-Regel -999 in Spalten mit großer Streuung (etwa Entfernungen) übersah.

In unseren Daten wird so -999 in `Hillshade_3pm` gefunden (2.294 Zeilen in train, 882 in test).

### 2.4 Falsche Labels

Falsche Labels erkennen wir auf zwei Wegen:

1. **Widersprüchliche Duplikate:** Zeilen mit identischen Merkmalen, aber unterschiedlichem Waldtyp. Mindestens eines der Labels muss falsch sein, welches, wissen wir nicht. In train.csv gibt es 985 solcher Gruppen mit zusammen 1.981 Zeilen.
2. **Modellbasierte Prüfung:** Mit einer 5-fachen Kreuzvalidierung (`cross_val_predict`, LightGBM) erhält jede Zeile Klassenwahrscheinlichkeiten von einem Modell, das genau diese Zeile beim Training nicht gesehen hat. Bekommt das eigene Label weniger als 5 % Wahrscheinlichkeit, gilt die Zeile als verdächtig (**strenge Variante**, Standard). ID-ähnliche Spalten werden dabei weggelassen, sonst würde das Modell über die Leakage-Spalte schummeln.

Zusätzlich gibt es eine **vorsichtige Variante**, die außerdem verlangt, dass eine andere Klasse mindestens 90 % bekommt. Ursprünglich war sie unser Standard. Der Fehler-Einbau-Test hat aber gezeigt, dass sie nur einen kleinen Teil der falschen Labels findet (Kapitel 4). Deshalb verwenden wir jetzt die strenge Variante.

### 2.5 Leakage

Eine Spalte gilt als ID-ähnlich und damit als Leakage-Kandidat, wenn mehr als 80 % ihrer Werte eindeutig sind (ohne ID, Target und Binärspalten). Eine solche Spalte kann in den Trainingsdaten zufällig mit dem Label zusammenhängen, liefert für neue Daten aber keine echte Information. Bei uns trifft das nur auf `Survey_ID` zu (48.658 verschiedene Werte bei 52.053 Zeilen). Allein mit `Survey_ID` trifft ein Modell in der Validierung etwa 52 % der Labels, während die bloße Wahl der häufigsten Klasse nur 46 % erreicht. Die Spalte verrät also tatsächlich etwas über das Label.

### 2.6 Verteilungsunterschiede zwischen Train und Test

Die Testdaten haben keine Labels, ihre Merkmale können wir aber mit denen der Trainingsdaten vergleichen. Für jede Binärspalte vergleichen wir den Anteil der Einsen. Eine Spalte gilt als unterschiedlich verteilt, wenn sich die Anteile um mindestens 0,5 Prozentpunkte **und** um mindestens 25 % des Testanteils unterscheiden. Beide Schwellen sind relativ, damit sie nicht an unsere Daten gebunden sind. Betroffen sind unter anderem `Wilderness_Area_3` (1,6 % → 6,3 %), `Soil_Type_5` (0,3 % → 1,1 %) und `Soil_Type_9` (3,4 % → 5,6 %). Numerische Spalten melden wir nur, wenn ihr Median um mindestens 10 % abweicht, repariert werden sie nicht. Ein verschobener Median kann auch einen echten Unterschied zwischen den Gebieten widerspiegeln.

![Abbildung 3: Anteil der Einsen in train, test und train nach clean()](results/figures/verteilung_train_test.png)

*Abbildung 3: Anteil der Zeilen mit Wert 1 in den auffälligen Binärspalten: Train roh (rot), Test (blau) und Train nach `clean()` (grün).*

### 2.7 Weitere Prüfungen für unbekannte Datensätze

Die folgenden vier Fehlerarten kommen in unseren Daten nicht vor. Die Prüfungen laufen trotzdem bei jedem Aufruf von `clean()` mit, weil die geheime Bewertungsvariante sie enthalten kann.

- **Falsche Datentypen:** Laut `schema.json` müssen numerische und binäre Spalten Zahlen enthalten. Ist eine solche Spalte als Text gespeichert, zum Beispiel `"6,5"`, wandelt `find_wrong_datatypes` sie in Zahlen um. Zellen ohne Zahl werden zu fehlenden Werten (2.3).
- **Kategorische Textspalten:** Bleibt eine Spalte danach Text und hat sie mindestens zwei, aber nicht zu viele verschiedene Werte, gilt sie als Kategorie, zum Beispiel `"lehmig"` und `"sandig"`. `find_categorical_values` meldet sie, danach wird sie in eine 0/1-Spalte pro Kategorie zerlegt. Im Test gelten die Kategorien aus dem Train.
- **Einzelne unmögliche Werte:** Ein seltener Wert mehr als 10·IQR außerhalb von Q1 bis Q3, etwa `99999` in einer Spalte mit Werten um 200, gilt als Übertragungsfehler. `find_discordant_values` meldet ihn, und er wird auf die Grenze der Spalte gekappt. Häufige Extremwerte fallen dagegen unter die Platzhalter (2.3).
- **Fehlende Labels:** Zeilen mit leerer Zielspalte findet `find_missing_labels`. Sie werden im Train entfernt, das Label wird nicht geraten.

## 3. Aufbau der Pipeline in `clean.py`

### 3.1 Schnittstelle und Grundprinzip

Die gesamte Bereinigung steckt in einer Datei, `clean.py`, mit der vom Dozenten vorgegebenen Funktion `clean()`. Sie wird zweimal aufgerufen:

```python
train_clean = clean(train, schema, test=test)               # Train bereinigen, Test nur zum Vergleich
test_clean  = clean(test, schema, train_clean=train_clean)  # Test bereinigen, Train als Referenz
```

Ob gerade Train oder Test bereinigt wird, erkennt `clean()` daran, ob die Zielspalte aus `schema.json` vorhanden ist. Für jede Fehlerart gibt es zwei Funktionen: Eine `find_…`-Funktion sucht die Fehler und verändert nichts, eine `repair_…`-Funktion behebt genau die gefundenen Fehler. Diese Trennung hat zwei Vorteile: Jede Erkennung lässt sich einzeln testen, zum Beispiel mit eingebauten Fehlern (Kapitel 4), und jeder Schritt lässt sich einzeln abschalten. Dafür gibt es den optionalen Parameter `skip`, den die Ablation nutzt (Kapitel 5). Mit `quiet=True` unterdrückt `clean()` alle Protokollausgaben, das Ergebnis bleibt gleich.

### 3.2 Ablauf für die Trainingsdaten

Die Bereinigung der Trainingsdaten läuft in drei Phasen.

**Phase 1: Vorbereitung.** Zuerst werden Zahlen, die als Text gespeichert sind, in echte Zahlen umgewandelt (`find_wrong_datatypes`). Spalten, die danach immer noch Text enthalten, werden One-Hot-kodiert (`find_categorical_values`). Das passiert vor allem anderen, weil alle folgenden Schritte mit Zahlen rechnen.

**Phase 2: Fehler finden.** Anschließend suchen die `find_…`-Funktionen auf den noch unveränderten Daten nach Duplikaten, Einheitenfehlern, Platzhaltern, fehlenden Labels, Leakage und Verteilungsunterschieden zum Test. Zwei Erkennungen laufen bewusst erst später, direkt vor ihrer Reparatur (siehe Phase 3).

**Phase 3: Reparieren.** Die Reparaturen laufen in dieser festen Reihenfolge:

| Schritt | Was passiert |
|---|---|
| 1. Duplikate | Kopien werden entfernt, die erste Zeile jeder Gruppe bleibt erhalten. |
| 2. Einheitenfehler | Betroffene Werte werden durch den gefundenen Faktor geteilt, bei `Elevation` also durch 3,28084. Enthält die Spalte sonst nur ganze Zahlen, wird auch das Ergebnis gerundet. |
| 3. Fehlwerte | Platzhalter werden zuerst zu leeren Zellen gemacht und dann aufgefüllt: numerische Spalten mit dem Median, binäre Spalten mit dem häufigsten Wert. |
| 4. Einzelne unmögliche Werte | Werte mehr als 10·IQR außerhalb von Q1 bis Q3 werden auf diese Grenze gekappt. Sie werden erst jetzt gesucht, weil ein Wert in Fuß sonst fälschlich als unmöglicher Wert gelten würde. |
| 5. Fehlende Labels | Zeilen ohne Label werden entfernt. Ein geratenes Label würde dem Modell eine falsche Antwort beibringen. |
| 6. Falsche Labels | Erst jetzt läuft die Label-Prüfung, weil das Prüfmodell saubere Merkmale braucht. Entfernt werden alle Zeilen widersprüchlicher Gruppen und alle verdächtigen Zeilen. Labels werden nicht korrigiert, damit durch falsche Korrekturen keine neuen Fehler entstehen. |
| 7. Leakage | ID-ähnliche Spalten wie `Survey_ID` werden entfernt. |
| 8. Verteilungsunterschiede | Oversampling in zwei Teilschritten, beschrieben unten. |

Der Verteilungsausgleich steht bewusst am Ende. Er kopiert Zeilen, und diese Kopien sollen nicht mehr von den vorherigen Schritten geprüft oder entfernt werden.

**Der Verteilungsausgleich im Detail.** Es werden ausschließlich Zeilen der Trainingsdaten kopiert, nie Zeilen aus dem Test.

1. **Spalten:** Für jede binäre Spalte, die im Train seltener ist als im Test, werden Zeilen mit dem Wert 1 kopiert, bis der Anteil dem Test entspricht. Pro Spalte kommen höchstens 50 % der aktuellen Zeilenzahl hinzu, um Laufzeit und Overfitting zu begrenzen.
2. **Klassen:** Danach wird jede Klasse auf mindestens 10 % der größten Klasse angehoben. Grund ist die Bewertung mit Macro-F1: Dort zählt die kleinste Klasse genauso viel wie die größte.

Die Kopien werden mit einem festen Seed gezogen, damit gleiche Daten immer zu demselben Ergebnis führen.

**Ergebnis auf unserem Train:** 52.053 Zeilen → 47.580 nach den Entfernungen (1.057 Duplikate, 3.416 Zeilen mit falschen Labels) → 56.219 nach dem Oversampling. Die Zahl der Spalten sinkt von 57 auf 56, weil `Survey_ID` wegfällt. Von den 1.834 gefundenen Einheitenfehlern werden 1.794 umgerechnet. Die übrigen 40 lagen in Zeilen, die vorher schon als Duplikat entfernt wurden.

Abbildung 3 (Abschnitt 2.6) zeigt eine Nebenwirkung der zwei Teilschritte: Die angepassten Spalten liegen nach `clean()` über dem Testanteil, zum Beispiel `Wilderness_Area_3` mit 10,7 % statt 6,3 %. Die Ursache besprechen wir in Kapitel 6.

### 3.3 Ablauf für die Testdaten

Für die Testdaten gelten strengere Regeln. Sie haben keine Labels, und alle 20.000 Zeilen müssen in derselben Reihenfolge erhalten bleiben. Deshalb laufen nur die Schritte, die Werte verändern, aber keine Zeilen entfernen oder hinzufügen:

- Datentypen und Textspalten. Bei der Kodierung gelten die Kategorien aus dem Train, damit beide dieselben Spalten bekommen.
- Einheitenfehler. Im Test sind 4.998 Zeilen betroffen, also 25 %.
- Fehlwerte. Die Füllwerte stammen aus `train_clean`, nie aus dem Test selbst. Sonst würde die Bereinigung aus den Testdaten lernen.
- Einzelne unmögliche Werte.
- Leakage. Entfernt werden genau die Spalten, die in `train_clean` fehlen, damit Train und Test dieselben Spalten haben.

Duplikate, fehlende und falsche Labels sowie das Oversampling entfallen im Test vollständig.

### 3.4 Eigenschaften der Pipeline

- **Keine festen Werte aus unseren Daten:** Spaltennamen und Spaltentypen kommen ausschließlich aus `schema.json`. Die Schwellwerte sind als Konstanten am Anfang von `clean.py` gesammelt und überwiegend relativ formuliert, also als Verhältnisse, Anteile oder Vielfache des IQR.
- **Reproduzierbar:** Alle Zufallsschritte verwenden feste Seeds. Die Label-Prüfung und das Oversampling nutzen Seed 0.
- **Laufzeit:** Train und Test zusammen brauchen etwa 22 Sekunden, das Limit liegt bei 10 Minuten. Die meiste Zeit kostet die Label-Prüfung mit ihrer 5-fachen Kreuzvalidierung.
- **Nicht eingebunden:** Eine Standardisierung der numerischen Spalten ist als `repair_scaling` vorhanden, läuft in `clean()` aber nicht mit. Das feste Modell besteht aus Entscheidungsbäumen, und für die ist es egal, ob eine Spalte in Metern oder als standardisierter Wert vorliegt. Die Vorhersage bleibt gleich.

## 4. Fehlerinjektion und Messung von Precision/Recall

### 4.1 Ziel und Aufbau

In den echten Daten wissen wir nicht, welche Zeilen wirklich fehlerhaft sind. Ob eine Erkennung gut funktioniert, lässt sich dort also nicht messen. Deshalb bauen wir in `evaluation.py` selbst Fehler an bekannten Stellen in saubere Daten ein und prüfen, ob die `find_…`-Funktionen aus `clean.py` genau diese Stellen finden.

Pro Durchlauf werden eingebaut:

| Fehlerart | Was eingebaut wird |
|---|---|
| Einheitenfehler | 300 Werte einer zufällig gewählten numerischen Spalte werden mit 3,28084 multipliziert (Meter → Fuß) |
| Platzhalter | 300 Werte einer anderen numerischen Spalte werden auf -999 gesetzt |
| Duplikate | 300 Zeilen werden kopiert und mit neuer `row_id` angehängt |
| Falsche Labels | 5 % der Labels werden auf eine zufällige andere Klasse gesetzt |
| Leakage | eine neue Spalte, deren Werte fast alle verschieden sind, die aber das Label verrät |

Die Fehler überschneiden sich nicht, jede Zeile bekommt höchstens einen Fehler. Gemessen wird mit drei Seeds (0, 1 und 2), also drei verschiedenen Zufallsauswahlen.

Wir verwenden zwei saubere Basen:

1. **Original-Covertype** (Hauptergebnis): 50.000 zufällige Zeilen des unbeschädigten Originaldatensatzes. Hier wissen wir sicher, dass vor dem Einbau keine Fehler vorhanden waren.
2. **Bereinigte `train.csv`** (zum Vergleich): unser Train nach `clean()`, ohne Oversampling.

Bewertet wird mit zwei Kennzahlen:

- **Precision:** Wie viele der gemeldeten Stellen waren wirklich eingebaute Fehler?
- **Recall:** Wie viele der eingebauten Fehler wurden gefunden?

Beide liegen zwischen 0 und 1, und 1 ist perfekt.

### 4.2 Ergebnisse

Original-Covertype, Mittelwert ± Standardabweichung über 3 Seeds:

| Fehlerart | Precision | Recall | F1 |
|---|---|---|---|
| Einheitenfehler | siehe Text | 0,33 ± 0,58 | 0,33 ± 0,58 |
| Platzhalter | 1,00 ± 0,00 | 1,00 ± 0,00 | 1,00 ± 0,00 |
| Duplikate | 1,00 ± 0,00 | 1,00 ± 0,00 | 1,00 ± 0,00 |
| Leakage | 1,00 ± 0,00 | 1,00 ± 0,00 | 1,00 ± 0,00 |
| Falsche Labels, streng (Standard) | 0,89 ± 0,00 | 0,83 ± 0,00 | 0,86 ± 0,00 |
| Falsche Labels, vorsichtig | 0,90 ± 0,02 | 0,16 ± 0,01 | 0,27 ± 0,01 |

![Abbildung 4: Precision und Recall pro Fehlerart](results/figures/fehlererkennung_precision_recall.png)

*Abbildung 4: Precision (blau) und Recall (orange) pro eingebauter Fehlerart, Mittelwert und Standardabweichung über 3 Seeds.*

**Platzhalter, Duplikate und Leakage** werden in allen Durchläufen vollständig und ohne Fehlalarm gefunden. Allerdings sind die eingebauten Fehler hier eindeutig: exakte Kopien, ein einheitlicher Platzhalter und eine Spalte, die fast nur aus verschiedenen Werten besteht. Schwierigere Varianten, etwa mehrere verschiedene Platzhalter in einer Spalte, haben wir nicht getestet.

**Einheitenfehler** zeigen die Grenze der Methode aus 2.2. Das Ergebnis hängt davon ab, welche Spalte zufällig gezogen wird:

| Seed | Spalte | gefunden |
|---|---|---|
| 0 | `Hillshade_Noon` | alle 300 |
| 1 | `Vertical_Distance_To_Hydrology` | keiner |
| 2 | `Slope` | keiner |

`Hillshade_Noon` hat einen engen Wertebereich, nach der Umrechnung entsteht deshalb eine deutliche Lücke. Bei `Slope` und `Vertical_Distance_To_Hydrology` überlappen die umgerechneten Werte mit den echten, es gibt keine Lücke, und der Fehler bleibt unentdeckt. Fehlalarme gab es in keinem Durchlauf. Die Precision von 0,33 in der Tabelle der CSV-Dateien kommt nur daher, dass Durchläufe ohne jede Meldung mit 0 gezählt werden. `Elevation`, die in unseren Daten tatsächlich betroffene Spalte, wurde zufällig nicht gezogen.

**Falsche Labels** sind die wichtigste Messung, weil wir hier zwischen zwei Varianten entscheiden mussten. Beide liegen meistens richtig, wenn sie eine Zeile melden (Precision um 0,9). Die vorsichtige Variante findet aber nur 16 % der falschen Labels, die strenge dagegen 83 %. Sie findet also rund fünfmal so viele bei fast gleicher Precision. Deshalb ist die strenge Variante unser Standard.

### 4.3 Falsche Labels pro Klasse

Die Gesamtwerte verdecken einen wichtigen Unterschied zwischen den Klassen. Die Tabelle zeigt die strenge Variante auf dem Original-Covertype, aufgeteilt nach der Klasse vor dem Verfälschen:

| Klasse | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Precision | 0,97 | 0,98 | 0,86 | 0,24 | 0,25 | 0,63 | 0,58 |
| Recall | 0,83 | 0,84 | 0,81 | 0,83 | 0,74 | 0,69 | 0,84 |

Der Recall ist in allen Klassen ähnlich hoch. Die Precision bricht bei den seltenen Klassen 4 und 5 aber ein: Dort sind rund drei von vier Meldungen Fehlalarme. Die Label-Prüfung entfernt in kleinen Klassen also viele korrekte Zeilen. Welche Folgen das für unsere Daten hat, besprechen wir in Kapitel 6.

### 4.4 Vergleich mit der zweiten Basis

Auf der bereinigten `train.csv` ergeben sich sehr ähnliche Werte, zum Beispiel für die strenge Label-Prüfung eine Precision von 0,91 und ein Recall von 0,81. Diese Werte sind allerdings etwas geschönt. Die Basis wurde vorher mit derselben Label-Prüfung bereinigt, schwierige Zeilen sind also schon entfernt, was die Erkennung erleichtert. Als Hauptergebnis verwenden wir deshalb das Original-Covertype.

### 4.5 Nicht gemessen

Falsche Datentypen, Textspalten, einzelne unmögliche Werte, fehlende Labels und Verteilungsunterschiede haben wir nicht mit eingebauten Fehlern geprüft. Die ersten drei sind durch Tests in `tests/test_clean.py` abgedeckt. Verteilungsunterschiede lassen sich so nicht prüfen, weil es dafür einen zweiten, absichtlich verschobenen Datensatz bräuchte.

## 5. Ablation

### 5.1 Validierungsaufbau

Die Testdaten haben keine Labels, der Nutzen der Bereinigung lässt sich dort also nicht messen. Deshalb halten wir in `run_pipeline.py` ein Fünftel von `train.csv` als Validierung zurück: Rund 41.650 Zeilen dienen zum Lernen, rund 10.400 zum Prüfen. Die Aufteilung erfüllt zwei Bedingungen:

- **Stratifiziert:** Jeder Waldtyp ist in beiden Teilen gleich stark vertreten.
- **Gruppiert** (`StratifiedGroupKFold`): Alle Kopien einer Duplikatgruppe landen im selben Teil. Sonst hätte das Modell eine Kopie einer Prüfzeile schon beim Lernen gesehen. Die Baseline wäre dann zu gut, und das Entfernen von Duplikaten sähe schädlich aus.

Der Validierungsteil wird genau wie der Test behandelt: Er läuft ohne Labels durch `clean()`, mit dem bereinigten Lernteil als Referenz. Die Labels dienen nur zur Berechnung des Macro-F1 mit dem festen Modell (`fit_predict` und `macro_f1` aus `festes_modell.py`).

Jede Konfiguration messen wir mit drei Seeds (42, 43 und 44), also mit drei verschiedenen Aufteilungen. Die Differenz zur Baseline wird pro Seed berechnet, immer gegen die Baseline derselben Aufteilung. So misst sie den Effekt der Reparatur und nicht den Unterschied zwischen den Aufteilungen.

Gemessen werden 15 Konfigurationen:

- **Baseline:** keine Reparatur.
- **Einzeln:** genau ein Schritt aktiv, alle anderen abgeschaltet.
- **Kumuliert:** Die Schritte werden nacheinander dazugeschaltet und bleiben aktiv. Die letzte Zeile enthält alle Schritte, also die komplette Pipeline.

Innerhalb von `clean()` laufen die aktiven Schritte immer in der festen Reihenfolge aus 3.2. Falsche Datentypen, Textspalten und einzelne unmögliche Werte fehlen in der Tabelle, weil sie in unseren Daten nicht vorkommen (2.7).

### 5.2 Ergebnisse

Macro-F1 auf dem Validierungsteil, Mittelwert ± Standardabweichung über 3 Seeds:

| Konfiguration | Macro-F1 | Δ zur Baseline | Train-Zeilen | Spalten |
|---|---|---|---|---|
| Baseline (keine Reparatur) | 0,5813 ± 0,0039 | – | 41.646 | 57 |
| nur Einheitenfehler | 0,5885 ± 0,0083 | +0,0073 ± 0,0095 | 41.646 | 57 |
| nur Fehlwerte | 0,5802 ± 0,0084 | −0,0010 ± 0,0044 | 41.646 | 57 |
| nur fehlende Labels | 0,5813 ± 0,0039 | ±0,0000 ± 0,0000 | 41.646 | 57 |
| nur Duplikate | 0,5780 ± 0,0044 | −0,0033 ± 0,0042 | 40.797 | 57 |
| nur falsche Labels | 0,5788 ± 0,0041 | −0,0024 ± 0,0010 | 39.054 | 57 |
| nur Leakage | 0,5683 ± 0,0078 | −0,0130 ± 0,0086 | 41.646 | 56 |
| nur Verteilungsunterschiede | 0,5856 ± 0,0056 | +0,0044 ± 0,0073 | 45.156 | 57 |
| kumuliert bis Einheitenfehler | 0,5885 ± 0,0083 | +0,0073 ± 0,0095 | 41.646 | 57 |
| kumuliert bis Fehlwerte | 0,5851 ± 0,0095 | +0,0038 ± 0,0106 | 41.646 | 57 |
| kumuliert bis fehlende Labels | 0,5851 ± 0,0095 | +0,0038 ± 0,0106 | 41.646 | 57 |
| kumuliert bis Duplikate | 0,5795 ± 0,0063 | −0,0018 ± 0,0060 | 40.797 | 57 |
| kumuliert bis falsche Labels | 0,5791 ± 0,0090 | −0,0022 ± 0,0088 | 38.222 | 57 |
| kumuliert bis Leakage | 0,5791 ± 0,0058 | −0,0022 ± 0,0067 | 38.222 | 56 |
| **alle Schritte** | **0,5991 ± 0,0052** | **+0,0179 ± 0,0059** | 43.464 | 56 |

Die Spalte „Train-Zeilen“ zeigt den Mittelwert über die drei Seeds nach der Bereinigung. Daran sieht man, wie viele Zeilen ein Schritt entfernt oder durch Oversampling hinzufügt.

![Abbildung 5: Ablation](results/figures/ablation.png)

*Abbildung 5: Veränderung des Macro-F1 gegenüber der Baseline, einzeln und kumuliert. Die schwarzen Linien zeigen die Standardabweichung über 3 Seeds.*

### 5.3 Wie wir die Werte lesen

Entscheidend ist das Verhältnis von Δ zur Standardabweichung. Ist das Δ deutlich größer als seine Streuung, ist der Effekt verlässlich. Ist es kleiner, kann er Zufall sein, das heißt, er hängt davon ab, welche Zeilen in der Validierung landen.

**Verlässliche Effekte:**

- **Alle Schritte zusammen** verbessern den Macro-F1 um 0,0179 ± 0,0059, von 0,5813 auf 0,5991. Die Verbesserung tritt bei allen drei Seeds auf (+0,0197, +0,0113 und +0,0226).
- **Der letzte kumulierte Schritt** bringt den Großteil davon. Kommt der Verteilungsausgleich nach allen anderen Reparaturen dazu, steigt der Score bei jedem Seed um rund 0,02 (von 0,5791 auf 0,5991). Allein, also ohne die anderen Reparaturen, bringt derselbe Schritt nur +0,0044 ± 0,0073.
- **Das Entfernen der Leakage-Spalte** verschlechtert den Score einzeln um 0,0130 ± 0,0086, und zwar bei allen drei Seeds. Das ist zu erwarten, wie 5.4 erklärt.

**Effekte im Bereich der Streuung:**

- **Einheitenfehler:** +0,0073 ± 0,0095. Die Tendenz ist positiv, der Effekt ist aber nur bei zwei von drei Seeds positiv und damit nicht sicher nachweisbar.
- **Fehlwerte, Duplikate und falsche Labels** liegen einzeln zwischen −0,0033 und −0,0010. Messbar besser oder schlechter wird der Score dadurch nicht.
- **Fehlende Labels** ändern nichts, weil es in `train.csv` keine fehlenden Labels gibt.

### 5.4 Grenzen des Validierungsaufbaus

Der Validierungsteil stammt aus `train.csv`, nicht aus dem echten Test. Dadurch misst die Ablation einige Schritte anders, als sie sich auf dem Test auswirken:

- **Leakage:** Im Train verrät `Survey_ID` etwas über das Label (2.5). Im Validierungsteil gilt das genauso, deshalb wirkt das Entfernen der Spalte dort schädlich. Für den echten Test nehmen wir an, dass die Spalte keine echte Information trägt. Wir behalten den Schritt deshalb trotz des negativen Werts.
- **Einheitenfehler:** Im Validierungsteil stehen nur rund 3,5 % der Höhenwerte in Fuß, im Test dagegen 25 %. Der Nutzen der Umrechnung ist auf dem Test vermutlich deutlich größer als hier gemessen.
- **Verteilungsunterschiede:** Lern- und Validierungsteil stammen aus derselben Verteilung, deshalb findet `find_distributional_differences` hier keine Unterschiede in den binären Spalten. Gemessen wird nur das Anheben der seltenen Klassen, nicht der Ausgleich zum echten Test.
- **Falsche Labels:** Auch die Labels des Validierungsteils enthalten Fehler. Ein Teil des Nutzens der Label-Prüfung kann daher in dieser Messung nicht sichtbar werden.

Drei Seeds reichen außerdem nicht aus, um Effekte in der Größenordnung von ±0,005 sicher von Zufall zu unterscheiden. Bei den meisten Einzelschritten ist die Streuung größer als der Effekt.

## 6. Diskussion und Fazit

### 6.1 Welche Schäden haben am meisten gekostet?

Direkt messen lässt sich das nur eingeschränkt. Die Ablation zeigt, wie viel eine Reparatur auf dem Validierungsteil bringt. Der Validierungsteil stammt aber aus `train.csv` und bildet manche Schäden schwächer ab als der echte Test (5.4). Aus Ablation, Fehler-Einbau-Test und den Befunden aus Kapitel 1 ergibt sich folgende Einordnung:

**1. Falsche Labels in Verbindung mit den seltenen Klassen.** Dieser Schaden hat nach unserer Einschätzung am meisten gekostet. Zufällige Label-Fehler treffen alle Klassen ungefähr gleich oft. Bei den großen Klassen fällt das kaum ins Gewicht, bei den kleinen dagegen sehr. Am deutlichsten zeigt das die Pappel (Klasse 4): Im Originaldatensatz liegen alle 2.747 Pappel-Zeilen im Schutzgebiet `Wilderness_Area_3`, in unserer `train.csv` nur 77 von 473. Die übrigen 396 Zeilen sind sehr wahrscheinlich falsch gelabelt. Ein Modell, das auf diesen Daten lernt, kann die Pappel kaum erkennen. In der Confusion Matrix (Abbildung 6) werden nur 10 % der Pappel-Zeilen richtig vorhergesagt.

![Abbildung 6: Confusion Matrix](results/figures/confusion_matrix.png)

*Abbildung 6: Confusion Matrix auf dem Validierungsteil (Seed 42) nach allen Schritten. Jede Zeile zeigt, welcher Anteil eines Waldtyps laut Label als welcher Waldtyp vorhergesagt wurde. Die Labels des Validierungsteils enthalten selbst Fehler.*

Die Ablation passt dazu. Das Anheben der seltenen Klassen bringt allein nur +0,0044 ± 0,0073, nach der Bereinigung aber bei jedem Seed rund +0,02. Unsere Erklärung, die wir nicht gesondert geprüft haben: Ohne vorherige Label-Prüfung werden vor allem falsch gelabelte Zeilen vervielfacht, bei der Pappel also überwiegend Zeilen, die gar keine Pappeln sind. Erst nach der Bereinigung vervielfacht das Oversampling überwiegend richtige Beispiele.

**2. Einheitenfehler in `Elevation`.** `Elevation` hat von allen Merkmalen den stärksten Zusammenhang mit dem Waldtyp (η = 0,58, Abbildung 7). Im Train stehen nur rund 3,5 % der Höhenwerte in Fuß, im Test aber 25 %. Ohne Umrechnung würde das Modell bei einem Viertel der Testzeilen Höhen um 10.000 sehen, die es im Training fast nie gesehen hat. Auf dem Validierungsteil bringt die Umrechnung +0,0073 ± 0,0095, dort ist der Anteil aber genauso klein wie im Train. Auf dem echten Test dürfte dieser Schaden deutlich mehr kosten als gemessen. Belegen können wir das ohne Test-Labels nicht.

![Abbildung 7: Zusammenhang der Features mit dem Waldtyp](results/figures/korrelation_zielvariable.png)

*Abbildung 7: Korrelationsverhältnis η jedes Features mit dem Waldtyp (0 = kein Zusammenhang, 1 = Feature bestimmt den Waldtyp vollständig).*

**3. Leakage durch `Survey_ID`.** Auf dem Validierungsteil kostet dieser Schaden nichts, im Gegenteil: Die Spalte hilft dort, weil sie im Train etwas über das Label verrät (2.5). Teuer wird sie erst, wenn das Modell sich auf sie verlässt und sie im Test keine Information mehr trägt. Wie groß dieser Schaden auf der geheimen Variante wäre, lässt sich nicht messen. Wir entfernen die Spalte deshalb vorsorglich.

**4. Duplikate und Platzhalter.** Diese beiden Schäden haben kaum etwas gekostet. Die Duplikate machen nur rund 2 % der Zeilen aus und verschieben die Gewichtung der Daten kaum. Der Platzhalter -999 steht in `Hillshade_3pm`, einem Merkmal mit schwachem Zusammenhang zum Waldtyp. Ein baumbasiertes Modell wie LightGBM kann einen solchen Extremwert außerdem durch eine einzelne Aufteilung von den echten Werten trennen. Die Reparaturen liegen in der Ablation entsprechend im Bereich der Streuung.

### 6.2 Die Label-Prüfung: Nutzen und Nebenwirkungen

Die strenge Label-Prüfung findet im Fehler-Einbau-Test 83 % der falschen Labels bei einer Precision von 0,89 (Kapitel 4). In der Ablation bringt sie einzeln aber nichts (−0,0024 ± 0,0010). Dafür sehen wir zwei Gründe.

Erstens enthält auch der Validierungsteil falsche Labels. Ein Modell, das auf saubereren Daten lernt, sagt bei solchen Zeilen das eigentlich richtige Label vorher und wird trotzdem als falsch gezählt.

Zweitens entfernt die Prüfung nicht nur falsche Zeilen. Da die Label-Prüfung selbst ein LightGBM-Modell nutzt, besteht die Gefahr, dass sie nicht nur falsche, sondern auch korrekte, aber für das Modell schwer vorhersagbare Zeilen entfernt. Das betrifft vor allem seltene Klassen. Wir haben die Prüfung daher pro Klasse ausgewertet (4.3): In den Klassen 4 und 5 sind rund drei von vier Meldungen Fehlalarme.

Auf unseren Daten zeigt sich beides bei der Pappel. Von den 467 Pappel-Zeilen, die nach dem Entfernen der Duplikate übrig sind, bleiben nach der Label-Prüfung nur 48. Alle 48 liegen in `Wilderness_Area_3`. Die Prüfung hat also ohne jede feste Regel genau das Muster gefunden, das wir aus dem Originaldatensatz kennen. Das ist ein unabhängiger Beleg dafür, dass sie überwiegend richtige Entscheidungen trifft. Gleichzeitig bleiben von den 77 Pappeln in `Wilderness_Area_3`, die nach dem Original plausibel sind, nur diese 48 übrig. Auch rund 30 vermutlich korrekte Zeilen wurden also entfernt. Ähnlich, wenn auch schwächer, sieht es bei den Klassen 5 und 6 aus: Von 1.200 bzw. 1.311 Zeilen bleiben 679 bzw. 823.

### 6.3 Nebenwirkung des Oversamplings

Der Verteilungsausgleich hebt jede Klasse auf mindestens 10 % der größten Klasse an, bei uns auf rund 2.270 Zeilen. Bei der Pappel stehen dafür nur noch 48 verschiedene Zeilen zur Verfügung. Jede davon kommt nach dem Oversampling im Schnitt rund 47-mal vor. Das Modell sieht also sehr oft dieselben 48 Beispiele und lernt sie möglicherweise auswendig, statt allgemeine Merkmale der Pappel zu lernen.

Da alle 48 Pappeln in `Wilderness_Area_3` liegen, erhöht jede Kopie auch den Anteil dieses Gebiets. Dadurch liegt der Anteil nach `clean()` bei 10,7 % statt bei den angestrebten 6,3 % des Tests (Abbildung 3). Ein kleinerer Teil des Überschusses entsteht schon beim Spaltenausgleich: Alle Zeilen mit `Soil_Type_5` liegen ebenfalls in `Wilderness_Area_3`, das Auffüllen des Bodentyps erhöht also auch das Gebiet. Nach dem Spaltenausgleich allein liegt der Anteil bei 7,1 %.

Ob diese Nebenwirkung den Score auf dem Test senkt, können wir nicht messen. Der Validierungsteil hat keine Verschiebung zum Test (5.4). Wir haben den Schritt daher unverändert gelassen und beschreiben die Nebenwirkung hier offen.

### 6.4 Grenzen der Methoden

- **Einheitenfehler:** Die Erkennung braucht eine sichtbare Lücke zwischen den Wertegruppen. In `Elevation` und `Hillshade_Noon` gibt es sie, in `Slope` und `Vertical_Distance_To_Hydrology` nicht (4.2). Auf einer anderen Datenvariante könnte ein Einheitenfehler deshalb unentdeckt bleiben.
- **Platzhalter:** Die zweite Regel greift nicht, wenn eine Spalte neben dem Platzhalter weitere negative Werte enthält. Umgekehrt könnte sie einen echten, häufigen negativen Wert für einen Platzhalter halten. In unseren Daten tritt beides nicht auf.
- **Leakage:** Die Erkennung prüft nur, ob fast alle Werte einer Spalte verschieden sind. Ob die Spalte tatsächlich etwas über das Label verrät, prüft sie nicht. Bei `Survey_ID` haben wir das zusätzlich nachgewiesen (2.5). Ein echtes, sehr fein gemessenes Merkmal mit fast lauter verschiedenen Werten würde aber ebenfalls entfernt werden.
- **Validierung:** Drei Seeds reichen nicht, um Effekte von wenigen Tausendsteln sicher nachzuweisen. Dazu kommen die Grenzen aus 5.4.

### 6.5 Mögliche Verbesserungen

- **Obergrenze pro Zeile beim Oversampling:** Jede Zeile höchstens wenige Male zu kopieren, zum Beispiel höchstens fünfmal, würde das Auswendiglernen weniger Beispiele verhindern und auch den Überschuss bei `Wilderness_Area_3` verringern.
- **Schutz kleiner Klassen bei der Label-Prüfung:** Eine Obergrenze, wie viele Zeilen einer Klasse höchstens entfernt werden dürfen, oder eine strengere Schwelle für seltene Klassen würde weniger korrekte Zeilen kosten.
- **Validierung mit sauberen Labels:** Baut man die Fehler wie in Kapitel 4 in den Originaldatensatz ein und misst die Ablation dort, wären die Prüf-Labels fehlerfrei. Der Nutzen der Label-Prüfung würde dann sichtbar.
- **Mehr Seeds:** Mit zehn statt drei Seeds ließen sich kleine Effekte, etwa der Einheitenfehler, verlässlicher bewerten.

### 6.6 Fazit

Unsere Pipeline erkennt in den Daten sechs Schadensbilder ohne Referenzdaten und ohne feste Spaltennamen: Duplikate, Einheitenfehler, Platzhalter, falsche Labels, Leakage und Verteilungsunterschiede. Der Fehler-Einbau-Test bestätigt, dass Duplikate, Platzhalter und Leakage vollständig erkannt werden und falsche Labels zu 83 % bei einer Precision von 0,89. Bei Einheitenfehlern hängt der Erfolg von der Spalte ab.

Die komplette Pipeline verbessert den Macro-F1 auf dem Validierungsteil von 0,5813 auf 0,5991 (+0,0179 ± 0,0059), und zwar bei allen drei Seeds. Der größte Teil der Verbesserung entsteht erst durch das Zusammenspiel: Die seltenen Klassen werden zunächst von falschen Labels befreit und dann vervielfacht. Die meisten Einzelschritte bringen für sich genommen keinen messbaren Gewinn, sind aber teils nötig, weil sie spätere Schritte erst ermöglichen, etwa saubere Merkmale für die Label-Prüfung.

Zwei Schwächen haben wir selbst gefunden und offen beschrieben: die Fehlalarme der Label-Prüfung in seltenen Klassen und das starke Vervielfachen weniger Pappel-Zeilen beim Oversampling. Beide ließen sich mit überschaubarem Aufwand verbessern (6.5). Wir haben sie wegen der fehlenden Messbarkeit auf dem Validierungsteil aber bewusst nicht mehr verändert.

## Reproduzierbarkeit

Alle Tabellen und Abbildungen dieses Berichts werden von Skripten im Repository erzeugt:

```bash
pip install -r requirements.txt
python run_pipeline.py      # predictions.csv, Validierungsscore, Ablation mit 3 Seeds (results/ablation_*.csv)
python evaluation.py        # Fehler-Einbau-Test, Precision/Recall pro Fehlerart (results/evaluation_*.csv)
python plots.py             # alle Abbildungen in results/figures/ (liest die CSV-Dateien aus results/)
python tests/test_clean.py  # Tests der Funktionen aus clean.py
python run_all.py           # alles nacheinander, etwa 5 Minuten
```

- **Versionen:** Python 3.11, numpy 2.2, pandas 2.3, scikit-learn 1.7, lightgbm 4.7, matplotlib 3.11 (siehe `requirements.txt`).
- **Feste Seeds:** Validierungsaufteilungen 42, 43 und 44; Label-Prüfung und Oversampling 0; festes Modell 0 bis 4; eingebaute Fehler 0, 1 und 2; Stichprobe aus dem Originaldatensatz 0.
- **Fremder Code:** `docs/team_01/festes_modell.py` (festes Bewertungsmodell) und `docs/team_01/clean_template.py` (Vorlage für die Schnittstelle von `clean()`) stammen vom Dozenten und wurden nicht verändert.

## Team und KI-Nutzung

- Rollen und Beiträge: [CONTRIBUTIONS.md](CONTRIBUTIONS.md)
- KI-Nutzung: [AI_USAGE.md](AI_USAGE.md)
- Ausführliche technische Dokumentation: [docs/Projektdokumentation.md](docs/Projektdokumentation.md)
