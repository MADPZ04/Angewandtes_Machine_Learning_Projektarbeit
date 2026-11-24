# Thema 1 – Data-Centric ML: Ihre Daten und die Abgabe

## Was Sie bekommen

| Datei | Inhalt |
|---|---|
| `train.csv` | Trainingsdaten mit Zielspalte und `row_id` |
| `test.csv` | Testdaten ohne Labels, mit `row_id` |
| `schema.json` | Zielspalte, ID-Spalte und Typ jeder Spalte (`numeric` oder `binary`) |
| `clean_template.py` | Vorlage für Ihre `clean.py` mit der genauen Schnittstelle |
| `festes_modell.py` | das festgelegte Modell, mit dem bewertet wird |

Jedes Team hat einen eigenen Datensatz.

## Präzisierungen zur Themenbeschreibung

**1. Das feste Modell.** In der Themenbeschreibung steht „LightGBM mit
Default-Parametern, Seed vorgegeben“. Verbindlich ist `festes_modell.py`: Es
mittelt fünf LightGBM-Modelle (Seeds 0 bis 4, je 80 % der Zeilen und Spalten).
Ein einzelnes Modell reagiert auf kleine Änderungen der Daten sprunghaft. Das
Mittel ist stabiler, sodass Ihre Verbesserungen messbar sind. Verändern Sie
die Datei nicht. Nutzen Sie `macro_f1` oder `fit_predict` daraus auch für Ihre
eigene Validierung.

**2. Die Schnittstelle von `clean()`.** `clean(df, schema)` funktioniert wie in
der Themenbeschreibung. Zusätzlich gibt es zwei optionale Argumente:

- `clean(train, schema, test=test)`: Beim Bereinigen des Trainings bekommen
  Sie die Test-Merkmale ohne Labels. Sie dürfen Train und Test damit
  vergleichen, aber keine Test-Zeilen ins Training übernehmen.
- `clean(test, schema, train_clean=train_clean)`: Beim Bereinigen des Tests
  bekommen Sie Ihr bereinigtes Training, zum Beispiel für Mediane oder um zu
  sehen, welche Spalten entfernt wurden.

Die Einzelheiten stehen in `clean_template.py`.

**3. Die Abgabe.** Im Wurzelverzeichnis Ihres Repositorys liegen:

- `clean.py` mit der Funktion `clean`
- `predictions.csv` mit Ihren Vorhersagen für Ihre eigene `test.csv`. Die
  Datei hat genau die Spalten `row_id,label` und eine Zeile für jede Zeile der
  Test-Datei.

## Technisches

- Bewertet wird mit Python 3.11, numpy 2.2, pandas 2.3, scikit-learn 1.7
  und lightgbm 4.7. Mit anderen Versionen weichen Ihre eigenen Zahlen
  leicht ab. Für die Bewertung ist das egal, solange `clean.py` dort läuft.
- `clean.py` läuft ohne Internet und ohne externe Daten und braucht für
  Training und Test zusammen höchstens 10 Minuten auf einer CPU.
- Nach `clean()` müssen alle Spalten außer Ziel und ID numerisch sein. Die
  Testdaten behalten alle Zeilen in derselben Reihenfolge und die `row_id`.
- Fest eingetragene Spaltennamen, Zeilen-IDs oder Schwellwerte aus Ihrem
  Datensatz funktionieren auf der geheimen Bewertungsvariante nicht. Leiten
  Sie alles aus den Daten und aus `schema.json` ab.
