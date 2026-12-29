# Testreport – Issues 5, 8, 10, 13, 16, 17, 21, 22, 24

Alle Werte unten sind echte Ausgaben aus `docs/team_01/train.csv` (52 053 Zeilen) und
`docs/team_01/test.csv` (20 000 Zeilen); Issues 16, 17, 21 und 22 zusätzlich aus einem erzeugten
Datensatz, weil die echten Daten keine Textspalten und keine discordant values enthalten.

Nachvollziehen:

```bash
python tests/test_clean.py
```

`tests/test_clean.py` prüft die Funktionen mit kleinen, erzeugten Datensätzen und einmal
auf den echten Projektdaten: `19 tests passed`.

## Issue 5: `find_missing_values`

```python
missing_values = find_missing_values(train, schema)
# {'Hillshade_3pm': {'placeholders': [-999.0], 'rows': [13, 21, 37, ...]}}  # 2294 Zeilen

missing_values_test = find_missing_values(test, schema)
# {'Hillshade_3pm': {'placeholders': [-999.0], 'rows': [...]}}  # 882 Zeilen
```

## Issue 8: `find_distributional_differences`

```python
distributional_differences = find_distributional_differences(train, test, schema)
# {'binary':  {'Wilderness_Area_3': {'train': 0.0164, 'test': 0.0628},
#              'Soil_Type_5':       {'train': 0.0030, 'test': 0.0112},
#              'Soil_Type_9':       {'train': 0.0340, 'test': 0.0559}},
#  'numeric': {}}
```

## Issue 10: `repair_missing_values`

```python
train_clean = repair_missing_values(train, missing_values, schema)
# Filled 2294 values in Hillshade_3pm with 143.0
# train_clean.shape = (52053, 57), DataFrame.isna().sum().sum() = 0
```

Im Test kommen die Füllwerte aus `train_clean` (Test hat kein eigenes `train_clean` gelernt).

## Issue 13: `repair_distributional_differences`

```python
train_repaired = repair_distributional_differences(train_clean, distributional_differences, schema)
# Copied 2414 rows with Wilderness_Area_3 = 1 (1.6% -> 6.3%)
# Copied  425 rows with Soil_Type_5 = 1 (0.3% -> 1.1%)
# Copied 1144 rows with Soil_Type_9 = 1 (3.4% -> 5.6%)
# Copied 66 / 123 / 1147 / 1638 rows of the classes 7 / 6 / 5 / 4
# train_repaired.shape = (59010, 57)
# classes: {1: 23899, 2: 21556, 3: 3999, 4: 2389, 5: 2389, 6: 2389, 7: 2389}
```

## Issue 16: `find_wrong_datatypes` / `repair_wrong_datatypes`

Auf den echten Daten sind alle Spalten Zahlen, der Schritt ändert dort nichts:

```python
find_wrong_datatypes(train, schema)   # {}
find_wrong_datatypes(test, schema)    # {}
# Found no wrong datatypes...
```

Erzeugter Datensatz mit `Elevation` als Text, `"6,5"` und `" keine Zahl "`:

```python
wrong_datatypes = find_wrong_datatypes(dataset, schema)
# {'Elevation': {'expected': 'numeric', 'found': 'object', 'rows': [4]}}

dataset_clean = repair_wrong_datatypes(dataset, wrong_datatypes)
# Converted Elevation from object to float (1 values are no number)...
# dtype float64, Wert bei Index 3 = 6.5, Index 4 = NaN, 199 von 200 Werten erhalten
```

Die NaN-Zelle füllt danach der Schritt `missing values`; in `clean()` läuft `wrong datatypes`
deshalb vor allen anderen Schritten.

## Issue 17: `find_discordant_values` / `repair_discordant_values`

Auf den echten Daten nach Einheiten- und Fehlwertreparatur gibt es keine Einzelfälle weit außerhalb
einer Spalte:

```python
find_discordant_values(train_clean, schema)   # {}
# Found no discordant values...
```

Erzeugter Datensatz mit `Hillshade_3pm = 99999` in zwei Zeilen:

```python
discordant_values = find_discordant_values(dataset, schema)
# {'Hillshade_3pm': {'lower': -900.0, 'upper': 1200.0, 'rows': [3, 7]}}

dataset_clean = repair_discordant_values(dataset, discordant_values)
# Clipped 2 values in Hillshade_3pm to -900.0 ... 1200.0...
# Werte bei Index 3 und 7 = 1200.0, Zeilenzahl unverändert
```

Der Schritt läuft nach `unit errors` und `missing values`: eine falsche Einheit ist kein
discordant value, und häufig vorkommende Extremwerte (Platzhalter) sind Einzelfällen nicht ähnlich.
Liegt mehr als 1 % einer Spalte so weit außerhalb, gilt das als eigene Gruppe und bleibt unverändert.

## Issue 21: `find_categorical_values` / `repair_categorical_values`

```python
find_categorical_values(train, schema)   # {}  (die echten Daten haben keine Textspalten)
```

Erzeugter Datensatz mit `Soil_Type_9 = lehmig / sandig / tonig`:

```python
categorical_values = find_categorical_values(dataset, schema)
# {'Soil_Type_9': {'categories': ['lehmig', 'sandig', 'tonig']}}

dataset_clean = repair_categorical_values(dataset, categorical_values)
# Encoded Soil_Type_9 into 3 one-hot columns...
# Soil_Type_9_lehmig = 133, _sandig = 66, _tonig = 1 (jede Zeile genau eine Kategorie)
```

Im Test kommen die Kategorien aus den One-Hot-Spalten von `train_clean`; eine Kategorie, die es in
train nicht gab, wird zu 0 in allen Spalten. Fehlen im Test Kategorien, werden die Spalten trotzdem
angelegt. Textspalten mit nur einem Wert oder freiem Text werden entfernt, sodass train und test immer
dieselben numerischen Spalten haben.

## Issue 22: `repair_scaling`

```python
dataset_scaled = repair_scaling(dataset, schema)
# Scaled Elevation with mean 12.75 and std 429.54...
# Scaled Hillshade_3pm with mean 151.01 and std 59.06...
# Hillshade_3pm danach: Mittelwert 0.0, Standardabweichung 1.0
```

Im Test kommen Mittelwert und Streuung aus `train_clean`. Der Schritt ist **nicht** in `clean()`
eingebunden: das feste Modell (LightGBM) ist gegenüber monotonen Transformationen invariant,
eine Skalierung ändert keine Vorhersage.

## Issue 24: `compare_datasets`

```python
comparison = compare_datasets(train, test, schema)
# Wilderness_Area_3: 1.6% ones in train, 6.3% in test (missing 0.0% / 0.0%)...
# Soil_Type_5: 0.3% ones in train, 1.1% in test (missing 0.0% / 0.0%)...
# Soil_Type_9: 3.4% ones in train, 5.6% in test (missing 0.0% / 0.0%)...
# Found 3 of 54 compared columns with differences...
```

Reine Berichterstattung (keine Reparatur, nicht in `clean()`): 54 Spalten verglichen, 3 mit
Unterschied.

