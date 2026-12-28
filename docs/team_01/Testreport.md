# Testreport – Issues 5, 8, 10, 13

Alle Werte unten sind echte Ausgaben aus `docs/team_01/train.csv` (52 053 Zeilen) und
`docs/team_01/test.csv` (20 000 Zeilen).

Nachvollziehen:

```bash
python tests/test_clean.py
```

`tests/test_clean.py` prüft die vier Funktionen mit kleinen, erzeugten Datensätzen und einmal
auf den echten Projektdaten: `6 tests passed`.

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
