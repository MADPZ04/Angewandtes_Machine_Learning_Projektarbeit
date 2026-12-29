# Projektarbeit AML – Thema 1: Data-Centric ML

Reinigungs-Pipeline für einen absichtlich beschädigten Covertype-Datensatz: `clean.py` findet und repariert
Datenfehler automatisch, das Modell ist fest vorgegeben. Die ausführliche Beschreibung mit allen Ergebnissen steht in
[docs/Projektdokumentation.md](docs/Projektdokumentation.md).


# Allgemeine Regeln

Nicht direkt auf `main` pushen.\
Pull Requests erstellen. Der SW-Architekt prüft sie und nimmt sie an oder kommentiert sie.\
Der SW-Architekt macht Commits, die direkt auf `main` landen, so schnell wie möglich rückgängig.\
Ausnahme: der SW-Architekt selbst.


# Code-Konventionen

Die Coding Guidelines (Benennung, private Funktionen, Docstrings) stehen in [docs/CodingGuidelines.md](docs/CodingGuidelines.md).


# Projektstruktur

| Datei / Ordner | Inhalt |
|---|---|
| `clean.py` | die Abgabe: `clean(df, schema, train_clean=None, test=None, skip=None, quiet=False)`, ein Schritt pro Fehlerart |
| `run_pipeline.py` | führt die ganze Pipeline aus, schreibt `predictions.csv` und misst die Ablation |
| `evaluation.py` | prüft die Fehlererkennung: baut bekannte Fehler ein und misst Precision / Recall / F1 pro Fehlerart |
| `plots.py` | erzeugt alle Abbildungen des Berichts |
| `run_all.py` | führt Tests, `run_pipeline.py`, `evaluation.py` und `plots.py` nacheinander aus |
| `predictions.csv` | Abgabe: `row_id,label` für jede Zeile von `test.csv` in gleicher Reihenfolge (muss im Wurzelverzeichnis liegen, siehe `docs/team_01/LIESMICH.md`) |
| `tests/test_clean.py` | Tests der Funktionen aus `clean.py` (normales Skript, kein pytest nötig) |
| `results/` | CSV-Dateien aus `evaluation.py` (`evaluation_*.csv`) und aus der Ablation in `run_pipeline.py` (`ablation_*.csv`), Kopie von `predictions.csv` |
| `results/figures/` | Abbildungen als PNG, erzeugt von `plots.py` |
| `docs/Projektdokumentation.md` | Projektbericht |
| `docs/team_01/` | `train.csv`, `test.csv`, `schema.json`, `festes_modell.py` (festes Modell, nicht ändern), `Testreport.md` |
| `docs/basic_dataset/` | Original-Covertype-Daten, nur für `evaluation.py` und Analysen, nie in `clean.py` einlesen |


# Anleitung

## 1. Voraussetzungen

Python 3.11 (damit wird bewertet; `clean.py` braucht wegen der Typannotationen mindestens 3.10).

```bash
pip install -r requirements.txt
```

Unter macOS braucht LightGBM OpenMP. Falls `import lightgbm` mit einem `libomp`-Fehler abbricht:

```bash
brew install libomp
```

## 2. Eingabedaten

`run_pipeline.py`, `evaluation.py` und `plots.py` erwarten die Daten in `docs/team_01/`:

- `train.csv`: Features, Label `Cover_Type` und `row_id`
- `test.csv`: Features ohne Label, mit `row_id`
- `schema.json`: Zielspalte, ID-Spalte und Typ jeder Spalte (`numeric` / `binary`)

## 3. Pipeline ausführen (`run_pipeline.py`)

```bash
python run_pipeline.py
```

Das Skript macht der Reihe nach:

1. `train.csv`, `test.csv` und `schema.json` aus `docs/team_01/` laden,
2. Train bereinigen: `clean(train, schema, test=test)`, test dient nur zum Vergleich,
3. Test mit dem bereinigten Train als Referenz bereinigen: `clean(test, schema, train_clean=train_clean)`,
4. das feste Modell aus `docs/team_01/festes_modell.py` auf dem bereinigten Train trainieren und `predictions.csv`
   schreiben (Spalten `row_id,label`, eine Zeile pro Testzeile in gleicher Reihenfolge, wird geprüft), ins
   Wurzelverzeichnis und mit gleichem Inhalt nach `results/`,
5. 20 % von Train zurückhalten (`VALIDATION_FOLDS = 5`) und den Macro-F1 der ganzen Pipeline ausgeben,
6. mit `RUN_ABLATION = True` die Ablation messen: jeder Schritt einzeln und kumuliert, jeweils mit 3 Seeds
   (3 verschiedene Aufteilungen). Ausgabe von Mittelwert +/- Standardabweichung für `macro_f1` und
   `delta_to_baseline`, dazu `results/ablation_summary.csv` und `results/ablation_per_seed.csv`.

Laufzeit: Das Bereinigen von Train und Test dauert wenige Sekunden. Die Ablation misst 15 Konfigurationen mit 3 Seeds
und je 5 LightGBM-Modellen und dauert deshalb mehrere Minuten. Wer nur `predictions.csv` und den Score braucht, setzt
oben in `run_pipeline.py` `RUN_ABLATION = False`.

Ausgabe in Kurzform:

```
predictions written: results/predictions.csv (20000 rows)
predictions written: predictions.csv (20000 rows)
Score (macro F1 on validation part): -> 0.6042
```

## 4. `clean()` im eigenen Code verwenden

```python
import json
import pandas as pd
from clean import clean, get_skip_list

with open("docs/team_01/schema.json", encoding="utf-8") as schema_file:
    schema = json.load(schema_file)
train = pd.read_csv("docs/team_01/train.csv")
test = pd.read_csv("docs/team_01/test.csv")

# train: test wird nur zum Vergleich übergeben
train_clean = clean(train, schema, test=test)

# test: der bereinigte Train dient als Referenz (Mediane, entfernte Spalten)
test_clean = clean(test, schema, train_clean=train_clean)

# optional: einzelne Schritte abschalten, get_skip_list() gibt alle Namen zurück
print(get_skip_list())
train_without_duplicates_step = clean(train, schema, test=test, skip=["duplicates"])

# optional: Ausgaben unterdrücken, nur Start und Ende werden gemeldet (Standard: quiet=False)
train_clean = clean(train, schema, test=test, quiet=True)
```

## 5. Tests

```bash
python tests/test_clean.py
```

Zusätzliche Pakete sind nicht nötig. Das Skript gibt pro Test `passed: <Name>` aus und endet mit `<n> tests passed`. Die
Werte aus dem Lauf auf den echten Daten stehen im [Testreport](docs/team_01/Testreport.md).

## 6. Fehlererkennung prüfen (`evaluation.py`)

```bash
python evaluation.py
```

Baut bekannte Fehler in zwei saubere Datensätze ein (die bereinigte `train.csv` und die Original-Covertype-Daten aus
`docs/basic_dataset/covtype.data.gz`), lässt die `find_*`-Funktionen aus `clean.py` darauf laufen und gibt Precision,
Recall und F1 pro Fehlerart über 3 Seeds aus. Schreibt `results/evaluation_per_seed.csv` und
`results/evaluation_summary.csv`.

## 7. Abbildungen (`plots.py`)

```bash
python plots.py
```

Schreibt alle Abbildungen nach `results/figures/`: Klassenverteilung, Einheitenfehler vorher / nachher, Verteilung in
Train und Test, Precision / Recall der Fehlererkennung, Ablation, Confusion Matrix, Zusammenhang der Features mit der
Zielvariable und Korrelation der numerischen Features untereinander. Das Skript liest die CSV-Dateien in `results/`. Nach Änderungen an `clean.py` deshalb zuerst `run_pipeline.py` und `evaluation.py` ausführen.

## 8. Alles auf einmal (`run_all.py`)

```bash
python run_all.py
```

Führt `tests/test_clean.py`, `run_pipeline.py`, `evaluation.py` und `plots.py` in dieser Reihenfolge aus, bricht beim
ersten Fehler ab und zeigt am Ende die Laufzeiten (zusammen etwa 5 Minuten). Überschreibt `predictions.csv` und die
Dateien in `results/`. Die Pakete aus `requirements.txt` müssen in den angegebenen Versionen installiert sein, mit
pandas 3 schlägt ein Test fehl.

## Hinweise

- `predictions.csv` und `docs/team_01/festes_modell.py` nicht von Hand ändern.
- `clean.py` darf keine festen Spaltennamen, Zeilen-IDs oder Schwellwerte aus unserem Datensatz enthalten: Die geheime
  Bewertungsvariante hat dieselben Fehlerarten, aber andere Fehlerraten und eventuell einen anderen Basisdatensatz.
