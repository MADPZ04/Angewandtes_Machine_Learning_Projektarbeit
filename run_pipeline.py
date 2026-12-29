# Führt die ganze Pipeline aus: bereinigen, festes Modell trainieren, predictions.csv schreiben, Score und Ablation
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

#from clean_src import errors_find
#from clean_src.clean import clean, get_skip_list

import clean as errors_find
from clean import clean, get_skip_list

DATA_DIR = Path(__file__).parent / "docs" / "team_01"
RESULTS_DIR = Path(__file__).parent / "results"
START_TIME = time.perf_counter()

# das feste Modell (nicht ändern) liegt in docs/team_01/festes_modell.py
sys.path.insert(0, str(DATA_DIR))
from festes_modell import fit_predict, macro_f1

# ---- Einstellungen ----
# Ablation ausführen (dauert einige Minuten, 5 LightGBM-Modelle pro Konfiguration)
RUN_ABLATION = True
# Schritte, die in der Ablation gemessen werden, in dieser Reihenfolge (kumuliert = Schritt 1, 1+2, 1+2+3, ...)
# nur wirklich umgesetzte Schritte eintragen, Platzhalter ("other") ändern nichts und kosten nur Zeit
# (gleiche Reihenfolge wie get_skip_list(). "missing labels" ändert auf unserem Train nichts, wird aber mitgemessen.
# "wrong datatypes", "categorical values" und "discordant values" fehlen hier, sie ändern auf unseren Daten nichts)
# Achtung: die Validierung stammt aus train. Reparaturen von Leakage, die es nur in train gibt (z. B. verrät Survey_ID
# das Label in train, aber nicht in test), sehen hier SCHLECHTER aus, obwohl sie auf dem echten Test helfen
ABLATION_STEPS = ["unit errors", "missing values", "missing labels", "duplicates", "wrong labels",
                  "leakages", "distributional differences"]
# 1 von VALIDATION_FOLDS Teilen von train wird als Validierung zurückgehalten (5 -> 20 %)
# (test.csv hat keine Labels, dort können wir nicht messen)
VALIDATION_FOLDS = 5
# jeder Seed = eine andere Aufteilung in Training/Validierung (Aufgabe: mindestens 3 Seeds, Mittelwert und Streuung)
# die Seeds sind RANDOM_SEED, RANDOM_SEED + 1, ... (das feste Modell hat eigene Seeds und ändert sich nicht)
NUMBER_OF_SEEDS = 3
RANDOM_SEED = 42
SEEDS = [RANDOM_SEED + offset for offset in range(NUMBER_OF_SEEDS)]

# Schema laden
with open(DATA_DIR / "schema.json", encoding="utf-8") as schema_file:
    schema = json.load(schema_file)

# echte Trainings-/Testdaten laden (train enthält die Zielspalte, test nicht)
train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

# Liste der überspringbaren Schritte, praktisch für die Ablation
skip_list = get_skip_list()

# Trainingsdaten bereinigen, test wird nur zum Vergleich übergeben
train_clean = clean(train, schema, test=test)
# Testdaten bereinigen, die bereinigten Trainingsdaten dienen als Referenz
test_clean = clean(test, schema, train_clean=train_clean)

#print(f"train: {train.shape} -> {train_clean.shape}")
#print(f"test:  {test.shape} -> {test_clean.shape}")

# ---- predictions.csv (Abgabe) ----
# festes Modell, trainiert auf dem GESAMTEN bereinigten Train, Vorhersagen für die bereinigte test.csv
# Vorgabe: genau die Spalten row_id,label und eine Zeile pro Testzeile in gleicher Reihenfolge
# thematisch gehört die Datei zu den Ergebnissen, also nach results/. Laut docs/team_01/LIESMICH.md (Abschnitt
# "Die Abgabe") muss sie aber im Wurzelverzeichnis liegen, deshalb wird sie an beide Orte geschrieben
PREDICTIONS_FILES = [RESULTS_DIR / "predictions.csv", Path(__file__).parent / "predictions.csv"]

predicted_labels = fit_predict(train_clean, test_clean, schema)
predictions = pd.DataFrame({"row_id": test_clean[schema["id"]].values, "label": predicted_labels})
# clean() darf keine Testzeilen entfernen oder umsortieren, sonst ist die Abgabe ungültig
assert len(predictions) == len(test), "predictions.csv: number of rows differs from test.csv"
assert (predictions["row_id"].values == test[schema["id"]].values).all(), "predictions.csv: row_id order differs from test.csv"
RESULTS_DIR.mkdir(exist_ok=True)
for predictions_file in PREDICTIONS_FILES:
    predictions.to_csv(predictions_file, index=False)
    print(f"predictions written: {predictions_file.relative_to(Path(__file__).parent).as_posix()} ({len(predictions)} rows)")
print(predictions["label"].value_counts().sort_index().to_string())


# ---- Ablation ----
def evaluate(train_part, validation_features, validation_labels, active_steps):
    """Bereinigt nur mit den Schritten aus active_steps und gibt den Macro-F1 auf dem Validierungsteil zurück."""
    skip = [step for step in skip_list if step not in active_steps]
    # clean() gibt viel aus, hier unterdrücken, damit die Tabelle lesbar bleibt
    with contextlib.redirect_stdout(io.StringIO()):
        train_part_clean = clean(train_part, schema, test=validation_features, skip=skip)
        validation_clean = clean(validation_features, schema, train_clean=train_part_clean, skip=skip)
    score = macro_f1(train_part_clean, validation_clean, validation_labels, schema)
    return score, len(train_part_clean), train_part_clean.shape[1]


def split_train_validation(seed=RANDOM_SEED):
    """Teilt train in einen Trainings- und einen Validierungsteil auf (der Seed bestimmt, welche Zeile wohin kommt).

    stratifiziert: jede Klasse ist in beiden Teilen.
    gruppiert: alle Kopien einer Duplikatgruppe landen im SELBEN Teil. Sonst hätte das Modell
    schon eine Kopie der Validierungszeile gesehen, die Baseline sähe zu gut aus und das
    Entfernen von Duplikaten sähe schädlich aus.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        duplicate_groups = errors_find.find_duplicates(train, schema)
    # jede Zeile ist ihre eigene Gruppe, Zeilen einer Duplikatgruppe teilen sich den Index ihres Originals
    group_of_row = pd.Series(train.index, index=train.index)
    for group in duplicate_groups:
        group_of_row.loc[group] = group[0]

    splitter = StratifiedGroupKFold(n_splits=VALIDATION_FOLDS, shuffle=True, random_state=seed)
    train_positions, validation_positions = next(splitter.split(train, train[schema["target"]], groups=group_of_row))
    return train.iloc[train_positions], train.iloc[validation_positions]


def run_ablation():
    """Misst jede Konfiguration mit jedem Seed, gibt Mittelwert + Standardabweichung aus und speichert zwei CSVs."""
    target = schema["target"]

    # Konfigurationen: nichts, jeder Schritt einzeln, kumuliert
    configurations = [("baseline (no repair)", [])]
    configurations += [("only " + step, [step]) for step in ABLATION_STEPS]
    configurations += [("cumulative up to " + step, ABLATION_STEPS[:position + 1])
                       for position, step in enumerate(ABLATION_STEPS)]

    print("\n-------------------------- Ablation --------------------------")
    print(f"{len(configurations)} configurations x {len(SEEDS)} seeds {SEEDS}\n")
    results = []
    for seed in SEEDS:
        # pro Seed eine neue Aufteilung; Duplikatgruppen bleiben zusammen (siehe split_train_validation)
        train_part, validation_part = split_train_validation(seed)
        # der Validierungsteil wird wie test behandelt: Features ohne Labels gehen durch clean(),
        # die Labels werden nur für den Score benutzt
        validation_labels = validation_part[target]
        validation_features = validation_part.drop(columns=[target])
        print(f"seed {seed}: train part {len(train_part)} rows, validation part {len(validation_part)} rows")

        baseline_score = None
        for name, active_steps in configurations:
            score, number_of_rows, number_of_columns = evaluate(
                train_part, validation_features, validation_labels, active_steps)
            if baseline_score is None:
                baseline_score = score
            # die Differenz wird pro Seed berechnet (gleiche Aufteilung) und misst so die Reparatur, nicht die Aufteilung
            results.append({"seed": seed, "configuration": name, "macro_f1": score,
                            "delta_to_baseline": score - baseline_score,
                            "train_rows": number_of_rows, "train_columns": number_of_columns})
            print(f"  done: {name}")

    # eine Zeile pro (Konfiguration, Seed) -> Mittelwert und Standardabweichung über die Seeds
    # (std = Standardabweichung der Stichprobe, ddof=1; bei nur 1 Seed leer)
    per_seed = pd.DataFrame(results)
    grouped = per_seed.groupby("configuration", sort=False)
    summary = grouped.agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                          delta_mean=("delta_to_baseline", "mean"), delta_std=("delta_to_baseline", "std"),
                          train_rows=("train_rows", "mean"), train_columns=("train_columns", "mean")).reset_index()

    RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(RESULTS_DIR / "ablation_summary.csv", index=False)
    per_seed.to_csv(RESULTS_DIR / "ablation_per_seed.csv", index=False)

    print(f"\nMacro F1 on the validation part, mean +/- std over {len(SEEDS)} seeds\n")
    table = pd.DataFrame({
        "configuration": summary["configuration"],
        "macro_f1": [f"{mean:.4f} +/- {std:.4f}" for mean, std in zip(summary["macro_f1_mean"], summary["macro_f1_std"])],
        "delta_to_baseline": [f"{mean:+.4f} +/- {std:.4f}" for mean, std in zip(summary["delta_mean"], summary["delta_std"])],
        "train_rows (mean)": summary["train_rows"].round(0).astype(int),
        "train_columns": summary["train_columns"].round(0).astype(int)})
    print(table.to_string(index=False))
    print(f"\nCSV written: {RESULTS_DIR / 'ablation_summary.csv'} and ablation_per_seed.csv")


# ---- Score mit allen Schritten ----
# test.csv hat keine Labels -> einen Teil von train als Validierung zurückhalten und dessen Labels benutzen
train_part, validation_part = split_train_validation()
validation_labels = validation_part[schema["target"]]
validation_features = validation_part.drop(columns=[schema["target"]])

train_part_clean = clean(train_part, schema, test=validation_features)
validation_clean = clean(validation_features, schema, train_clean=train_part_clean)
score = macro_f1(train_part_clean, validation_clean, validation_labels, schema)
print(f"Score (macro F1 on validation part): -> {score:.4f}")


if RUN_ABLATION:
    run_ablation()

print(f"\nTotal runtime: {time.perf_counter() - START_TIME:.1f} s")
