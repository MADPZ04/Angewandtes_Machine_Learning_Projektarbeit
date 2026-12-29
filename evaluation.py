# evaluation.py
# Pflicht-Nachweis: "Validierung der Erkennung anhand selbst eingebauter Fehler,
# Precision und Recall pro Fehlerart".
#
# Idee in einem Satz: Wir nehmen saubere Daten, bauen selbst Fehler ein (und merken uns, wo),
# lassen die find-Funktionen aus clean.py suchen und vergleichen, was gefunden wurde, mit dem,
# was wir eingebaut haben.
#
# Ablauf:
#   1. saubere Basis: (a) train.csv mit clean() bereinigt, (b) zusätzlich der saubere Originaldatensatz
#      covtype.data.gz (50 000 zufällige Zeilen). (b) hat keine alten falschen Labels, die die Precision verfälschen.
#   2. Kopie im Arbeitsspeicher (die CSV-Dateien werden nie verändert) und Fehler einbauen
#   3. nur die find-Funktionen auf die Kopie anwenden (nicht das ganze clean())
#   4. gefundene Zeilen mit den eingebauten vergleichen -> Precision, Recall, F1
#   5. Label-Rauschen in zwei Varianten (vorsichtig / streng), zusätzlich pro Klasse
#   6. alles mit mehreren Seeds, Ausgabe als Tabelle + CSV in results/
#
# Starten: python evaluation.py

import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import clean as pipeline

# ---- Einstellungen ----
DATA_DIR = Path(__file__).parent / "docs" / "team_01"
RESULTS_DIR = Path(__file__).parent / "results"
SEEDS = [0, 1, 2]
ORIGINAL_FILE = Path(__file__).parent / "docs" / "basic_dataset" / "covtype.data.gz"
ORIGINAL_SAMPLE_SIZE = 50_000
ORIGINAL_SAMPLE_SEED = 0

NUMBER_OF_UNIT_ERRORS = 300       # Werte einer Spalte, die mit dem Faktor multipliziert werden
UNIT_FACTOR = 3.28084             # Meter -> Fuß
NUMBER_OF_PLACEHOLDERS = 300      # Werte einer anderen Spalte, die auf den Platzhalter gesetzt werden
PLACEHOLDER_VALUE = -999
NUMBER_OF_DUPLICATES = 300        # Zeilen, die kopiert und angehängt werden
LABEL_NOISE_SHARE = 0.05          # Anteil der Labels, die auf eine andere Klasse gesetzt werden
LEAK_COLUMN = "Injected_Leak"     # Name der neuen Leakage-Spalte
LEAK_LABEL_STEP = 1_000_000       # Leak-Wert = Label * Schritt + Zufallszahl < Schritt (verrät das Label)


# ---------------------------------------------------------------------------
# Kleine Hilfsfunktionen
# ---------------------------------------------------------------------------

def _quiet(function, *args, **kwargs):
    """Ruft eine Funktion aus clean.py auf, ohne dass ihre vielen print-Ausgaben die Tabelle zumüllen."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _precision_recall_f1(found, truth):
    """Vergleicht zwei Mengen: found = was die find-Funktion gefunden hat, truth = was wir eingebaut haben.

    TP (richtig gefunden)  = in beiden Mengen
    FP (Fehlalarm)         = gefunden, aber nicht eingebaut
    FN (übersehen)         = eingebaut, aber nicht gefunden
    Precision = TP / (TP + FP): wie viel vom Gefundenen stimmt?
    Recall    = TP / (TP + FN): wie viel vom Eingebauten wurde gefunden?
    F1        = harmonisches Mittel aus beiden.
    Ist eine Menge leer (Division durch 0), setzen wir den Wert auf 0.
    """
    found, truth = set(found), set(truth)
    true_positives = len(found & truth)
    false_positives = len(found - truth)
    false_negatives = len(truth - found)
    precision = true_positives / len(found) if found else 0.0
    recall = true_positives / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": true_positives, "fp": false_positives, "fn": false_negatives}


# ---------------------------------------------------------------------------
# Schritt 1: saubere Basis
# ---------------------------------------------------------------------------

def _load_clean_base(schema):
    """Lädt train.csv und bereinigt es einmal komplett mit clean() = saubere Basis.

    Ausnahme: "distributional differences" wird übersprungen. Dieser Schritt hängt absichtlich
    KOPIEN von Zeilen an (Oversampling kleiner Klassen). Die Basis hätte dann tausende Duplikate,
    die wir nicht selbst eingebaut haben, und sie würden als Fehlalarme gezählt.
    Außerdem würden kopierte Zeilen mit eingebautem Label-Rauschen die Erkennung künstlich erleichtern.
    """
    train = pd.read_csv(DATA_DIR / "train.csv")
    return _quiet(pipeline.clean, train, schema, skip=["distributional differences"])


def _load_original_base(schema):
    """Lädt den sauberen Originaldatensatz und zieht 50 000 zufällige Zeilen als zweite Basis.

    covtype.data.gz hat keine Kopfzeile: die Spalten stehen in der Reihenfolge der Feature-Spalten
    aus schema.json, danach kommt das Target. Survey_ID gibt es hier nicht (Leakage-Spalte nur in train.csv),
    row_id wird einfach durchnummeriert. Keine clean()-Bereinigung: das Original ist die Wahrheit.
    """
    names = [column for column in schema["columns"] if column != "Survey_ID"] + [schema["target"]]
    original = pd.read_csv(ORIGINAL_FILE, header=None, names=names)
    sample = original.sample(n=ORIGINAL_SAMPLE_SIZE, random_state=ORIGINAL_SAMPLE_SEED).reset_index(drop=True)
    sample.insert(0, schema["id"], range(len(sample)))
    return sample


# ---------------------------------------------------------------------------
# Schritt 2: Fehler einbauen
# ---------------------------------------------------------------------------

def _inject_errors(base, schema, seed):
    """Baut bekannte Fehler in eine KOPIE von base ein.

    Gibt zurück: (kaputte Kopie, erweitertes Schema, truth)
    truth merkt sich, was wir eingebaut haben (Zeilen bzw. Zelle = (Spalte, Zeile)).
    Alle Zeilenauswahlen sind zufällig und überschneiden sich nicht, damit jeder Fehler eindeutig
    zugeordnet werden kann.
    """
    rng = np.random.default_rng(seed)
    target = schema["target"]
    broken = base.copy()

    # Kandidaten-Spalten kommen aus schema.json (keine festen Namen). Nur Spalten, die in der Basis
    # existieren (die schon vorhandene Leakage-Spalte Survey_ID fehlt dort).
    numeric_columns = [column for column, column_type in schema["columns"].items()
                       if column_type == "numeric" and column in base.columns
                       and column not in (schema["id"], target)]
    unit_column, placeholder_column = rng.choice(numeric_columns, size=2, replace=False)

    free_rows = base.index  # Zeilen, die noch keinem Fehler zugeordnet sind

    # --- Einheitenfehler: 300 Werte * 3.28084 ---
    # Nur Zeilen mit Wert != 0: 0 * 3.28 bleibt 0, das wäre gar kein Fehler.
    values = base[unit_column]
    candidates = free_rows[(values.loc[free_rows] != 0) & values.loc[free_rows].notna()]
    unit_rows = rng.choice(candidates, size=NUMBER_OF_UNIT_ERRORS, replace=False)
    broken[unit_column] = broken[unit_column].astype(float)
    broken.loc[unit_rows, unit_column] = broken.loc[unit_rows, unit_column] * UNIT_FACTOR
    free_rows = free_rows.difference(unit_rows)

    # --- Platzhalter: 300 Werte einer ANDEREN Spalte auf -999 ---
    placeholder_rows = rng.choice(free_rows, size=NUMBER_OF_PLACEHOLDERS, replace=False)
    broken[placeholder_column] = broken[placeholder_column].astype(float)
    broken.loc[placeholder_rows, placeholder_column] = PLACEHOLDER_VALUE
    free_rows = free_rows.difference(placeholder_rows)

    # --- Label-Rauschen: 5 % der Labels auf eine ANDERE Klasse ---
    number_of_noisy = int(LABEL_NOISE_SHARE * len(base))
    noisy_rows = rng.choice(free_rows, size=number_of_noisy, replace=False)
    classes = np.array(sorted(base[target].unique()))
    old_position = np.searchsorted(classes, base.loc[noisy_rows, target].values)
    # Verschiebung um 1 ... (Anzahl Klassen - 1) Positionen -> garantiert eine andere Klasse
    shift = rng.integers(1, len(classes), size=number_of_noisy)
    broken.loc[noisy_rows, target] = classes[(old_position + shift) % len(classes)]
    free_rows = free_rows.difference(noisy_rows)

    # --- Duplikate: 300 unveränderte Zeilen kopieren und anhängen ---
    # Quellzeilen sind ungestört (free_rows), sonst wären Kopie und Original nicht mehr identisch.
    # Die Kopien bekommen neue Index-Labels und neue row_id (wie echte Duplikate: neue Zeile, gleicher Inhalt).
    duplicate_sources = rng.choice(free_rows, size=NUMBER_OF_DUPLICATES, replace=False)
    copies = broken.loc[duplicate_sources].copy()
    copies.index = range(broken.index.max() + 1, broken.index.max() + 1 + len(copies))
    copies[schema["id"]] = broken[schema["id"]].max() + 1 + np.arange(len(copies))
    broken = pd.concat([broken, copies])

    # --- Leakage: neue numerische Spalte, fast jeder Wert anders, verrät trotzdem das Label ---
    # Wert = ursprüngliches Label * 1 000 000 + Zufallszahl. Die Zufallszahl macht fast jeden Wert
    # einmalig (wie Survey_ID), das Label steckt in den vorderen Stellen.
    original_labels = pd.concat([base[target], base.loc[duplicate_sources, target].set_axis(copies.index)])
    broken[LEAK_COLUMN] = original_labels.loc[broken.index] * LEAK_LABEL_STEP + rng.integers(0, LEAK_LABEL_STEP, size=len(broken))
    extended_schema = {**schema, "columns": {**schema["columns"], LEAK_COLUMN: "numeric"}}

    truth = {
        "unit_column": unit_column,
        "unit_cells": {(unit_column, int(row)) for row in unit_rows},
        "placeholder_column": placeholder_column,
        "placeholder_cells": {(placeholder_column, int(row)) for row in placeholder_rows},
        "noisy_rows": {int(row) for row in noisy_rows},
        "duplicate_rows": {int(row) for row in copies.index},
        "leak_columns": {LEAK_COLUMN},
        "original_labels": original_labels,  # Label VOR dem Rauschen, für die Auswertung pro Klasse
    }
    return broken, extended_schema, truth


# ---------------------------------------------------------------------------
# Schritt 3 + 4: finden und vergleichen
# ---------------------------------------------------------------------------

def _evaluate_label_noise(found_wrong_labels, truth, variant):
    """Precision/Recall/F1 für Label-Rauschen, gesamt und pro Klasse.

    Als gefunden zählen die verdächtigen Zeilen UND alle Zeilen in widersprüchlichen Gruppen
    (beides würde repair_wrong_labels löschen).
    Klasse = ursprüngliche Klasse der Zeile (vor dem Rauschen). So bedeutet
    "Recall Klasse 4": von allen Zeilen der Klasse 4, deren Label wir verfälscht haben, wie viele wurden gefunden?
    """
    found = set(found_wrong_labels["suspicious_rows"])
    found |= {row for group in found_wrong_labels["conflicting_groups"] for row in group}
    noisy = truth["noisy_rows"]
    original_labels = truth["original_labels"]

    results = [{"error": variant, "class": "all", "rows_in_class": len(original_labels), "injected": len(noisy),
                **_precision_recall_f1(found, noisy)}]
    for label in sorted(original_labels.unique()):
        rows_of_class = set(original_labels.index[original_labels == label])
        results.append({"error": variant, "class": int(label), "rows_in_class": len(rows_of_class),
                        "injected": len(noisy & rows_of_class),
                        **_precision_recall_f1(found & rows_of_class, noisy & rows_of_class)})
    return results


def _run_one_seed(base, schema, seed):
    """Baut mit diesem Seed Fehler ein, lässt alle find-Funktionen laufen und gibt die Ergebnis-Zeilen zurück."""
    broken, broken_schema, truth = _inject_errors(base, schema, seed)
    print(f"seed {seed}: unit errors in '{truth['unit_column']}', placeholders in '{truth['placeholder_column']}', "
          f"{len(broken)} rows after injection")
    rows = []

    def add(error, scores):
        rows.append({"error": error, "class": "all", "rows_in_class": np.nan, "injected": np.nan, **scores})

    # Einheitenfehler: verglichen wird auf Zell-Ebene (Spalte, Zeile). Fehlalarme in anderen Spalten zählen mit.
    found_units = _quiet(pipeline.find_unit_errors, broken, broken_schema)
    found_cells = {(column, row) for column, error in found_units.items() for row in error["rows"]}
    add("unit errors", _precision_recall_f1(found_cells, truth["unit_cells"]))
    rows[-1]["injected"] = len(truth["unit_cells"])

    # Platzhalter (find_missing_values findet auch echte NaN, hier gibt es aber keine in der Basis)
    found_missing = _quiet(pipeline.find_missing_values, broken, broken_schema)
    found_cells = {(column, row) for column, missing in found_missing.items() for row in missing["rows"]}
    add("placeholders", _precision_recall_f1(found_cells, truth["placeholder_cells"]))
    rows[-1]["injected"] = len(truth["placeholder_cells"])

    # Duplikate: gefunden = alle Zeilen einer Gruppe außer dem ersten Vorkommen (= die Kopien)
    found_groups = _quiet(pipeline.find_duplicates, broken, broken_schema)
    found_copies = {row for group in found_groups for row in group[1:]}
    add("duplicates", _precision_recall_f1(found_copies, truth["duplicate_rows"]))
    rows[-1]["injected"] = len(truth["duplicate_rows"])

    # Label-Rauschen in zwei Varianten (dieselbe kaputte Kopie, nur der Parameter strict unterscheidet sich)
    for variant, strict in [("label noise (careful)", False), ("label noise (strict)", True)]:
        found_labels = _quiet(pipeline.find_wrong_labels, broken, broken_schema, strict=strict)
        rows += _evaluate_label_noise(found_labels, truth, variant)

    # Leakage: Spalten-Ebene
    found_leaks = _quiet(pipeline.find_leakages, broken, broken_schema)
    add("leakage", _precision_recall_f1(found_leaks, truth["leak_columns"]))
    rows[-1]["injected"] = len(truth["leak_columns"])

    for row in rows:
        row["seed"] = seed
        row["unit_column"] = truth["unit_column"]
        row["placeholder_column"] = truth["placeholder_column"]
    return rows


# ---------------------------------------------------------------------------
# Schritt 6: Tabelle + CSV
# ---------------------------------------------------------------------------

def _summarize(per_seed):
    """Mittelwert und Standardabweichung über die Seeds, pro Fehlerart (und Klasse)."""
    metrics = ["precision", "recall", "f1"]
    grouped = per_seed.groupby(["error", "class"], sort=False)
    summary = grouped[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary["rows_in_class"] = grouped["rows_in_class"].mean()
    summary["injected"] = grouped["injected"].mean()
    return summary.reset_index()


def _format_table(summary):
    """Macht aus dem Summary eine lesbare Tabelle mit 'Mittelwert +/- Streuung'."""
    table = summary[["error", "class"]].copy()
    for metric in ["precision", "recall", "f1"]:
        table[metric] = [f"{mean:.3f} +/- {std:.3f}" for mean, std in zip(summary[f"{metric}_mean"], summary[f"{metric}_std"])]
    table["injected (mean)"] = summary["injected"].round(0).astype(int)
    return table


def _print_results(summary):
    """Gibt die Tabellen für EINE Basis aus: gesamt, Label-Rauschen pro Klasse."""
    overall = summary[summary["class"] == "all"]
    print("\n=== Precision / Recall / F1 pro Fehlerart (Mittelwert +/- Streuung über %d Seeds) ===" % len(SEEDS))
    print(_format_table(overall).drop(columns="class").to_string(index=False))

    per_class = summary[(summary["class"] != "all") & summary["error"].str.startswith("label noise")]
    per_class_table = _format_table(per_class)
    per_class_table.insert(2, "rows_in_class", per_class["rows_in_class"].round(0).astype(int).values)
    print("\n=== Label-Rauschen pro Klasse (Klasse = ursprüngliche Klasse der Zeile) ===")
    print(per_class_table.to_string(index=False))


def main():
    start = time.perf_counter()
    with open(DATA_DIR / "schema.json", encoding="utf-8") as schema_file:
        schema = json.load(schema_file)

    # beide Basen: train.csv (mit clean() bereinigt) und der saubere Originaldatensatz
    bases = {"train.csv cleaned": _load_clean_base(schema),
             "original covtype": _load_original_base(schema)}

    rows = []
    for base_name, base in bases.items():
        print(f"\n################ Basis: {base_name} ({len(base)} rows, {base.shape[1]} columns, seeds {SEEDS}) ################")
        base_rows = []
        for seed in SEEDS:
            base_rows += _run_one_seed(base, schema, seed)
        base_per_seed = pd.DataFrame(base_rows)
        base_per_seed.insert(0, "base", base_name)
        rows.append(base_per_seed)

        # Unit errors / Platzhalter: die Spalte wird pro Seed zufällig gewählt, das Ergebnis hängt stark an ihr
        # (Mittelwert +/- Streuung allein verschleiert das), deshalb zusätzlich die Einzelwerte pro Seed.
        column_results = base_per_seed[base_per_seed["error"].isin(["unit errors", "placeholders"])].copy()
        column_results["column"] = np.where(column_results["error"] == "unit errors",
                                            column_results["unit_column"], column_results["placeholder_column"])
        _print_results(_summarize(base_per_seed))
        print("\n=== Einheitenfehler und Platzhalter pro Seed (die Spalte wird zufällig gewählt) ===")
        print(column_results[["error", "seed", "column", "precision", "recall", "tp", "fp", "fn"]]
              .round(3).to_string(index=False))

    # CSV: einmal pro Seed (alle Rohwerte), einmal zusammengefasst; beide mit Spalte "base"
    per_seed = pd.concat(rows, ignore_index=True)
    summary = pd.concat([_summarize(group).assign(base=name) for name, group in per_seed.groupby("base", sort=False)])
    summary.insert(0, "base", summary.pop("base"))
    RESULTS_DIR.mkdir(exist_ok=True)
    per_seed.to_csv(RESULTS_DIR / "evaluation_per_seed.csv", index=False)
    summary.to_csv(RESULTS_DIR / "evaluation_summary.csv", index=False)
    print(f"\nCSV geschrieben: {RESULTS_DIR / 'evaluation_summary.csv'} und evaluation_per_seed.csv")
    print(f"Laufzeit: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
