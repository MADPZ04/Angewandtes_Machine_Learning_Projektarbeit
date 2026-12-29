# plots.py
# Erzeugt alle Abbildungen für den Bericht und speichert sie als PNG in results/figures/.
#
# Starten: python plots.py
#
# Voraussetzungen:
#   - docs/team_01/train.csv, test.csv, schema.json
#   - results/evaluation_summary.csv (von evaluation.py) und results/ablation_summary.csv (von dummy_main.py)
#
# Eine kurze Funktion pro Bild. Spaltennamen kommen nie fest im Code vor (außer schema["target"] und
# schema["id"]): welche Spalten auffällig sind, sagen die find_*-Funktionen aus clean.py.

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # nur in Dateien zeichnen, kein Fenster nötig
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

import clean as pipeline

DATA_DIR = Path(__file__).parent / "docs" / "team_01"
RESULTS_DIR = Path(__file__).parent / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# das feste Modell (nicht ändern) liegt in docs/team_01/festes_modell.py
sys.path.insert(0, str(DATA_DIR))
from festes_modell import fit_predict

# gleiche Aufteilung wie split_train_validation() in dummy_main.py (beide gleich halten)
VALIDATION_FOLDS = 5
RANDOM_SEED = 42

DPI = 150

# deutsche Namen für die Beschriftung der Bilder (in den CSV-Dateien stehen englische Namen).
# unbekannte Namen werden unverändert angezeigt
ERROR_NAMES_DE = {"unit errors": "Einheitenfehler",
                  "placeholders": "Platzhalter",
                  "duplicates": "Duplikate",
                  "label noise (careful)": "Label-Rauschen\n(vorsichtig)",
                  "label noise (strict)": "Label-Rauschen\n(streng)",
                  "leakage": "Leakage"}
STEP_NAMES_DE = {"unit errors": "Einheitenfehler",
                 "missing values": "fehlende Werte",
                 "missing labels": "fehlende Labels",
                 "duplicates": "Duplikate",
                 "wrong labels": "falsche Labels",
                 "leakages": "Leakage",
                 "distributional differences": "Verteilungsunterschiede"}


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def quiet(function, *args, **kwargs):
    """Ruft eine Funktion aus clean.py auf, ohne dass ihre vielen print-Ausgaben das Terminal füllen."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def save_figure(figure, file_name):
    """Speichert das Bild als PNG (dpi=150) in results/figures/ und schließt es."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / file_name
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)
    print(f"saved: {path}")


def split_train_validation(train, schema):
    """Baut den Validierungs-Split von dummy_main.py nach (StratifiedGroupKFold, 5 Folds, Seed 42).

    Alle Kopien einer Duplikat-Gruppe (find_duplicates) landen im selben Teil.
    Gibt (train_part, validation_part) zurück.
    """
    duplicate_groups = quiet(pipeline.find_duplicates, train, schema)
    # jede Zeile ist ihre eigene Gruppe, Zeilen einer Duplikatgruppe teilen sich den Index ihres Originals
    group_of_row = pd.Series(train.index, index=train.index)
    for group in duplicate_groups:
        group_of_row.loc[group] = group[0]

    splitter = StratifiedGroupKFold(n_splits=VALIDATION_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    train_positions, validation_positions = next(
        splitter.split(train, train[schema["target"]], groups=group_of_row))
    return train.iloc[train_positions], train.iloc[validation_positions]


# ---------------------------------------------------------------------------
# Bild 1: Klassenverteilung
# ---------------------------------------------------------------------------

def plot_class_distribution(train, schema):
    """Balkendiagramm: Anzahl Zeilen pro Waldtyp in train.csv, Prozentwert über jedem Balken."""
    counts = train[schema["target"]].value_counts().sort_index()
    shares = counts / counts.sum()

    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar([str(label) for label in counts.index], counts.values, color="tab:green")
    # Prozentwert über jedem Balken
    for bar, share in zip(bars, shares):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{share:.1%}",
                  ha="center", va="bottom")
    axis.set_title("Klassenverteilung in train.csv")
    axis.set_xlabel("Waldtyp")
    axis.set_ylabel("Anzahl Zeilen")
    axis.set_ylim(0, counts.max() * 1.1)  # Platz für den Text über dem höchsten Balken
    save_figure(figure, "klassenverteilung.png")


# ---------------------------------------------------------------------------
# Bild 2: Einheitenfehler vorher / nachher
# ---------------------------------------------------------------------------

def plot_unit_errors_before_after(train, train_clean, schema):
    """Histogramm der Spalte(n) mit Einheitenfehlern: train roh (links) und nach clean() (rechts).

    Welche Spalten betroffen sind, sagt find_unit_errors. Links ist die zweite Wertegruppe
    (falsche Einheit) als eigener Berg zu sehen, rechts ist sie verschwunden.
    """
    found_unit_errors = quiet(pipeline.find_unit_errors, train, schema)
    if not found_unit_errors:
        print("no unit errors found, skipped: elevation_vorher_nachher.png")
        return

    columns = list(found_unit_errors)
    figure, axes = plt.subplots(len(columns), 2, figsize=(12, 4.5 * len(columns)), squeeze=False,
                                sharex="row", sharey="row")
    for row, column in enumerate(columns):
        # gleiche Bins in beiden Bildern, damit man sie leicht vergleichen kann
        bins = np.linspace(train[column].min(), train[column].max(), 60)
        left, right = axes[row]
        left.hist(train[column].dropna(), bins=bins, color="tab:red")
        right.hist(train_clean[column].dropna(), bins=bins, color="tab:green")
        left.set_title(f"{column}: roh (mit Einheitenfehler)")
        right.set_title(f"{column}: nach clean()")
        for axis in (left, right):
            axis.set_xlabel(column)
            axis.set_ylabel("Anzahl Zeilen")
    save_figure(figure, "elevation_vorher_nachher.png")


# ---------------------------------------------------------------------------
# Bild 3: Verteilung train / test
# ---------------------------------------------------------------------------

def plot_train_test_distribution(train, test, train_clean, schema):
    """Gruppierte Balken: Anteil der Einsen je binärer Spalte in train (roh), test und train nach clean().

    Gezeigt werden die Spalten, die find_distributional_differences meldet (train und test
    unterschiedlich verteilt). Der Balken "nach clean()" zeigt, was die Reparatur (Oversampling) daraus macht.
    """
    found = quiet(pipeline.find_distributional_differences, train, test, schema)["binary"]
    if not found:
        print("no distributional differences found, skipped: verteilung_train_test.png")
        return

    columns = list(found)
    positions = np.arange(len(columns))
    width = 0.27
    series = [("train (roh)", [train[column].mean() for column in columns], "tab:red"),
              ("test", [test[column].mean() for column in columns], "tab:blue"),
              ("train nach clean()", [train_clean[column].mean() for column in columns], "tab:green")]

    figure, axis = plt.subplots(figsize=(max(6, 2.5 * len(columns)), 5))
    for number, (name, shares, color) in enumerate(series):
        bars = axis.bar(positions + (number - 1) * width, shares, width, label=name, color=color)
        for bar, share in zip(bars, shares):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{share:.1%}",
                      ha="center", va="bottom", fontsize=8)
    axis.set_xticks(positions)
    axis.set_xticklabels(columns)
    axis.set_title("Anteil der Einsen in binären Spalten mit Verteilungsunterschied")
    axis.set_xlabel("Spalte")
    axis.set_ylabel("Anteil der Zeilen mit Wert 1")
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.legend()
    save_figure(figure, "verteilung_train_test.png")


# ---------------------------------------------------------------------------
# Bild 4: Precision / Recall der Fehlererkennung
# ---------------------------------------------------------------------------

def plot_detection_precision_recall():
    """Balken: Precision und Recall pro Fehlerart (Mittelwert, Fehlerbalken = Standardabweichung).

    Quelle: results/evaluation_summary.csv, nur Basis "original covtype" und class == "all".
    """
    summary = pd.read_csv(RESULTS_DIR / "evaluation_summary.csv")
    summary = summary[(summary["base"] == "original covtype") & (summary["class"] == "all")]

    positions = np.arange(len(summary))
    width = 0.38
    figure, axis = plt.subplots(figsize=(10, 5))
    for offset, measure, label, color in [(-width / 2, "precision", "Precision", "tab:blue"),
                                          (width / 2, "recall", "Recall", "tab:orange")]:
        means = summary[f"{measure}_mean"].to_numpy()
        stds = summary[f"{measure}_std"].to_numpy()
        # Precision und Recall liegen zwischen 0 und 1, deshalb werden die Fehlerbalken bei 0 und 1 abgeschnitten
        error_bars = [np.minimum(stds, means), np.minimum(stds, 1 - means)]
        axis.bar(positions + offset, means, width, yerr=error_bars, capsize=4, label=label, color=color)
        # Wert über jedem Balken (über dem Fehlerbalken, damit die Linie die Zahl nicht kreuzt)
        for position, mean, upper_error in zip(positions + offset, means, error_bars[1]):
            axis.text(position, mean + upper_error + 0.02, f"{mean:.2f}", ha="center", va="bottom", fontsize=9)
    axis.set_xticks(positions)
    axis.set_xticklabels([ERROR_NAMES_DE.get(error, error) for error in summary["error"]])
    axis.set_ylim(0, 1.12)  # Platz oberhalb von 1.0, damit Balken bei 1.0 und ihre Werte sichtbar bleiben
    axis.set_yticks(np.arange(0, 1.01, 0.2))
    axis.set_title("Erkennung selbst eingebauter Fehler (Mittelwert und Standardabweichung über 3 Seeds)")
    axis.set_xlabel("Fehlerart")
    axis.set_ylabel("Precision / Recall")
    # Legende unter dem Bild, damit sie keinen Balken verdeckt
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save_figure(figure, "fehlererkennung_precision_recall.png")


# ---------------------------------------------------------------------------
# Bild 5: Ablation
# ---------------------------------------------------------------------------

def translate_configuration(configuration):
    """Übersetzt z. B. "only duplicates" -> "nur Duplikate", "cumulative up to leakages" -> "kumuliert bis Leakage"."""
    for prefix, prefix_de in [("only ", "nur "), ("cumulative up to ", "kumuliert bis ")]:
        if configuration.startswith(prefix):
            step = configuration[len(prefix):]
            return prefix_de + STEP_NAMES_DE.get(step, step)
    return configuration


def plot_ablation():
    """Waagerechte Balken: Veränderung des Macro-F1 gegenüber der Baseline pro Konfiguration.

    Quelle: results/ablation_summary.csv (delta_mean, Fehlerbalken = delta_std). Die Baseline selbst
    (Differenz immer 0) wird weggelassen. Einzelne Schritte und kumulierte Schritte haben verschiedene Farben.
    """
    summary = pd.read_csv(RESULTS_DIR / "ablation_summary.csv")
    summary = summary[~summary["configuration"].str.startswith("baseline")]

    is_single = summary["configuration"].str.startswith("only ")
    colors = np.where(is_single, "tab:blue", "tab:orange")
    positions = np.arange(len(summary))

    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(positions, summary["delta_mean"], xerr=summary["delta_std"], color=colors, capsize=3)
    axis.axvline(0, color="black", linewidth=1)  # 0 = gleich wie die Baseline
    axis.set_yticks(positions)
    axis.set_yticklabels([translate_configuration(name) for name in summary["configuration"]])
    axis.invert_yaxis()  # erste Konfiguration oben
    axis.set_title("Ablation: Veränderung des Macro-F1 gegenüber der Baseline (ohne Reparatur)")
    axis.set_xlabel("Veränderung des Macro-F1 (Mittelwert und Standardabweichung über 3 Seeds)")
    axis.legend(handles=[Patch(color="tab:blue", label="Schritt einzeln"),
                         Patch(color="tab:orange", label="Schritte kumuliert")], loc="lower left")
    save_figure(figure, "ablation.png")


# ---------------------------------------------------------------------------
# Bild 6: Confusion Matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(train, schema):
    """Confusion Matrix des festen Modells auf dem Validierungsteil (Seed-42-Split), zeilenweise normiert.

    Ablauf wie in dummy_main.py: train_part und Validierungsteil (ohne Labels) werden mit clean()
    bereinigt, das feste Modell sagt die Validierungszeilen voraus. Jede Zeile der Matrix zeigt,
    wie sich die Zeilen eines echten Waldtyps auf die vorhergesagten Waldtypen verteilen.
    """
    target = schema["target"]
    train_part, validation_part = split_train_validation(train, schema)
    validation_labels = validation_part[target]
    validation_features = validation_part.drop(columns=[target])

    train_part_clean = quiet(pipeline.clean, train_part, schema, test=validation_features)
    validation_clean = quiet(pipeline.clean, validation_features, schema, train_clean=train_part_clean)
    predicted_labels = fit_predict(train_part_clean, validation_clean, schema)

    classes = sorted(validation_labels.unique())
    # normalize="true": jede Zeile (= echte Klasse) ergibt zusammen 1
    matrix = confusion_matrix(validation_labels, predicted_labels, labels=classes, normalize="true")

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for row in range(len(classes)):
        for column in range(len(classes)):
            # weißer Text auf dunklen Feldern, schwarzer Text auf hellen
            color = "white" if matrix[row, column] > 0.5 else "black"
            axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center", color=color)
    axis.set_xticks(range(len(classes)))
    axis.set_xticklabels(classes)
    axis.set_yticks(range(len(classes)))
    axis.set_yticklabels(classes)
    # die Validierungs-Labels stammen aus train.csv und enthalten selbst Label-Rauschen
    axis.set_title("Confusion Matrix auf dem Validierungsteil (Seed 42)\n"
                   "Anteile pro Waldtyp laut Label, die Labels enthalten selbst Fehler")
    axis.set_xlabel("Vorhergesagter Waldtyp")
    axis.set_ylabel("Waldtyp laut Label")
    figure.colorbar(image, ax=axis, label="Anteil")
    save_figure(figure, "confusion_matrix.png")


# ---------------------------------------------------------------------------

def main():
    start = time.perf_counter()
    with open(DATA_DIR / "schema.json", encoding="utf-8") as schema_file:
        schema = json.load(schema_file)
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    # train nach clean(), benutzt für Bild 2 und 3 (test wird wie in dummy_main.py nur zum Vergleich übergeben)
    train_clean = quiet(pipeline.clean, train, schema, test=test)

    plot_class_distribution(train, schema)
    plot_unit_errors_before_after(train, train_clean, schema)
    plot_train_test_distribution(train, test, train_clean, schema)
    plot_detection_precision_recall()
    plot_ablation()
    plot_confusion_matrix(train, schema)

    print(f"Laufzeit: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
