# Importe der Bibliotheken

# Importe für die Fehlerreparatur
import numpy as np
import pandas as pd

# Importe für die Fehlersuche
# import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

# Importe für clean
import contextlib
import io
#import pandas as pd
#from . import errors_find
#from . import errors_repair
#from . import errors_plot
#from . import import_basicdataset

################ Fehlerreparatur ################

# jede Klasse der Zielspalte hat nach dem Ausgleich mindestens diesen Anteil der größten Klasse
# (Macro-F1 gewichtet alle Klassen gleich: eine Klasse mit 265 Zeilen zählt so viel wie eine mit 20 000)
_MIN_CLASS_SHARE_OF_LARGEST = 0.10
# eine Spalte fügt nie mehr als diesen Anteil der aktuellen Zeilen hinzu (begrenzt Laufzeit und Overfitting)
_MAX_ADDED_SHARE = 0.5
# fester Seed: gleiche Daten ergeben immer die gleichen Kopien (der Score bleibt reproduzierbar)
_REPAIR_RANDOM_STATE = 0

# private Hilfsfunktionen

def _as_numbers(values):
    """Wandelt eine Spalte in float um (Leerzeichen werden entfernt, Komma gilt als Dezimaltrennzeichen).

    Werte, die keine Zahl sind, werden NaN (die füllt später repair_missing_values).
    """
    if values.dtype.kind in "ifb":
        return values.astype(float)
    text = values.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce")

# öffentliche Funktionen

def repair_wrong_datatypes(dataset, found_wrong_datatypes):
    """Wandelt Spalten, die als Text geliefert wurden, in Zahlen um. train + test.

    found_wrong_datatypes kommt von find_wrong_datatypes. Zellen ohne Zahl werden NaN und
    gehören damit zum Schritt "missing values" (der in clean() direkt danach läuft).
    Gibt den bereinigten Datensatz zurück.
    """
    print("-------------------------- Repair wrong datatypes -------------------------")
    cleaned_dataset = dataset.copy()
    for column, error in found_wrong_datatypes.items():
        if column not in cleaned_dataset.columns:
            continue
        cleaned_dataset[column] = _as_numbers(cleaned_dataset[column])
        print ("Converted {} from {} to float ({} values are no number)...".format(
            column, error["found"], len(error["rows"])))
    if not found_wrong_datatypes:
        print ("No wrong datatypes to repair...")
    return cleaned_dataset

def repair_categorical_values(dataset, found_categorical_values, train_clean=None):
    """Wandelt kategorische Textspalten in One-Hot-Spalten um (je Kategorie eine 0/1-Spalte). train + test.

    found_categorical_values kommt von find_categorical_values.
    train: die Kategorien kommen aus dem Datensatz selbst. Eine Textspalte ohne brauchbare Kategorien
           (nur ein Wert oder freier Text) wird ersatzlos entfernt, das Modell kann sie nicht lesen.
    test:  maßgeblich ist train_clean, damit train und test immer dieselben Spalten haben, auch wenn im
           Test Kategorien fehlen; unbekannte Werte werden 0 (keine Kategorie). Ist die Spalte in
           train_clean eine Zahl, wird der Text zu NaN (füllt danach repair_missing_values).
    Die Textspalte wird entfernt. Gibt den bereinigten Datensatz zurück.
    """
    print("-------------------------- Repair categorical values -------------------------")
    cleaned_dataset = dataset.copy()
    columns = [column for column in found_categorical_values if column in cleaned_dataset.columns]
    if train_clean is not None:
        # auch Spalten, die im Test kein Text sind (z. B. komplett leer), im Train aber kodiert wurden
        columns += [column for column in dataset.columns if column not in columns and column not in train_clean.columns]
    # längster Name zuerst: "Soil_Type" muss vor "Soil" kodiert werden, beide passen zu "Soil_Type_..."
    for column in sorted(columns, key=len, reverse=True):
        if train_clean is not None and column in train_clean.columns:
            cleaned_dataset[column] = _as_numbers(cleaned_dataset[column])
            print ("Set text in {} to missing, the column is numeric in train...".format(column))
            continue
        if train_clean is not None:
            # Test: die Kategorien sind die Endungen der One-Hot-Spalten in train_clean
            categories = [train_column[len(column) + 1:] for train_column in train_clean.columns
                          if train_column.startswith(column + "_") and train_column not in cleaned_dataset.columns]
            if not categories and column not in found_categorical_values:
                continue   # keine kodierte Spalte, z. B. eine Leakage-Spalte (wird später entfernt)
        else:
            categories = found_categorical_values[column]["categories"]
        values = cleaned_dataset[column].astype(str).str.strip()
        for category in categories:
            one_hot_column = "{}_{}".format(column, category)
            if one_hot_column not in cleaned_dataset.columns:
                cleaned_dataset[one_hot_column] = (values == category).astype(float)
        cleaned_dataset = cleaned_dataset.drop(columns=[column])
        print ("Encoded {} into {} one-hot columns...".format(column, len(categories)))
    if not found_categorical_values:
        print ("No categorical values to repair...")
    return cleaned_dataset

def repair_unit_errors(dataset, found_unit_errors):
    """Rechnet Zeilen, die in einer falschen Einheit gespeichert sind, zurück (Division durch den gefundenen Faktor). train + test.

    found_unit_errors kommt von find_unit_errors. Bereits entfernte Zeilen
    (z. B. durch repair_duplicates) werden übersprungen. Sind alle anderen Werte der Spalte
    ganze Zahlen, werden auch die umgerechneten Werte auf ganze Zahlen gerundet.
    Gibt den bereinigten Datensatz zurück.
    """
    print("-------------------------- Repair unit errors --------------------------")
    cleaned_dataset = dataset.copy()
    for column, error in found_unit_errors.items():
        if column not in cleaned_dataset.columns:
            continue
        rows = cleaned_dataset.index.intersection(error["rows"])
        converted_values = cleaned_dataset.loc[rows, column] / error["factor"]

        other_values = cleaned_dataset[column].drop(index=rows).dropna()
        if (other_values == other_values.round()).all():
            converted_values = converted_values.round()

        cleaned_dataset[column] = cleaned_dataset[column].astype(float)
        cleaned_dataset.loc[rows, column] = converted_values
        print ("Converted {} rows in {} ({}, divided by {})...".format(
            len(rows), column, error["unit"], error["factor"]))
    return cleaned_dataset

def repair_discordant_values(dataset, found_discordant_values):
    """Kappt discordant values auf den weitesten plausiblen Wert ihrer Spalte. train + test.

    found_discordant_values kommt von find_discordant_values. Der Wert wird nicht durch einen
    geratenen Wert ersetzt und die Zeile nicht entfernt: nur der unmögliche Wert wird auf
    "lower"/"upper" (den Rand der Spalte) gekappt.
    Gibt den bereinigten Datensatz zurück.
    """
    print("-------------------------- Repair discordant values -------------------------")
    cleaned_dataset = dataset.copy()
    for column, error in found_discordant_values.items():
        if column not in cleaned_dataset.columns:
            continue
        rows = cleaned_dataset.index.intersection(error["rows"])
        cleaned_dataset.loc[rows, column] = cleaned_dataset.loc[rows, column].clip(
            lower=error["lower"], upper=error["upper"])
        print ("Clipped {} values in {} to {} ... {}...".format(
            len(rows), column, error["lower"], error["upper"]))
    if not found_discordant_values:
        print ("No discordant values to repair...")
    return cleaned_dataset

def repair_missing_values(dataset, found_missing_values, schema, train_clean=None):
    """Ersetzt Platzhalter durch NaN und füllt alle fehlenden Werte auf. train + test.

    Fehlende Werte = nur Feature-Spalten (ohne schema["target"], das übernimmt
    repair_missing_labels). found_missing_values kommt von find_missing_values.
    Füllwert: Median für numerische Spalten, häufigster Wert für binäre Spalten.
    train: Füllwerte stammen aus dem Datensatz selbst.
    test:  Füllwerte stammen aus train_clean (nie etwas aus test lernen).
    Gibt den bereinigten Datensatz zurück.
    """
    print("-------------------------- Repair missing values --------------------------")
    cleaned_dataset = dataset.copy()
    reference = train_clean if train_clean is not None else cleaned_dataset
    number_of_filled_values = 0
    for column, missing in found_missing_values.items():
        if column not in cleaned_dataset.columns or column not in reference.columns:
            continue
        rows = cleaned_dataset.index.intersection(missing["rows"])
        cleaned_dataset[column] = cleaned_dataset[column].astype(float)
        cleaned_dataset.loc[rows, column] = np.nan

        # Füllwert ohne die fehlenden Zeilen (im Train sind sie jetzt NaN, train_clean ist schon sauber)
        reference_values = cleaned_dataset[column] if reference is cleaned_dataset else reference[column]
        if schema["columns"].get(column) == "binary":
            fill_value = reference_values.mode().iloc[0]
        else:
            fill_value = reference_values.median()

        cleaned_dataset[column] = cleaned_dataset[column].fillna(fill_value)
        number_of_filled_values += len(rows)
        print ("Filled {} values in {} with {} (placeholders: {})...".format(
            len(rows), column, fill_value, missing["placeholders"]))
    print ("Filled {} missing values in {} columns...".format(number_of_filled_values, len(found_missing_values)))
    return cleaned_dataset

def repair_missing_labels(dataset, found_missing_labels):
    """Entfernt alle Zeilen ohne Label (leere Zelle in schema["target"]). Nur train.

    Die Labels werden NICHT aufgefüllt: ein geratenes Label würde dem Modell falsche Antworten
    beibringen, deshalb werden diese Zeilen stattdessen entfernt. found_missing_labels kommt von
    find_missing_labels (Liste von Index-Labels). Bereits entfernte Zeilen
    (z. B. durch repair_duplicates) werden übersprungen.
    Gibt den bereinigten Datensatz zurück (die Index-Labels der verbleibenden Zeilen bleiben erhalten).
    """
    print("-------------------------- Repair missing labels --------------------------")
    rows_to_drop = dataset.index.intersection(found_missing_labels)
    cleaned_dataset = dataset.drop(index=rows_to_drop)
    print ("Dropped {} rows without label ({} found, {} already removed)...".format(
        len(rows_to_drop), len(found_missing_labels), len(found_missing_labels) - len(rows_to_drop)))
    return cleaned_dataset

def repair_duplicates(dataset, found_duplicates):
    """Entfernt doppelte Zeilen aus den Trainingsdaten.

    found_duplicates kommt von find_duplicates: eine Liste von Gruppen, das erste
    Element jeder Gruppe ist das Original und bleibt, alle anderen werden entfernt.
    Gibt den bereinigten Datensatz zurück (die Index-Labels der verbleibenden Zeilen bleiben erhalten).
    Nur train.
    """
    print("-------------------------- Repair duplicates --------------------------")
    rows_to_drop = [row for group in found_duplicates for row in group[1:]]
    cleaned_dataset = dataset.drop(index=rows_to_drop)

    # alle Zeilen, die zu einer Duplikatgruppe gehören (Originale + Kopien)
    number_of_duplicate_rows = sum(len(group) for group in found_duplicates)
    number_of_dropped_rows = len(dataset) - len(cleaned_dataset)
    print ("Dropped {} of {} duplicate rows ({} originals kept)...".format(
        number_of_dropped_rows, number_of_duplicate_rows, len(found_duplicates)))
    return cleaned_dataset

def repair_wrong_labels(dataset, found_wrong_labels):
    """Entfernt Zeilen mit falschen Labels. Nur train.

    found_wrong_labels kommt von find_wrong_labels. Entfernt werden
    - ALLE Zeilen jeder widersprüchlichen Gruppe (eine zu behalten hieße, ein zufälliges, evtl. falsches Label zu behalten)
    - alle Zeilen mit einem verdächtigen Label (das Label wird nicht korrigiert, eine falsche Vermutung würde schaden)
    Bereits entfernte Zeilen (z. B. durch repair_duplicates) werden übersprungen.
    Gibt den bereinigten Datensatz zurück (die Index-Labels der verbleibenden Zeilen bleiben erhalten).
    """
    print("-------------------------- Repair wrong labels --------------------------")
    rows_to_drop = [row for group in found_wrong_labels["conflicting_groups"] for row in group]
    rows_to_drop += found_wrong_labels["suspicious_rows"]
    rows_to_drop = dataset.index.intersection(rows_to_drop)
    cleaned_dataset = dataset.drop(index=rows_to_drop)
    print ("Dropped {} rows with wrong labels...".format(len(rows_to_drop)))
    return cleaned_dataset

def repair_leakages(dataset, found_leakages):
    """Entfernt die Leakage-Spalten. train + test.

    train: found_leakages kommt von find_leakages.
    test: found_leakages = die Spalten, die in train_clean fehlen (siehe clean()),
    damit train und test immer dieselben Spalten behalten.
    Gibt den bereinigten Datensatz zurück.
    """
    print("-------------------------- Repair leakages --------------------------")
    cleaned_dataset = dataset.drop(columns=found_leakages)
    print ("Dropped {} columns: {}...".format(len(found_leakages), found_leakages))
    return cleaned_dataset

def repair_distributional_differences(dataset, found_distributional_differences, schema):
    """Oversampling von unterrepräsentierten Gruppen und Klassen in den Trainingsdaten. Nur train.

    Es werden nur Zeilen der Trainingsdaten kopiert (mit Zurücklegen), nie Testzeilen.
    Zwei Schritte, in dieser Reihenfolge:
    - Spalten: für jede binäre Spalte, die in train seltener ist als in test (siehe
      find_distributional_differences), werden Zeilen mit Wert 1 kopiert, bis der Anteil dem Test entspricht.
    - Klassen: jede Klasse von schema["target"] wird auf mindestens
      _MIN_CLASS_SHARE_OF_LARGEST der größten Klasse angehoben. Macro-F1 gewichtet jede Klasse gleich,
      daher zählt eine Klasse mit 265 Zeilen genauso viel wie eine mit 20 000 Zeilen.

    found_distributional_differences kommt von find_distributional_differences.
    Gibt den Datensatz mit angehängten kopierten Zeilen zurück (die Originalzeilen behalten ihre Reihenfolge).
    """
    print("-------------------------- Repair distributional differences --------------------------")
    cleaned_dataset = dataset.copy()
    parts = [cleaned_dataset]

    for column, shares in found_distributional_differences.get("binary", {}).items():
        if column not in cleaned_dataset.columns:
            continue
        rows_with_value = cleaned_dataset[cleaned_dataset[column] == 1]
        if rows_with_value.empty:
            continue
        number_of_copies = int(round((shares["test"] - shares["train"]) * len(cleaned_dataset)))
        number_of_copies = min(number_of_copies, int(_MAX_ADDED_SHARE * len(cleaned_dataset)))
        if number_of_copies <= 0:
            continue
        parts.append(rows_with_value.sample(n=number_of_copies, replace=True, random_state=_REPAIR_RANDOM_STATE))
        print ("Copied {} rows with {} = 1 ({:.1%} -> {:.1%} of the test share)...".format(
            number_of_copies, column, shares["train"], shares["test"]))

    # Klassen: erst nach dem Oversampling der Spalten zählen, damit sich beide Schritte ergänzen
    target = schema["target"]
    if target in cleaned_dataset.columns:
        balanced_dataset = pd.concat(parts)
        number_of_rows_per_class = balanced_dataset[target].value_counts()
        minimum = int(_MIN_CLASS_SHARE_OF_LARGEST * number_of_rows_per_class.max())
        for label, count in number_of_rows_per_class.items():
            if count >= minimum:
                continue
            missing = minimum - count
            rows_of_class = balanced_dataset[balanced_dataset[target] == label]
            parts.append(rows_of_class.sample(n=missing, replace=True, random_state=_REPAIR_RANDOM_STATE))
            print ("Copied {} rows of class {} ({} -> {})...".format(missing, label, count, count + missing))

    repaired_dataset = pd.concat(parts).reset_index(drop=True)
    print ("Oversampled {} rows ({} -> {})...".format(
        len(repaired_dataset) - len(dataset), len(dataset), len(repaired_dataset)))
    return repaired_dataset

def repair_scaling(dataset, schema, train_clean=None):
    """Standardisiert die numerischen Feature-Spalten (Mittelwert 0, Standardabweichung 1). train + test.

    Die Kennzahlen stammen aus train_clean (im Test), sonst aus dem Datensatz selbst, damit train und
    test dieselbe Umrechnung bekommen. Konstante Spalten werden nicht verändert.
    Der Schritt ist absichtlich nicht in clean() eingebunden: das feste Modell (LightGBM) ist gegenüber
    monotonen Transformationen invariant, eine Skalierung ändert keine Vorhersage.
    Gibt den bereinigten Datensatz zurück.
    """
    print("-------------------------- Repair scaling -------------------------")
    cleaned_dataset = dataset.copy()
    reference = train_clean if train_clean is not None else cleaned_dataset
    for column in _feature_columns(dataset, schema, "numeric"):
        if column not in reference.columns:
            continue
        mean = reference[column].mean()
        spread = reference[column].std()
        if pd.isna(spread) or spread == 0:
            continue
        cleaned_dataset[column] = (cleaned_dataset[column] - mean) / spread
        print ("Scaled {} with mean {:.2f} and std {:.2f}...".format(column, mean, spread))
    return cleaned_dataset

# Platzhalter: hier können später Funktionen zum Reparieren weiterer Fehler ergänzt werden
def repair_other_errors(found_other_errors):
    # hier Docstring ergänzen
    # TBD: hier umsetzen, bei Bedarf auch Parameter ergänzen

    # z. B. werden die reparierten weiteren Fehler als Liste mit Zeilennummern gespeichert
    dataset_numbers = [0,1]
    repaired_other_errors = [dataset_numbers]
    return repaired_other_errors


################ Fehlersuche ################

# private Hilfsfunktionen

# eine echte Messung wiederholt ihre Werte, eine id-ähnliche Spalte (z. B. Survey_ID) hat fast in jeder Zeile einen neuen Wert.
# mehr als 80 % eindeutige Werte -> id-ähnlich (unsere Daten: Survey_ID 0.94, nächstes echtes Feature 0.10)
_ID_LIKE_UNIQUE_RATIO = 0.8

def _find_id_like_columns(dataset, schema):
    """Gibt die Namen der id-ähnlichen Spalten zurück (fast jeder Wert eindeutig).

    schema["id"] und schema["target"] werden nicht geprüft, außerdem werden binäre
    Spalten übersprungen (sie können nie id-ähnlich sein).
    """
    id_like_columns = []
    for column, column_type in schema["columns"].items():
        if column in (schema["id"], schema["target"]) or column_type == "binary":
            continue
        if column not in dataset.columns:
            continue
        unique_ratio = dataset[column].nunique() / len(dataset)
        if unique_ratio > _ID_LIKE_UNIQUE_RATIO:
            id_like_columns.append(column)
    return id_like_columns

def _feature_columns(dataset, schema, column_type=None):
    """Gibt die Feature-Spalten von dataset zurück (ohne id, ohne target), optional nur eines Typs ("numeric"/"binary")."""
    return [column for column, current_type in schema["columns"].items()
            if column not in (schema["id"], schema["target"])
            and column in dataset.columns
            and (column_type is None or current_type == column_type)]

def _group_identical_rows(dataset, schema, include_target):
    """Gibt Gruppen von Zeilen zurück, die in allen verglichenen Spalten identisch sind.

    schema["id"] und id-ähnliche Spalten werden nie verglichen (Kopien unterscheiden sich nur dort).
    include_target=True:  das Target wird mitverglichen -> echte Kopien (find_duplicates).
    include_target=False: nur Features -> auch Gruppen mit unterschiedlichen Labels (find_wrong_labels).

    Gibt eine Liste von Gruppen zurück (Listen von Index-Labels, sortiert, erstes Element = erstes Vorkommen).
    Es werden nur Gruppen mit mindestens zwei Zeilen zurückgegeben.
    """
    ignore = {schema["id"]} | set(_find_id_like_columns(dataset, schema))
    if not include_target:
        ignore.add(schema["target"])
    compare_columns = [column for column in dataset.columns if column not in ignore]

    # keep=False markiert jede Zeile einer Gruppe, nicht nur die Kopien
    is_duplicate = dataset.duplicated(subset=compare_columns, keep=False)
    duplicate_rows = dataset[is_duplicate]

    # sort=False + dropna=False: Gruppen in der Reihenfolge ihres Auftretens, NaN gilt als gleicher Wert
    groups = duplicate_rows.groupby(compare_columns, sort=False, dropna=False).groups
    return [[int(row) for row in sorted(group_rows)] for group_rows in groups.values()]

# bekannte Umrechnungsfaktoren (falsche Einheit / richtige Einheit)
_UNIT_FACTORS = {"feet instead of meters": 3.28084,
                 "x10": 10.0,
                 "centimeters instead of meters": 100.0,
                 "millimeters instead of meters": 1000.0}
# zwischen den zwei Wertegruppen muss ein leerer Bereich liegen: nächster Wert mindestens ca. 28 % größer (Log-Lücke 0.25)
# (unsere Daten: Elevation 0.48, alle anderen Spalten höchstens 0.15)
_UNIT_MIN_LOG_GAP = 0.25
# das Median-Verhältnis der beiden Gruppen darf höchstens etwa 5 % vom Faktor abweichen
_UNIT_FACTOR_TOLERANCE = 0.05

# ein Platzhalter (z. B. -999) liegt außerhalb von Q1 - 3*IQR ... Q3 + 3*IQR seiner Spalte,
# kommt mindestens _PLACEHOLDER_MIN_COUNT-mal vor und macht den Großteil der Ausreißer dieser Spalte aus
_PLACEHOLDER_IQR_FACTOR = 3
_PLACEHOLDER_MIN_COUNT = 20
_PLACEHOLDER_MIN_SHARE_OF_OUTLIERS = 0.5
# zweite Regel: ein negativer Wert, der mindestens _PLACEHOLDER_MIN_COUNT-mal in einer Spalte ohne andere
# negative Werte vorkommt, ist ein Platzhalter, auch innerhalb der IQR-Grenzen (z. B. -999 in einer Entfernung)

# hat eine Spalte mehr eindeutige Werte als diesen Anteil ihrer Zeilen, ist sie freier Text und keine Kategorie
_CATEGORICAL_MAX_UNIQUE_SHARE = 0.5

# öffentliche Funktionen
def find_categorical_values(dataset, schema):
    """Findet Spalten mit Textwerten, die Kategorien sind (z. B. "lehmig", "sandig").

    Nach dem Schritt "wrong datatypes" bleiben nur Spalten übrig, deren Werte wirklich Text sind.
    id und target werden nicht geprüft. Spalten mit nur einem Wert oder mit mehr unterschiedlichen
    Werten als _CATEGORICAL_MAX_UNIQUE_SHARE der Zeilen (freier Text) haben keine brauchbaren
    Kategorien: sie werden mit leerer Liste gemeldet. train + test.

    Gibt ein Dictionary {Spalte: {"categories": [Werte]}} zurück,
    z. B. {"Soil_Name": {"categories": ["lehmig", "sandig"]}}
    """
    print("-------------------------- Find categorical values -------------------------")
    found_categorical_values = {}
    for column in _feature_columns(dataset, schema):
        values = dataset[column]
        if values.dtype.kind in "ifb":
            continue
        categories = sorted({str(category).strip() for category in values.dropna().unique()})
        if len(categories) < 2 or len(categories) > _CATEGORICAL_MAX_UNIQUE_SHARE * len(values):
            categories = []
        found_categorical_values[column] = {"categories": categories}

    for column, categorical in found_categorical_values.items():
        print ("Found {} categories in {}: {}...".format(
            len(categorical["categories"]), column, categorical["categories"][:5]))
    if not found_categorical_values:
        print ("Found no categorical values...")
    return found_categorical_values

def find_wrong_datatypes(dataset, schema):
    """Findet Spalten, deren Werte nicht als Zahl gespeichert sind (z. B. "2783" oder "6,5" als Text).

    Erwartet wird der Typ aus schema["columns"]: "numeric" und "binary" müssen Zahlen sein,
    sonst kann das Modell die Spalte nicht lesen. id und target werden nicht geprüft.
    Reine Textspalten ohne eine einzige Zahl gelten nicht als Zahlenspalte und bleiben unangetastet.
    train + test.

    Gibt ein Dictionary {Spalte: {"expected": Typ, "found": dtype, "rows": [Index-Labels]}} zurück,
    z. B. {"Elevation": {"expected": "numeric", "found": "object", "rows": [3, 17, ...]}}
    (rows = Zellen, die keine Zahl sind; leer, wenn nur der dtype falsch ist).
    """
    print("-------------------------- Find wrong datatypes --------------------------")
    found_wrong_datatypes = {}
    for column in _feature_columns(dataset, schema):
        values = dataset[column]
        if values.dtype.kind in "ifb":
            continue
        numbers = _as_numbers(values)
        if not numbers.notna().any():
            continue
        is_no_number = numbers.isna() & values.notna()
        found_wrong_datatypes[column] = {"expected": schema["columns"][column],
                                         "found": str(values.dtype),
                                         "rows": [int(row) for row in dataset.index[is_no_number]]}

    for column, error in found_wrong_datatypes.items():
        print ("Found {} as {} instead of {} ({} values are no number)...".format(
            column, error["found"], error["expected"], len(error["rows"])))
    if not found_wrong_datatypes:
        print ("Found no wrong datatypes...")
    return found_wrong_datatypes

def find_unit_errors(dataset, schema):
    """Findet numerische Spalten, in denen einige Zeilen in einer falschen Einheit gespeichert sind.

    Idee: Eine solche Spalte zerfällt in zwei getrennte Wertegruppen (mit einem leeren Bereich
    dazwischen), und die obere Gruppe geteilt durch einen bekannten Faktor liegt im Bereich
    der unteren Gruppe (z. B. Elevation teilweise in Fuß statt Metern, Faktor 3.28).
    Nur die obere Hälfte der Werte wird nach der Lücke durchsucht, die falsche Einheit ist die Minderheit.
    id-ähnliche Spalten (z. B. Survey_ID) werden übersprungen. train + test.

    Gibt ein Dictionary {Spalte: {"unit": Name, "factor": Faktor, "rows": [Index-Labels]}} zurück,
    z. B. {"Elevation": {"unit": "feet instead of meters", "factor": 3.28084, "rows": [3, 17, ...]}}
    """
    print("-------------------------- Find unit errors --------------------------")
    id_like_columns = _find_id_like_columns(dataset, schema)
    found_unit_errors = {}
    for column in _feature_columns(dataset, schema, "numeric"):
        if column in id_like_columns:
            continue
        values = dataset[column].dropna()
        values = values[values > 0]
        upper_half = np.sort(values[values >= values.median()].unique())
        if len(upper_half) < 2:
            continue

        # größte Lücke zwischen benachbarten Werten (auf Log-Skala, also ein Verhältnis)
        log_gaps = np.diff(np.log(upper_half))
        gap_position = int(np.argmax(log_gaps))
        if log_gaps[gap_position] < _UNIT_MIN_LOG_GAP:
            continue
        threshold = np.sqrt(upper_half[gap_position] * upper_half[gap_position + 1])
        lower_group = values[values <= threshold]
        upper_group = values[values > threshold]

        # welcher bekannte Faktor passt am besten zum Verhältnis der beiden Gruppen?
        ratio = upper_group.median() / lower_group.median()
        unit, factor = min(_UNIT_FACTORS.items(), key=lambda unit_factor: abs(np.log(ratio / unit_factor[1])))
        factor_fits = abs(np.log(ratio / factor)) < _UNIT_FACTOR_TOLERANCE
        # die umgerechnete obere Gruppe muss im Bereich der unteren Gruppe liegen
        range_fits = (upper_group.min() / factor >= lower_group.min() * 0.9
                      and upper_group.max() / factor <= lower_group.max() * 1.1)
        if factor_fits and range_fits:
            found_unit_errors[column] = {"unit": unit, "factor": factor,
                                         "rows": [int(row) for row in upper_group.index]}

    for column, error in found_unit_errors.items():
        print ("Found {} rows in {} with {} (factor {})...".format(
            len(error["rows"]), column, error["unit"], error["factor"]))
    if not found_unit_errors:
        print ("Found no unit errors...")
    return found_unit_errors

# IQR = Interquartilsabstand (interquartile range) = Q3 - Q1: die Spanne, in der die mittleren 50 % der Werte liegen
# (Q1: 25 % der Werte sind kleiner, Q3: 75 % sind kleiner). Beispiel: Q1 = 100, Q3 = 200 -> IQR = 100,
# mit Faktor 10 ist dann alles unter 100 - 1000 = -900 oder über 200 + 1000 = 1200 auffällig
# ein discordant value liegt mehr als so viele IQR außerhalb seiner Spalte: das schafft nur ein Übertragungsfehler
# (ein seltener, aber echter Wert, z. B. die größte Höhe, bleibt deutlich innerhalb)
_DISCORDANT_IQR_FACTOR = 10
# liegt mehr als dieser Anteil einer Spalte so weit außerhalb, ist es eine eigene Gruppe und kein Einzelfehler
_DISCORDANT_MAX_SHARE = 0.01

def find_discordant_values(dataset, schema):
    """Findet einzelne Werte, die so weit außerhalb ihrer Spalte liegen, dass sie nur Übertragungsfehler sind.

    Ein discordant value ist ein falscher Wert (z. B. 99999 in einer Spalte mit Werten um 200),
    ein Ausreißer dagegen ein seltener, aber echter Wert. Abgrenzung zu den Platzhaltern
    (find_missing_values): Platzhalter kommen häufig vor, ein discordant value ist ein Einzelfall.
    Liegen mehr als _DISCORDANT_MAX_SHARE der Zeilen so weit außerhalb, ist es eine eigene Gruppe
    und die Spalte wird nicht gemeldet.
    Nur numerische Spalten, id-ähnliche Spalten werden übersprungen. train + test.

    Gibt ein Dictionary {Spalte: {"lower": Wert, "upper": Wert, "rows": [Index-Labels]}} zurück,
    z. B. {"Elevation": {"lower": -1200.0, "upper": 4100.0, "rows": [42]}}
    """
    print("-------------------------- Find discordant values -------------------------")
    found_discordant_values = {}
    id_like_columns = set(_find_id_like_columns(dataset, schema))
    for column in _feature_columns(dataset, schema, "numeric"):
        if column in id_like_columns:
            continue
        values = dataset[column].dropna()
        if len(values) < 2:
            continue
        first_quartile, third_quartile = values.quantile([0.25, 0.75])
        spread = third_quartile - first_quartile
        if spread == 0:
            continue
        lower, upper = first_quartile - _DISCORDANT_IQR_FACTOR * spread, third_quartile + _DISCORDANT_IQR_FACTOR * spread

        # ein häufiger Extremwert ist ein Platzhalter oder eine echte Teilgruppe, nie ein einzelner Übertragungsfehler
        rare_values = values.value_counts()[values.value_counts() < _PLACEHOLDER_MIN_COUNT].index
        is_discordant = dataset[column].isin(rare_values) & ((dataset[column] < lower) | (dataset[column] > upper))
        rows = [int(row) for row in dataset.index[is_discordant]]
        if rows and len(rows) <= _DISCORDANT_MAX_SHARE * len(dataset):
            found_discordant_values[column] = {"lower": float(lower), "upper": float(upper), "rows": rows}

    for column, error in found_discordant_values.items():
        print ("Found {} discordant values in {} (outside {:.1f} ... {:.1f})...".format(
            len(error["rows"]), column, error["lower"], error["upper"]))
    if not found_discordant_values:
        print ("Found no discordant values...")
    return found_discordant_values

def find_missing_values(dataset, schema):
    """Findet fehlende Werte in den Feature-Spalten (ohne id, ohne target, siehe find_missing_labels).

    Zwei Arten:
    - echte NaN
    - versteckte Platzhalter (nur numerische Spalten, z. B. -999): ein Wert liegt weit außerhalb
      des normalen Bereichs der Spalte (Q1 - 3*IQR ... Q3 + 3*IQR), kommt oft vor und macht
      den Großteil der Ausreißer dieser Spalte aus (einzelne seltene Ausreißer sind keine Platzhalter).
    - zweite Regel (nur numerische Spalten): ein negativer Wert, der mindestens _PLACEHOLDER_MIN_COUNT-mal
      vorkommt, während alle anderen Werte der Spalte nicht negativ sind (z. B. -999 in einer Entfernung,
      auch wenn er innerhalb der IQR-Grenzen liegt). Spalten mit echten negativen Werten sind nicht betroffen.
    train + test.

    Gibt ein Dictionary {Spalte: {"placeholders": [Werte], "rows": [Index-Labels]}} zurück,
    z. B. {"Hillshade_3pm": {"placeholders": [-999.0], "rows": [5, 42, ...]}}
    """
    print("-------------------------- Find missing values --------------------------")
    found_missing_values = {}
    numeric_columns = _feature_columns(dataset, schema, "numeric")
    for column in _feature_columns(dataset, schema):
        values = dataset[column]
        is_missing = values.isna()
        placeholders = []

        if column in numeric_columns:
            first_quartile, third_quartile = values.quantile([0.25, 0.75])
            spread = third_quartile - first_quartile
            lower_fence = first_quartile - _PLACEHOLDER_IQR_FACTOR * spread
            upper_fence = third_quartile + _PLACEHOLDER_IQR_FACTOR * spread
            outliers = values[(values < lower_fence) | (values > upper_fence)]
            for value, count in outliers.value_counts().items():
                if count >= _PLACEHOLDER_MIN_COUNT and count >= _PLACEHOLDER_MIN_SHARE_OF_OUTLIERS * len(outliers):
                    placeholders.append(float(value))
            # zweite Regel: negativer Wert in einer Spalte ohne andere negative Werte
            for value, count in values[values < 0].value_counts().items():
                other_negatives = ((values < 0) & (values != value)).sum()
                if count >= _PLACEHOLDER_MIN_COUNT and other_negatives == 0 and float(value) not in placeholders:
                    placeholders.append(float(value))
            is_missing = is_missing | values.isin(placeholders)

        if is_missing.any():
            found_missing_values[column] = {"placeholders": placeholders,
                                            "rows": [int(row) for row in dataset.index[is_missing]]}

    for column, missing in found_missing_values.items():
        print ("Found {} missing values in {} (placeholders: {})...".format(
            len(missing["rows"]), column, missing["placeholders"]))
    if not found_missing_values:
        print ("Found no missing values...")
    return found_missing_values

def find_missing_labels(dataset, schema):
    """Findet Zeilen ohne Label (leere Zelle in schema["target"]). Nur train.

    Leer = NaN oder ein String, der leer ist / nur aus Leerzeichen besteht. In unseren Daten
    gibt es keine, aber die geheime Variante könnte welche enthalten.

    Gibt eine Liste von Index-Labels von dataset zurück, z. B. [7, 120, 3051]
    """
    print("-------------------------- Find missing labels --------------------------")
    labels = dataset[schema["target"]]
    is_missing = labels.isna() | (labels.astype(str).str.strip() == "")
    found_missing_labels = [int(row) for row in dataset.index[is_missing]]
    print ("Found {} rows without label...".format(len(found_missing_labels)))
    return found_missing_labels

def find_duplicates(dataset, schema):
    """Findet Gruppen identischer Zeilen in den Trainingsdaten.

    Verglichen werden alle Spalten außer der id-Spalte (schema["id"]) und id-ähnlichen
    Spalten (z. B. Survey_ID, gefunden von _find_id_like_columns), da sich die
    Kopien nur dort unterscheiden. Die Target-Spalte WIRD verglichen: hier werden nur echte
    Kopien (gleiche Features UND gleiches Label) gefunden. Gruppen mit gleichen Features,
    aber unterschiedlichen Labels sind Labelfehler und gehören zu find_wrong_labels.

    Gibt eine Liste von Gruppen zurück, jede Gruppe ist eine Liste von Index-Labels von dataset.
    Das erste Element einer Gruppe ist das erste Vorkommen ("Original", bleibt erhalten),
    alle folgenden Elemente sind die Kopien, die entfernt werden können.
    z. B. [[12, 87, 403], [55, 901]]
    """
    print("-------------------------- Find duplicates --------------------------")
    found_duplicates = _group_identical_rows(dataset, schema, include_target=True)

    # Kopien = alle Zeilen einer Gruppe außer der ersten (dem Original)
    number_of_copies = sum(len(group) - 1 for group in found_duplicates)
    print ("Found {} duplicates (copies) in {} groups...".format(number_of_copies, len(found_duplicates)))
    return found_duplicates

# ein Label ist verdächtig, wenn ein Modell, das die Zeile nicht gesehen hat, ihm weniger als _SUSPICIOUS_MAX_PROBABILITY gibt
# (streng, Standard). vorsichtige Variante (strict=False): UND eine andere Klasse bekommt mindestens _SUSPICIOUS_MIN_OTHER
_SUSPICIOUS_MAX_PROBABILITY = 0.05
_SUSPICIOUS_MIN_OTHER = 0.9

def find_wrong_labels(dataset, schema, strict=True):
    """Findet Zeilen, deren Label (wahrscheinlich) falsch ist. Nur train.

    Zwei Arten:
    - widersprüchliche Duplikate: Zeilen mit gleichen Features, aber UNTERSCHIEDLICHEN Labels
      (mindestens ein Label ist falsch, wir wissen nicht, welches).
    - verdächtige Labels: die Kreuzvalidierung (cross_val_predict) liefert für jede Zeile die
      Wahrscheinlichkeit jeder Klasse von einem Modell, das diese Zeile im Training nicht gesehen hat.
      Bekommt das eigene Label der Zeile weniger als _SUSPICIOUS_MAX_PROBABILITY, gilt die Zeile als
      verdächtig (strict=False verlangt zusätzlich eine sichere andere Klasse, siehe unten).

    strict=True (Standard, streng, so läuft clean()): nur das eigene Label < _SUSPICIOUS_MAX_PROBABILITY
    zählt, die andere Klasse muss nicht sicher sein. Fand in evaluation.py deutlich mehr falsche Labels
    (Recall ca. 0.8 statt 0.08 bzw. 0.16 bei eingebautem Rauschen), mit mehr Fehlalarmen in kleinen Klassen.
    strict=False (vorsichtig): zusätzlich muss eine andere Klasse mindestens _SUSPICIOUS_MIN_OTHER bekommen.
    Der Parameter bleibt, damit evaluation.py beide Varianten vergleichen kann.

    Gibt ein Dictionary {"conflicting_groups": [[Index-Labels], ...], "suspicious_rows": [Index-Labels]} zurück
    """
    print("-------------------------- Find wrong labels --------------------------")
    target = schema["target"]
    labels = dataset[target]

    # 1. widersprüchliche Duplikate
    conflicting_groups = []
    for group in _group_identical_rows(dataset, schema, include_target=False):
        if labels.loc[group].nunique() > 1:
            conflicting_groups.append(group)
    conflicting_rows = [row for group in conflicting_groups for row in group]
    print ("Found {} conflicting groups ({} rows)...".format(len(conflicting_groups), len(conflicting_rows)))

    # 2. verdächtige Labels (Zeilen widersprüchlicher Gruppen werden ohnehin entfernt, id-ähnliche Spalten würden das Label verraten)
    checked = dataset[~dataset.index.isin(conflicting_rows) & labels.notna()]
    id_like_columns = _find_id_like_columns(dataset, schema)
    features = [column for column in _feature_columns(dataset, schema) if column not in id_like_columns]
    model = LGBMClassifier(random_state=0, n_jobs=4, verbose=-1)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    probabilities = cross_val_predict(model, checked[features], checked[target], cv=folds, method="predict_proba")
    classes = sorted(checked[target].unique())

    suspicious_rows = []
    for position, row in enumerate(checked.index):
        label = checked[target].iloc[position]
        own_probability = probabilities[position][classes.index(label)]
        other_probabilities = [probability for other, probability in zip(classes, probabilities[position]) if other != label]
        other_is_confident = strict or max(other_probabilities) >= _SUSPICIOUS_MIN_OTHER
        if own_probability < _SUSPICIOUS_MAX_PROBABILITY and other_is_confident:
            suspicious_rows.append(int(row))
    print ("Found {} suspicious labels in {} checked rows...".format(len(suspicious_rows), len(checked)))
    suspicious_per_class = labels.loc[suspicious_rows].value_counts().sort_index()
    for label, count in suspicious_per_class.items():
        print ("  class {}: {} of {} rows suspicious".format(label, count, (labels == label).sum()))

    return {"conflicting_groups": conflicting_groups, "suspicious_rows": suspicious_rows}

def find_leakages(dataset, schema):
    """Findet Spalten, die Label-Informationen verraten (Leakage). Nur train.

    Eine Leakage-Spalte ist id-ähnlich (fast jeder Wert eindeutig, z. B. Survey_ID): in train kann sie
    Label-Informationen tragen, in test ist sie nutzlos. Nutzt _find_id_like_columns, keine festen Namen.

    Gibt eine Liste von Spaltennamen zurück, z. B. ["Survey_ID"]
    """
    print("-------------------------- Find leakages --------------------------")
    found_leakages = _find_id_like_columns(dataset, schema)
    print ("Found {} leaking columns: {}...".format(len(found_leakages), found_leakages))
    return found_leakages

# eine binäre Spalte gilt als unterschiedlich verteilt, wenn der Anteil um mindestens so viele Prozentpunkte
# UND um mindestens diesen Anteil relativ zum Testanteil abweicht (keine festen Werte aus unseren Daten)
_DISTRIBUTION_MIN_SHARE_DIFFERENCE = 0.005
_DISTRIBUTION_MIN_RELATIVE_DIFFERENCE = 0.25
# numerische Spalten werden nur gemeldet, nie repariert (ein verschobener Median kann auch ein echter Unterschied sein)
_DISTRIBUTION_MIN_NUMERIC_DEVIATION = 0.10

def find_distributional_differences(train_dataset, test_dataset, schema):
    """Findet binäre Spalten, die in train und in test unterschiedlich verteilt sind.

    Die Testdaten (ohne Labels) geben den Zielanteil vor, die Trainingsdaten werden später
    repariert (nie umgekehrt). Verglichen wird der Anteil der Einsen pro binärer Spalte; numerische
    Spalten werden nur gemeldet, da ein verschobener Median ein echter Unterschied der Gebiete sein kann.
    Die Schwellenwerte sind relativ, damit nichts an unsere Spaltennamen oder Werte gebunden ist.

    Gibt ein Dictionary {"binary": {Spalte: {"train": Anteil, "test": Anteil}},
                         "numeric": {Spalte: {"train": Median, "test": Median}}} zurück,
    z. B. {"binary": {"Wilderness_Area_3": {"train": 0.016, "test": 0.063}}, "numeric": {}}
    """
    print("-------------------------- Find distributional differences --------------------------")
    found_distributional_differences = {"binary": {}, "numeric": {}}
    if test_dataset is None:
        print("No test data handed in, nothing to compare...")
        return found_distributional_differences

    id_like_columns = set(_find_id_like_columns(train_dataset, schema))
    for column, column_type in schema["columns"].items():
        if column in (schema["id"], schema["target"]) or column in id_like_columns:
            continue
        if column not in train_dataset.columns or column not in test_dataset.columns:
            continue
        # test wird unbereinigt übergeben: Zahlen können dort noch als Text gespeichert sein
        train_values = _as_numbers(train_dataset[column]).dropna()
        test_values = _as_numbers(test_dataset[column]).dropna()
        if train_values.empty or test_values.empty:
            continue

        if column_type == "binary":
            train_share, test_share = float(train_values.mean()), float(test_values.mean())
            difference = abs(train_share - test_share)
            if (difference >= _DISTRIBUTION_MIN_SHARE_DIFFERENCE
                    and difference >= _DISTRIBUTION_MIN_RELATIVE_DIFFERENCE * test_share):
                found_distributional_differences["binary"][column] = {"train": train_share, "test": test_share}
        elif column_type == "numeric":
            train_median, test_median = float(train_values.median()), float(test_values.median())
            if test_median != 0 and abs(train_median - test_median) >= _DISTRIBUTION_MIN_NUMERIC_DEVIATION * abs(test_median):
                found_distributional_differences["numeric"][column] = {"train": train_median, "test": test_median}

    for column, shares in found_distributional_differences["binary"].items():
        print ("{}: {:.1%} in train, {:.1%} in test...".format(column, shares["train"], shares["test"]))
    if not found_distributional_differences["binary"]:
        print("Found no distributional differences in binary columns...")
    for column, shares in found_distributional_differences["numeric"].items():
        print ("{}: median {:.1f} in train, {:.1f} in test (reported only)...".format(
            column, shares["train"], shares["test"]))
    return found_distributional_differences

def compare_datasets(train_dataset, test_dataset, schema):
    """Vergleicht train und test Spalte für Spalte und meldet die Unterschiede. Ohne Reparatur.

    Ergänzt find_distributional_differences: dort werden binäre Spalten repariert, hier stehen für
    jede Feature-Spalte die Kennzahlen beider Dateien nebeneinander (Fehlwertquote, Median und Bereich
    bzw. Anteil der Einsen), damit vor dem Bereinigen sichtbar ist, welche Unterschiede es gibt.
    Gemeldet wird, was die Schwellen aus find_distributional_differences überschreitet.
    Nur fürs Protokoll, clean() ruft die Funktion nicht auf.

    Gibt ein Dictionary {Spalte: {"train": {...}, "test": {...}, "difference": bool}} zurück,
    z. B. {"Wilderness_Area_3": {"train": {"missing": 0.0, "ones": 0.016},
                                 "test": {"missing": 0.0, "ones": 0.063}, "difference": True}}
    """
    print("-------------------------- Compare datasets -------------------------")
    comparison = {}
    if test_dataset is None:
        print("No test data handed in, nothing to compare...")
        return comparison

    id_like_columns = set(_find_id_like_columns(train_dataset, schema))
    for column, column_type in schema["columns"].items():
        if column in (schema["id"], schema["target"]) or column in id_like_columns:
            continue
        if column not in train_dataset.columns or column not in test_dataset.columns:
            continue
        train_values = _as_numbers(train_dataset[column]).dropna()
        test_values = _as_numbers(test_dataset[column]).dropna()
        if train_values.empty or test_values.empty:
            continue

        entry = {"train": {"missing": float(train_dataset[column].isna().mean())},
                 "test": {"missing": float(test_dataset[column].isna().mean())}}
        if column_type == "binary":
            entry["train"]["ones"], entry["test"]["ones"] = float(train_values.mean()), float(test_values.mean())
            share_difference = abs(entry["train"]["ones"] - entry["test"]["ones"])
            relative_difference = (share_difference >= _DISTRIBUTION_MIN_SHARE_DIFFERENCE
                                   and share_difference >= _DISTRIBUTION_MIN_RELATIVE_DIFFERENCE * entry["test"]["ones"])
        else:
            for part, values in (("train", train_values), ("test", test_values)):
                entry[part].update({"median": float(values.median()),
                                    "min": float(values.min()), "max": float(values.max())})
            median_difference = abs(entry["train"]["median"] - entry["test"]["median"])
            relative_difference = (entry["test"]["median"] != 0
                                   and median_difference >= _DISTRIBUTION_MIN_NUMERIC_DEVIATION * abs(entry["test"]["median"]))
        missing_difference = abs(entry["train"]["missing"] - entry["test"]["missing"])
        entry["difference"] = bool(relative_difference or missing_difference >= _DISTRIBUTION_MIN_SHARE_DIFFERENCE)
        comparison[column] = entry

    for column, entry in comparison.items():
        if not entry["difference"]:
            continue
        if "ones" in entry["train"]:
            print ("{}: {:.1%} ones in train, {:.1%} in test (missing {:.1%} / {:.1%})...".format(
                column, entry["train"]["ones"], entry["test"]["ones"],
                entry["train"]["missing"], entry["test"]["missing"]))
        else:
            print ("{}: median {:.1f} in train, {:.1f} in test, min/max train {:.1f}/{:.1f}, test {:.1f}/{:.1f}...".format(
                column, entry["train"]["median"], entry["test"]["median"],
                entry["train"]["min"], entry["train"]["max"], entry["test"]["min"], entry["test"]["max"]))
    number_of_differences = sum(1 for entry in comparison.values() if entry["difference"])
    print ("Found {} of {} compared columns with differences...".format(number_of_differences, len(comparison)))
    return comparison

# Platzhalter: hier können später Funktionen zum Finden weiterer Fehler ergänzt werden
def find_other_errors(dataset):
    # hier Docstring ergänzen
    # TBD: hier umsetzen, bei Bedarf auch Parameter ergänzen

    # z. B. werden die gefundenen weiteren Fehler als Liste mit Zeilennummern gespeichert
    dataset_numbers = [0,1]
    found_other_errors = [dataset_numbers]
    return found_other_errors



################ clean.py ################

# private Hilfsfunktionen
def _quiet(function, *args, **kwargs):
    """Ruft eine Funktion auf und unterdrückt dabei alle print-Ausgaben.

    Nach dem Aufruf wird wieder normal ausgegeben, auch wenn die Funktion mit einem Fehler abbricht.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)

# öffentliche Funktionen
def get_skip_list():
    # Reihenfolge = Reihenfolge, in der die Schritte in clean() laufen
    return ["wrong datatypes", "categorical values", "unit errors", "missing values", "discordant values",
            "missing labels", "duplicates", "wrong labels", "leakages", "distributional differences", "other"]

def clean(df: pd.DataFrame, schema: dict, train_clean: pd.DataFrame | None = None,
          test: pd.DataFrame | None = None, skip=None, quiet: bool = False) -> pd.DataFrame:
    if quiet:
        # gleicher Durchlauf ohne Ausgaben, nur Start und Ende werden gemeldet
        print ("cleaning the dataset started...")
        df_clean = _quiet(clean, df, schema, train_clean=train_clean, test=test, skip=skip)
        print ("cleaning the dataset finished...")
        return df_clean

    if skip is None:
        skip = []

    target = schema["target"]
    is_train = target in df.columns

    df = df.copy()

    if is_train:
        # hier dürfen Zeilen entfernt werden, test dient nur zum Vergleich (nie Testzeilen in train kopieren)
        print("\n-------------------------------------------------------------------")
        print("-------------------------- Train Finding --------------------------")
        print("-------------------------------------------------------------------")
        print ("Finding dataset errors started...\n")
        if "wrong datatypes" not in skip:
            wrong_datatypes = find_wrong_datatypes(df, schema)
            # alle folgenden Schritte vergleichen Zahlen -> schon hier umwandeln
            df = repair_wrong_datatypes(df, wrong_datatypes)
        if "categorical values" not in skip:
            categorical_values = find_categorical_values(df, schema)
            df = repair_categorical_values(df, categorical_values)
        if "duplicates" not in skip:
            duplicates = find_duplicates(df, schema)
        if "unit errors" not in skip:
            unit_errors = find_unit_errors(df, schema)
        if "missing values" not in skip:
            missing_values = find_missing_values(df, schema)
        if "missing labels" not in skip:
            missing_labels = find_missing_labels(df, schema)
        # falsche Labels werden erst später gesucht (im Reparaturteil): die modellbasierte Prüfung braucht
        # Daten, deren Einheitenfehler und Fehlwerte schon repariert sind
        if "leakages" not in skip:
            leakages = find_leakages(df, schema)
        if "distributional differences" not in skip:
            distributional_differences = find_distributional_differences(df, test, schema)
        # Platzhalter: hier können später Funktionen zum Finden weiterer Fehler ergänzt werden
        if "other" not in skip:
            other_errors = find_other_errors(df)

        print("\n-------------------------------------------------------------------")
        print("-------------------------- Train Cleaning -------------------------")
        print("-------------------------------------------------------------------")
        print ("Cleaning the dataset started...\n")
        if "duplicates" not in skip:
            df = repair_duplicates(df, duplicates)
        if "unit errors" not in skip:
            df = repair_unit_errors(df, unit_errors)
        if "missing values" not in skip:
            df = repair_missing_values(df, missing_values, schema)
        if "discordant values" not in skip:
            # nach der Einheiten- und Fehlwertreparatur: eine falsche Einheit ist kein discordant value
            df = repair_discordant_values(df, find_discordant_values(df, schema))
        if "missing labels" not in skip:
            df = repair_missing_labels(df, missing_labels)
        if "wrong labels" not in skip:
            wrong_labels = find_wrong_labels(df, schema)
            df = repair_wrong_labels(df, wrong_labels)
        if "leakages" not in skip:
            df = repair_leakages(df, leakages)
        if "distributional differences" not in skip:
            # Oversampling: fügt Kopien von Trainingszeilen hinzu, deshalb muss das Ergebnis in df übernommen werden
            df = repair_distributional_differences(df, distributional_differences, schema)
        # Platzhalter: hier können später Funktionen zum Reparieren weiterer Fehler ergänzt werden
        if "other" not in skip:
            repaired_other_errors = repair_other_errors(other_errors)
    else:
        # test hat keine Zielspalte -> keine fehlenden Labels, keine falschen Labels
        # test muss ALLE Zeilen in gleicher Reihenfolge + row_id behalten -> keine Duplikate entfernen, kein Oversampling
        # train_clean dient als Referenz (z. B. Mediane, welche Spalten entfernt wurden)
        print("\n------------------------------------------------------------------")
        print("-------------------------- Test Finding --------------------------")
        print("------------------------------------------------------------------")
        print ("Finding dataset errors started...\n")
        if "wrong datatypes" not in skip:
            wrong_datatypes = find_wrong_datatypes(df, schema)
            # alle folgenden Schritte vergleichen Zahlen -> schon hier umwandeln
            df = repair_wrong_datatypes(df, wrong_datatypes)
        if "categorical values" not in skip:
            categorical_values = find_categorical_values(df, schema)
            df = repair_categorical_values(df, categorical_values, train_clean=train_clean)
        if "unit errors" not in skip:
            unit_errors = find_unit_errors(df, schema)
        if "missing values" not in skip:
            missing_values = find_missing_values(df, schema)
        if "leakages" not in skip:
            # test übernimmt die Entscheidung von train: genau die Spalten entfernen, die train_clean nicht mehr hat
            leakages = [column for column in df.columns if train_clean is not None and column not in train_clean.columns]
            # clean(test, schema) kann auch ohne train_clean aufgerufen werden: dann die id-ähnlichen Spalten von test suchen
            for column in find_leakages(df, schema):
                if column not in leakages:
                    leakages.append(column)
        # Platzhalter: hier können später Funktionen zum Finden weiterer Fehler ergänzt werden
        if "other" not in skip:
            other_errors = find_other_errors(df)

        print("\n-------------------------------------------------------------------")
        print("-------------------------- Test Cleaning --------------------------")
        print("-------------------------------------------------------------------")
        print ("Cleaning the dataset started...\n")
        if "unit errors" not in skip:
            df = repair_unit_errors(df, unit_errors)
        # mit Werten aus train_clean füllen, nicht aus test selbst
        if "missing values" not in skip:
            df = repair_missing_values(df, missing_values, schema, train_clean=train_clean)
        if "discordant values" not in skip:
            # nach der Einheiten- und Fehlwertreparatur: eine falsche Einheit ist kein discordant value
            df = repair_discordant_values(df, find_discordant_values(df, schema))
        if "leakages" not in skip:
            df = repair_leakages(df, leakages)
        # Platzhalter: hier können später Funktionen zum Reparieren weiterer Fehler ergänzt werden
        if "other" not in skip:
            repaired_other_errors = repair_other_errors(other_errors)

    # hier Funktionen ergänzen, die weitere Fehler im Datensatz reparieren
    print ("creating visualisation...")
    # hier Funktionen ergänzen, die den Datensatz visualisieren
    # die Visualisierung im Ordner artifacts ablegen
    print ("cleaning the dataset finished...")
    return df
