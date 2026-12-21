# imports of libs
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

# private/ helper functions

# a real measurement repeats its values, an id-like column (e.g. Survey_ID) has a new value in almost every row.
# more than half of the rows with a unique value -> id-like (our data: Survey_ID 0.94, next real feature 0.10)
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

    # keep=False marks every row of a group, not only the copies
    is_duplicate = dataset.duplicated(subset=compare_columns, keep=False)
    duplicate_rows = dataset[is_duplicate]

    # sort=False + dropna=False: groups in order of appearance, NaN counts as equal value
    groups = duplicate_rows.groupby(compare_columns, sort=False, dropna=False).groups
    return [[int(row) for row in sorted(group_rows)] for group_rows in groups.values()]

# known unit conversion factors (wrong unit / right unit)
_UNIT_FACTORS = {"feet instead of meters": 3.28084,
                 "x10": 10.0,
                 "centimeters instead of meters": 100.0,
                 "millimeters instead of meters": 1000.0}
# the two value groups must be separated by an empty range: next value at least ~28 % larger (log gap 0.25)
# (our data: Elevation 0.48, every other column 0.15 or less)
_UNIT_MIN_LOG_GAP = 0.25
# median ratio of the two groups may differ from the factor by about 5 % at most
_UNIT_FACTOR_TOLERANCE = 0.05

# a placeholder value (e.g. -999) lies outside Q1 - 3*IQR ... Q3 + 3*IQR of its column,
# occurs at least _PLACEHOLDER_MIN_COUNT times and makes up most of the outliers of that column
_PLACEHOLDER_IQR_FACTOR = 3
_PLACEHOLDER_MIN_COUNT = 20
_PLACEHOLDER_MIN_SHARE_OF_OUTLIERS = 0.5

# public functions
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

        # largest gap between neighbouring values (on log scale, so it is a ratio)
        log_gaps = np.diff(np.log(upper_half))
        gap_position = int(np.argmax(log_gaps))
        if log_gaps[gap_position] < _UNIT_MIN_LOG_GAP:
            continue
        threshold = np.sqrt(upper_half[gap_position] * upper_half[gap_position + 1])
        lower_group = values[values <= threshold]
        upper_group = values[values > threshold]

        # which known factor fits the ratio of the two groups best?
        ratio = upper_group.median() / lower_group.median()
        unit, factor = min(_UNIT_FACTORS.items(), key=lambda unit_factor: abs(np.log(ratio / unit_factor[1])))
        factor_fits = abs(np.log(ratio / factor)) < _UNIT_FACTOR_TOLERANCE
        # converted upper group must lie in the range of the lower group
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

def find_missing_values(dataset, schema):
    """Findet fehlende Werte in den Feature-Spalten (ohne id, ohne target, siehe find_missing_labels).

    Zwei Arten:
    - echte NaN
    - versteckte Platzhalter (nur numerische Spalten, z. B. -999): ein Wert liegt weit außerhalb
      des normalen Bereichs der Spalte (Q1 - 3*IQR ... Q3 + 3*IQR), kommt oft vor und macht
      den Großteil der Ausreißer dieser Spalte aus (einzelne seltene Ausreißer sind keine Platzhalter).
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

    # copies = all rows of a group except the first one (the original)
    number_of_copies = sum(len(group) - 1 for group in found_duplicates)
    print ("Found {} duplicates (copies) in {} groups...".format(number_of_copies, len(found_duplicates)))
    return found_duplicates

# a label is suspicious if a model that did not see the row gives it less than _SUSPICIOUS_MAX_PROBABILITY
# AND gives another class at least _SUSPICIOUS_MIN_OTHER (rare classes are often just "unsure", not wrong)
_SUSPICIOUS_MAX_PROBABILITY = 0.05
_SUSPICIOUS_MIN_OTHER = 0.9

def find_wrong_labels(dataset, schema):
    """Findet Zeilen, deren Label (wahrscheinlich) falsch ist. Nur train.

    Zwei Arten:
    - widersprüchliche Duplikate: Zeilen mit gleichen Features, aber UNTERSCHIEDLICHEN Labels
      (mindestens ein Label ist falsch, wir wissen nicht, welches).
    - verdächtige Labels: die Kreuzvalidierung (cross_val_predict) liefert für jede Zeile die
      Wahrscheinlichkeit jeder Klasse von einem Modell, das diese Zeile im Training nicht gesehen hat.
      Bekommt das eigene Label der Zeile weniger als _SUSPICIOUS_MAX_PROBABILITY und eine andere Klasse
      mindestens _SUSPICIOUS_MIN_OTHER, gilt die Zeile als verdächtig.

    Gibt ein Dictionary {"conflicting_groups": [[Index-Labels], ...], "suspicious_rows": [Index-Labels]} zurück
    """
    print("-------------------------- Find wrong labels --------------------------")
    target = schema["target"]
    labels = dataset[target]

    # 1. conflicting duplicates
    conflicting_groups = []
    for group in _group_identical_rows(dataset, schema, include_target=False):
        if labels.loc[group].nunique() > 1:
            conflicting_groups.append(group)
    conflicting_rows = [row for group in conflicting_groups for row in group]
    print ("Found {} conflicting groups ({} rows)...".format(len(conflicting_groups), len(conflicting_rows)))

    # 2. suspicious labels (rows of conflicting groups are removed anyway, id-like columns would leak the label)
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
        if own_probability < _SUSPICIOUS_MAX_PROBABILITY and max(other_probabilities) >= _SUSPICIOUS_MIN_OTHER:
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

# a binary column counts as distributed differently if the share differs by at least this many
# percentage points AND by at least this share relative to the test share (no fixed values from our data)
_DISTRIBUTION_MIN_SHARE_DIFFERENCE = 0.005
_DISTRIBUTION_MIN_RELATIVE_DIFFERENCE = 0.25
# numeric columns are only reported, never repaired (a shifted median can also be a real difference)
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
        train_values = train_dataset[column].dropna()
        test_values = test_dataset[column].dropna()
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

# this function is a placeholder for any other error finding functions that may be needed in the future
def find_other_errors(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found other errors are stored in a list with the row numbers
    dataset_numbers = [0,1]
    found_other_errors = [dataset_numbers]
    return found_other_errors
