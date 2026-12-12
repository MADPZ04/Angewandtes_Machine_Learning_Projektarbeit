# imports of libs
import numpy as np
import pandas as pd

# private/ helper functions

# a real measurement repeats its values, an id-like column (e.g. Survey_ID) has a new value in almost every row.
# more than half of the rows with a unique value -> id-like (our data: Survey_ID 0.94, next real feature 0.10)
_ID_LIKE_UNIQUE_RATIO = 0.8

def _find_id_like_columns(dataset, schema):
    """Return the names of id-like columns (almost every value unique).

    schema["id"] and schema["target"] are not checked, only binary columns
    are skipped (they can never be id-like).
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
    """Return the feature columns of dataset (no id, no target), optionally only one type ("numeric"/"binary")."""
    return [column for column, current_type in schema["columns"].items()
            if column not in (schema["id"], schema["target"])
            and column in dataset.columns
            and (column_type is None or current_type == column_type)]

def _group_identical_rows(dataset, schema, include_target):
    """Return groups of rows that are identical in all compared columns.

    schema["id"] and id-like columns are never compared (copies differ only there).
    include_target=True:  the target is compared too -> real copies (find_duplicates).
    include_target=False: features only -> also groups whose labels differ (find_wrong_labels).

    Returns a list of groups (lists of index labels, sorted, first element = first occurrence).
    Only groups with at least two rows are returned.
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

# model-based label check (off: measured no gain, see find_wrong_labels)
_USE_MODEL_BASED_CHECK = False
_SUSPICIOUS_MAX_GIVEN = 0.02
_SUSPICIOUS_MIN_OTHER = 0.95
# model-based label check: out-of-fold probabilities (every row is predicted by a model that did not see it)
_LABEL_CHECK_FOLDS = 5
# small and fast model, only used to find suspicious labels (the fixed model is not changed)
_LABEL_CHECK_MODEL_PARAMETERS = {"n_estimators": 200, "learning_rate": 0.1, "num_leaves": 63,
                                 "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
                                 "random_state": 0, "n_jobs": 4, "verbose": -1}

def _out_of_fold_probabilities(dataset, schema):
    """Return out-of-fold class probabilities for every row of dataset and the class labels.

    The dataset is split into _LABEL_CHECK_FOLDS parts (stratified), each part is predicted
    by a LightGBM model trained on the other parts. Features = all feature columns of the
    schema without id-like columns. Returns (probabilities as array rows x classes, classes),
    or (None, None) if a class is too small for cross-validation.
    """
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold

    id_like_columns = set(_find_id_like_columns(dataset, schema))
    features = [column for column in _feature_columns(dataset, schema) if column not in id_like_columns]
    feature_values = dataset[features].apply(pd.to_numeric, errors="coerce")
    labels = dataset[schema["target"]]

    number_of_folds = min(_LABEL_CHECK_FOLDS, int(labels.value_counts().min()))
    if number_of_folds < 2:
        return None, None

    classes = np.sort(labels.unique())
    probabilities = np.zeros((len(dataset), len(classes)))
    splitter = StratifiedKFold(n_splits=number_of_folds, shuffle=True, random_state=0)
    for train_positions, predict_positions in splitter.split(feature_values, labels):
        model = lgb.LGBMClassifier(**_LABEL_CHECK_MODEL_PARAMETERS)
        model.fit(feature_values.iloc[train_positions], labels.iloc[train_positions])
        # model.classes_ is sorted like classes, every class is in every training part (stratified)
        probabilities[predict_positions] = model.predict_proba(feature_values.iloc[predict_positions])
    return probabilities, classes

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
    """Find numeric columns where some rows are stored in a wrong unit.

    Idea: such a column splits into two separate value groups (with an empty range
    in between) and the upper group divided by a known factor lies in the range of
    the lower group (e.g. Elevation partly in feet instead of meters, factor 3.28).
    Only the upper half of the values is searched for the gap, the wrong unit is the minority.
    id-like columns (e.g. Survey_ID) are skipped. train + test.

    Returns a dictionary {column: {"unit": name, "factor": factor, "rows": [index labels]}},
    e.g. {"Elevation": {"unit": "feet instead of meters", "factor": 3.28084, "rows": [3, 17, ...]}}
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
    """Find missing values in the feature columns (no id, no target, see find_missing_labels).

    Two kinds:
    - real NaN
    - hidden placeholders (numeric columns only, e.g. -999): one value lies far outside
      the normal range of the column (Q1 - 3*IQR ... Q3 + 3*IQR), occurs often and makes
      up most of the outliers of that column (single rare outliers are no placeholders).
    train + test.

    Returns a dictionary {column: {"placeholders": [values], "rows": [index labels]}},
    e.g. {"Hillshade_3pm": {"placeholders": [-999.0], "rows": [5, 42, ...]}}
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
    """Find rows without a label (empty cell in schema["target"]). train only.

    Empty = NaN or a string that is empty / only whitespace. None in our data,
    but the secret variant may have some.

    Returns a list of index labels of dataset, e.g. [7, 120, 3051]
    """
    print("-------------------------- Find missing labels --------------------------")
    labels = dataset[schema["target"]]
    is_missing = labels.isna() | (labels.astype(str).str.strip() == "")
    found_missing_labels = [int(row) for row in dataset.index[is_missing]]
    print ("Found {} rows without label...".format(len(found_missing_labels)))
    return found_missing_labels

def find_duplicates(dataset, schema):
    """Find groups of identical rows in the training data.

    All columns are compared except the id column (schema["id"]) and id-like
    columns (e.g. Survey_ID, found by _find_id_like_columns), because the
    copies differ only there. The target column IS compared: only real copies
    (same features AND same label) are found here. Groups with the same features
    but different labels are label errors and belong to find_wrong_labels.

    Returns a list of groups, each group is a list of index labels of dataset.
    The first element of a group is the first occurrence ("original", stays),
    all following elements are the copies that can be removed.
    e.g. [[12, 87, 403], [55, 901]]
    """
    print("-------------------------- Find duplicates --------------------------")
    found_duplicates = _group_identical_rows(dataset, schema, include_target=True)

    # copies = all rows of a group except the first one (the original)
    number_of_copies = sum(len(group) - 1 for group in found_duplicates)
    print ("Found {} duplicates (copies) in {} groups...".format(number_of_copies, len(found_duplicates)))
    return found_duplicates

def find_wrong_labels(dataset, schema):
    """Find rows whose label is (probably) wrong. train only.

    Two kinds:
    - conflicting duplicates: rows with the same features (without schema["id"] and
      id-like columns) but DIFFERENT labels. At least one label is wrong, we do not
      know which one. (our data: about half of all feature groups conflict, random
      label noise of a few % would give only a few % -> injected together with the duplicates)
    - model-based (only if _USE_MODEL_BASED_CHECK): out-of-fold probabilities, every row is
      predicted by a model that did not see it in training. A row is suspicious if the
      model gives its own label less than _SUSPICIOUS_MAX_GIVEN and another class at least
      _SUSPICIOUS_MIN_OTHER (e.g. class 1 labelled as 3). Rows of conflicting groups are
      left out here (they are removed anyway).
      measured (3 seeds): looser limits (0.05/0.9, 0.10/0.8) made the score worse, the strict
      limits are equal to "conflicts only" (0.5821 vs. 0.5827) -> switched off by default.

    Should run on data whose unit errors and missing values are already repaired,
    otherwise the model flags those rows instead of wrong labels.

    Returns a dictionary
    {"conflicting_groups": [[index labels], ...],
     "suspicious_labels": [{"row": index label, "label": given label,
                            "predicted": most likely other label, "probability": its probability}, ...]}
    """
    print("-------------------------- Find wrong labels --------------------------")
    target = schema["target"]
    labels = dataset[target]

    # 1. conflicting duplicates (find_duplicates compares the target and leaves these groups untouched)
    feature_groups = _group_identical_rows(dataset, schema, include_target=False)
    conflicting_groups = [group for group in feature_groups if labels.loc[group].nunique() > 1]
    rows_in_conflicts = {row for group in conflicting_groups for row in group}
    print ("Found {} conflicting groups ({} rows) of {} groups with identical features...".format(
        len(conflicting_groups), len(rows_in_conflicts), len(feature_groups)))

    # 2. model-based on all other rows with a label
    checked_rows = dataset[~dataset.index.isin(rows_in_conflicts) & labels.notna()]
    suspicious_labels = []
    probabilities, classes = _out_of_fold_probabilities(checked_rows, schema) if _USE_MODEL_BASED_CHECK else (None, None)
    if not _USE_MODEL_BASED_CHECK:
        print ("Model-based label check is switched off...")
    elif probabilities is None:
        print ("Skipped model-based label check (a class is too small for cross-validation)...")
    else:
        given_positions = np.searchsorted(classes, checked_rows[target].to_numpy())
        rows = np.arange(len(checked_rows))
        given_probabilities = probabilities[rows, given_positions]
        other_probabilities = probabilities.copy()
        other_probabilities[rows, given_positions] = -1.0
        predicted_positions = other_probabilities.argmax(axis=1)
        is_suspicious = ((given_probabilities < _SUSPICIOUS_MAX_GIVEN)
                         & (other_probabilities.max(axis=1) >= _SUSPICIOUS_MIN_OTHER))

        for position in np.flatnonzero(is_suspicious):
            suspicious_labels.append({"row": int(checked_rows.index[position]),
                                      "label": checked_rows[target].iloc[position],
                                      "predicted": classes[predicted_positions[position]],
                                      "probability": float(probabilities[position, predicted_positions[position]])})
        print ("Found {} suspicious labels in {} checked rows (model-based)...".format(
            len(suspicious_labels), len(checked_rows)))

    return {"conflicting_groups": conflicting_groups, "suspicious_labels": suspicious_labels}

def find_leakages(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed
    # info: a column carries label information only in train, not in test (e.g. Survey_ID:
    #       in train the label depends on it, in test it is random). train decides, test takes over.

    # i.e. the found leakages are stored in a list with the row numbers
    dataset_numbers = [0,1]
    found_leakages = [dataset_numbers]
    return found_leakages

def find_distributional_differences(train_dataset, test_dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed
    # info: a classifier tries to tell train and test apart, look at its most important columns
    #       (e.g. Wilderness_Area_3: 1.6 % in train, 6.3 % in test). uses test, repairs train only.

    # i.e. the found distributional differences are stored in a list with the row numbers
    dataset_numbers = [0,1]
    found_distributional_differences = [dataset_numbers]
    return found_distributional_differences

# this function is a placeholder for any other error finding functions that may be needed in the future
def find_other_errors(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found other errors are stored in a list with the row numbers
    dataset_numbers = [0,1]
    found_other_errors = [dataset_numbers]
    return found_other_errors
