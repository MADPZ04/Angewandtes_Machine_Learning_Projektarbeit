# imports of libs
import numpy as np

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

def find_missing_labels(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed
    # info: empty cells in schema["target"]. none in our data, but the secret variant may have some. train only.

    # i.e. the found missing labels are stored in a list with the row numbers
    dataset_numbers = [0,1]
    found_missing_labels = [dataset_numbers]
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
    ignore = {schema["id"]} | set(_find_id_like_columns(dataset, schema))
    compare_columns = [column for column in dataset.columns if column not in ignore]

    # keep=False marks every row of a duplicate group, not only the copies
    is_duplicate = dataset.duplicated(subset=compare_columns, keep=False)
    duplicate_rows = dataset[is_duplicate]

    # sort=False + dropna=False: groups in order of appearance, NaN counts as equal value
    groups = duplicate_rows.groupby(compare_columns, sort=False, dropna=False).groups
    found_duplicates = [[int(row) for row in sorted(group_rows)] for group_rows in groups.values()]

    # copies = all rows of a group except the first one (the original)
    number_of_copies = sum(len(group) - 1 for group in found_duplicates)
    print ("Found {} duplicates (copies) in {} groups...".format(number_of_copies, len(found_duplicates)))
    return found_duplicates

def find_wrong_labels(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed
    # info: a model that did NOT see the row in training (cross-validation) finds the label very unlikely
    #       (e.g. class 1/2 labelled as 3-7). train only.
    # TBD conflicting duplicates: rows with the same features but DIFFERENT labels are label errors
    #     (at least one label is wrong, we do not know which one) -> find these groups here.
    #     - same grouping as find_duplicates, but WITHOUT the target column in compare_columns
    #       (ignore schema["id"] + _find_id_like_columns) -> move the grouping into a shared helper
    #     - conflicting group = dataset.loc[group, schema["target"]].nunique() > 1
    #     - in our data: 985 of 2004 groups conflict (random label noise of a few % would give only a few %),
    #       so the conflicts were most likely injected together with the duplicates
    #     - find_duplicates compares the target, so it leaves these groups untouched and the order
    #       of the two steps does not matter

    # i.e. the found wrong labels are stored in a list with the row numbers
    dataset_numbers = [0,1]
    found_wrong_labels = [dataset_numbers]
    return found_wrong_labels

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
