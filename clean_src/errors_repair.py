# imports of libs
import numpy as np

# private/ helper functions

# public functions

def repair_unit_errors(dataset, found_unit_errors):
    """Convert rows stored in a wrong unit back (divide by the found factor). train + test.

    found_unit_errors comes from find_unit_errors. Rows that were already removed
    (e.g. by repair_duplicates) are skipped. If all other values of the column are
    whole numbers, the converted values are rounded to whole numbers as well.
    Returns the cleaned dataset.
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

def repair_missing_values(dataset, found_missing_values, schema, train_clean=None):
    """Replace placeholders by NaN and fill all missing values. train + test.

    missing values = feature columns only (without schema["target"], that is handled
    by repair_missing_labels). found_missing_values comes from find_missing_values.
    Fill value: median for numeric columns, most frequent value for binary columns.
    train: fill values come from the dataset itself.
    test:  fill values come from train_clean (never learn anything from test).
    Returns the cleaned dataset.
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

        # fill value without the missing rows (in train they are NaN now, train_clean is already clean)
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
    """Drop all rows without a label (empty cell in schema["target"]). train only.

    The labels are NOT filled: a guessed label would teach the model wrong answers,
    so these rows are removed instead. found_missing_labels comes from
    find_missing_labels (list of index labels). Rows that were already removed
    (e.g. by repair_duplicates) are skipped.
    Returns the cleaned dataset (index labels of the remaining rows are kept).
    """
    print("-------------------------- Repair missing labels --------------------------")
    rows_to_drop = dataset.index.intersection(found_missing_labels)
    cleaned_dataset = dataset.drop(index=rows_to_drop)
    print ("Dropped {} rows without label ({} found, {} already removed)...".format(
        len(rows_to_drop), len(found_missing_labels), len(found_missing_labels) - len(rows_to_drop)))
    return cleaned_dataset

def repair_duplicates(dataset, found_duplicates):
    """Remove duplicate rows from the training data.

    found_duplicates comes from find_duplicates: a list of groups, the first
    element of each group is the original and stays, all others are dropped.
    Returns the cleaned dataset (index labels of the remaining rows are kept).
    train only.
    """
    print("-------------------------- Repair duplicates --------------------------")
    rows_to_drop = [row for group in found_duplicates for row in group[1:]]
    cleaned_dataset = dataset.drop(index=rows_to_drop)

    # all rows that are part of a duplicate group (originals + copies)
    number_of_duplicate_rows = sum(len(group) for group in found_duplicates)
    number_of_dropped_rows = len(dataset) - len(cleaned_dataset)
    print ("Dropped {} of {} duplicate rows ({} originals kept)...".format(
        number_of_dropped_rows, number_of_duplicate_rows, len(found_duplicates)))
    return cleaned_dataset

# suspicious label (model-based): relabel if the model gives the other class at least this
# probability, otherwise drop the row
_RELABEL_MIN_PROBABILITY = 0.95

def repair_wrong_labels(dataset, found_wrong_labels, schema):
    """Remove or correct wrong labels. train only.

    found_wrong_labels comes from find_wrong_labels.
    - conflicting groups: ALL rows of the group are dropped, not only the copies
      (keeping the first row keeps a random, possibly wrong label).
      measured (3 seeds): drop whole groups 0.5808 vs. keep first 0.5776 vs. leave them 0.5783 macro F1
    - suspicious labels (model-based): the label is corrected if the model is very sure
      (probability of the other class >= _RELABEL_MIN_PROBABILITY), otherwise the row is dropped.
    Rows that were already removed (e.g. by repair_duplicates) are skipped.
    Returns the cleaned dataset (index labels of the remaining rows are kept).
    """
    print("-------------------------- Repair wrong labels --------------------------")
    target = schema["target"]
    cleaned_dataset = dataset.copy()

    conflicting_rows = [row for group in found_wrong_labels["conflicting_groups"] for row in group]
    conflicting_rows = cleaned_dataset.index.intersection(conflicting_rows)
    cleaned_dataset = cleaned_dataset.drop(index=conflicting_rows)
    print ("Dropped {} rows of {} conflicting groups...".format(
        len(conflicting_rows), len(found_wrong_labels["conflicting_groups"])))

    relabelled_rows = []
    rows_to_drop = []
    for suspicious in found_wrong_labels["suspicious_labels"]:
        if suspicious["row"] not in cleaned_dataset.index:
            continue
        if suspicious["probability"] >= _RELABEL_MIN_PROBABILITY:
            cleaned_dataset.loc[suspicious["row"], target] = suspicious["predicted"]
            relabelled_rows.append(suspicious["row"])
        else:
            rows_to_drop.append(suspicious["row"])
    cleaned_dataset = cleaned_dataset.drop(index=rows_to_drop)
    print ("Corrected {} suspicious labels, dropped {} suspicious rows (model not sure enough)...".format(
        len(relabelled_rows), len(rows_to_drop)))
    return cleaned_dataset

def repair_leakages(found_leakages):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed
    # info: drop the leaking columns in train, in test drop the same columns (the ones missing in train_clean).

    # i.e. the repaired leakages are stored in a list with the row numbers
    dataset_numbers = [0,1]
    repaired_leakages = [dataset_numbers]
    return repaired_leakages

def repair_distributional_differences(found_distributional_differences):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed
    # info: copy train rows that look like test more often (oversampling). train only, never copy test rows.

    # i.e. the repaired distributional differences are stored in a list with the row numbers
    dataset_numbers = [0,1]
    repaired_distributional_differences = [dataset_numbers]
    return repaired_distributional_differences

# this function is a placeholder for any other error finding functions that may be needed in the future
def repair_other_errors(found_other_errors):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the repaired other errors are stored in a list with the row numbers
    dataset_numbers = [0,1]
    repaired_other_errors = [dataset_numbers]
    return repaired_other_errors
