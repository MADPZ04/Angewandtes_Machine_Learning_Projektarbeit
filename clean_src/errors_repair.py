# imports of libs
import numpy as np
import pandas as pd

# every class of the target keeps at least this share of the largest class after balancing
# (macro F1 weights all classes equally: a class with 265 rows counts as much as one with 20 000)
_MIN_CLASS_SHARE_OF_LARGEST = 0.10
# one column never adds more than this share of the current rows (keeps runtime and overfitting in check)
_MAX_ADDED_SHARE = 0.5
# fixed seed: the same data always gives the same copies (the score stays reproducible)
_REPAIR_RANDOM_STATE = 0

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

def repair_wrong_labels(dataset, found_wrong_labels):
    """Drop rows with wrong labels. train only.

    found_wrong_labels comes from find_wrong_labels. Dropped are
    - ALL rows of every conflicting group (keeping one would keep a random, possibly wrong label)
    - all rows with a suspicious label (the label is not corrected, a wrong guess would hurt)
    Rows that were already removed (e.g. by repair_duplicates) are skipped.
    Returns the cleaned dataset (index labels of the remaining rows are kept).
    """
    print("-------------------------- Repair wrong labels --------------------------")
    rows_to_drop = [row for group in found_wrong_labels["conflicting_groups"] for row in group]
    rows_to_drop += found_wrong_labels["suspicious_rows"]
    rows_to_drop = dataset.index.intersection(rows_to_drop)
    cleaned_dataset = dataset.drop(index=rows_to_drop)
    print ("Dropped {} rows with wrong labels...".format(len(rows_to_drop)))
    return cleaned_dataset

def repair_leakages(dataset, found_leakages):
    """Drop the leaking columns. train + test.

    train: found_leakages comes from find_leakages.
    test: found_leakages = the columns that are missing in train_clean (see clean()),
    so train and test always keep the same columns.
    Returns the cleaned dataset.
    """
    print("-------------------------- Repair leakages --------------------------")
    cleaned_dataset = dataset.drop(columns=found_leakages)
    print ("Dropped {} columns: {}...".format(len(found_leakages), found_leakages))
    return cleaned_dataset

def repair_distributional_differences(dataset, found_distributional_differences, schema):
    """Oversample underrepresented groups and classes in the training data. train only.

    Only rows of the training data are copied (with replacement), never test rows.
    Two steps, in this order:
    - columns: for every binary column that is rarer in train than in test (see
      find_distributional_differences) rows with value 1 are copied until the share matches the test.
    - classes: every class of schema["target"] is raised to at least
      _MIN_CLASS_SHARE_OF_LARGEST of the largest class. macro F1 weights every class equally,
      so a class with 265 rows counts as much as one with 20 000 rows.

    found_distributional_differences comes from find_distributional_differences.
    Returns the dataset with the copied rows appended (original rows keep their order).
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

    # classes: compute the counts after the column oversampling, so both steps add up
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

# this function is a placeholder for any other error finding functions that may be needed in the future
def repair_other_errors(found_other_errors):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the repaired other errors are stored in a list with the row numbers
    dataset_numbers = [0,1]
    repaired_other_errors = [dataset_numbers]
    return repaired_other_errors
