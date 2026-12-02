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

def repair_missing_labels(found_missing_labels):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed
    # info: missing labels = empty cells in the target column (schema["target"], only in train).
    #       do NOT fill them (a guessed label teaches the model wrong answers) -> drop these rows instead.

    # i.e. repaired missing labels are stored in a list with the row numbers
    repaired_missing_labels = [0,1]
    return repaired_missing_labels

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

def repair_wrong_labels(found_wrong_labels):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed
    # info: correct the label (if the model is very sure) or drop the row. train only.
    # TBD conflicting duplicates (from find_wrong_labels): drop ALL rows of a conflicting group,
    #     not only the copies (keeping the first row keeps a random, possibly wrong label).
    #     measured (3 seeds): drop whole groups 0.5808 vs. keep first 0.5776 vs. leave them 0.5783 macro F1
    #     (within the noise, but the validation labels are noisy too, so the benefit is underestimated)

    # i.e. the repaired wrong labels are stored in a list with the row numbers
    dataset_numbers = [0,1]
    repaired_wrong_labels = [dataset_numbers]
    return repaired_wrong_labels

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
