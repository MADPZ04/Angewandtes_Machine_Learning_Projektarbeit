# imports of libs


# private/ helper functions

# public functions

def repair_missing_labels(found_missing_labels):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed
    # info: missing labels = empty cells in the target column (schema["target"], only in train).
    #       do NOT fill them (a guessed label teaches the model wrong answers) -> drop these rows instead.

    # i.e. repaired missing labels are stored in a list with the row numbers
    repaired_missing_labels = [0,1]
    return repaired_missing_labels

def repair_missing_values(found_missing_values):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed
    # info: missing values = empty cells in feature columns only (without schema["target"],
    #       that is handled by repair_missing_labels). fill them, e.g. median / most frequent value.

    # i.e. the repaired missing values are stored in a list with the row numbers
    dataset_numbers = [0,1]
    repaired_missing_values = [dataset_numbers]
    return repaired_missing_values

def repair_duplicates(found_duplicates):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the repaired duplicates are stored in a dictionary with the duplicate name as key and the row numbers as values
    repaired_duplicates = {"duplicate1": [0,1],
                          "duplicate2": [2,3]}
    return repaired_duplicates

def repair_leakages(found_leakages):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the repaired leakages are stored in a list with the row numbers
    dataset_numbers = [0,1]
    repaired_leakages = [dataset_numbers]
    return repaired_leakages

def repair_distributional_differences(found_distributional_differences):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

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