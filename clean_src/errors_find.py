# imports of libs


# private/ helper functions

# public functions
def find_missing_labels(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found missing labels are stored in a list with the row numbers
    dataset_numbers = [0,1]
    found_missing_labels = [dataset_numbers]
    return found_missing_labels

def find_missing_values(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found missing values are stored in a list with the row numbers
    dataset_numbers = [0,1]
    found_missing_values = [dataset_numbers]
    return found_missing_values

def find_duplicates(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found duplicates are stored in a dictionary with the duplicate name as key and the row numbers as values
    found_duplicates = {"duplicate1": [0,1],
                       "duplicate2": [2,3]}
    return found_duplicates

def find_leakages(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found leakages are stored in a list with the row numbers
    dataset_numbers = [0,1]
    found_leakages = [dataset_numbers]
    return found_leakages

def find_distributional_differences(train_dataset, test_dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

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