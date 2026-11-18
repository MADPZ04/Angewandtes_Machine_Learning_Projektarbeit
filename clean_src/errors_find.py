# imports of libs


# private/ helper functions

# public functions
def find_mising_labels(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found missing labels are stored in a list with the row numbers
    datasetNumbers = [0,1]
    foundMissingLabels = [datasetNumbers]
    return foundMissingLabels

def find_mising_values(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found missing values are stored in a list with the row numbers
    datasetNumbers = [0,1]
    foundMissingValues = [datasetNumbers]
    return foundMissingValues

def find_duplicates(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found duplicates are stored in a dictionary with the duplicate name as key and the row numbers as values
    foundDuplicates = {"duplicate1": [0,1],
                       "duplicate2": [2,3]}
    return foundDuplicates

def find_leakages(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found leakages are stored in a list with the row numbers
    datasetNumbers = [0,1]
    foundLeakages = [datasetNumbers]
    return foundLeakages

def find_distributional_differences(train_dataset, test_dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found distributional differences are stored in a list with the row numbers
    datasetNumbers = [0,1]
    foundDistributionalDifferences = [datasetNumbers]
    return foundDistributionalDifferences

# this function is a placeholder for any other error finding functions that may be needed in the future
def find_other_errors(dataset):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the found other errors are stored in a list with the row numbers
    datasetNumbers = [0,1]
    foundOtherErrors = [datasetNumbers]
    return foundOtherErrors