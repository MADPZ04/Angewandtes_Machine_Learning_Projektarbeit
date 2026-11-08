# imports of libs


# private/ helper functions

# public functions

def repair_mising_labels(foundMissingLabels):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. repaired missing labels are stored in a list with the row numbers
    repairedMissingLabels = [0,1]
    return repairedMissingLabels

def repair_mising_values(foundMissingValues):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the repaired missing values are stored in a list with the row numbers
    datasetNumbers = [0,1]
    repairedMissingValues = [datasetNumbers]
    return repairedMissingValues

def repair_duplicates(foundDuplicates):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the repaired duplicates are stored in a dictionary with the duplicate name as key and the row numbers as values
    repairedDuplicates = {"duplicate1": [0,1],
                          "duplicate2": [2,3]}
    return repairedDuplicates

def repair_leakages(foundLeakages):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the repaired leakages are stored in a list with the row numbers
    datasetNumbers = [0,1]
    repairedLeakages = [datasetNumbers]
    return repairedLeakages

def repair_distributional_differences(foundDistributionalDifferences):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the repaired distributional differences are stored in a list with the row numbers
    datasetNumbers = [0,1]
    repairedDistributionalDifferences = [datasetNumbers]
    return repairedDistributionalDifferences

# this function is a placeholder for any other error finding functions that may be needed in the future
def repair_other_errors(foundOtherErrors):
    # add docstring here
    # TBD implement here also parameters needs to be added if needed

    # i.e. the repaired other errors are stored in a list with the row numbers
    datasetNumbers = [0,1]
    repairedOtherErrors = [datasetNumbers]
    return repairedOtherErrors