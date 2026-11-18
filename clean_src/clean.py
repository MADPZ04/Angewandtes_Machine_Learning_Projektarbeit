# imports of libs
from . import errors_find
from . import errors_repair
from . import errors_plot
from . import import_basicdataset

# private/ helper functions
def __merge_repaired_errors():
    # add docstring here 
    # TBD implement here also parameters needs to be added if needed
    dataset = 0
    # maybe publish new dataset also in artifacts folder
    return dataset

# public functions

def clean(df, schema):
    # tbd fill corect format of df and schema
    dataset = 0
    train_dataset = 0
    test_dataset = 0

    print ("Finding dataset errors started...")
    missing_labels = errors_find.find_mising_labels(dataset)
    missing_values = errors_find.find_mising_values(dataset)
    duplicates = errors_find.find_duplicates(dataset)
    leakages = errors_find.find_leakages(dataset)
    distributional_differences = errors_find.find_distributional_differences(train_dataset, test_dataset)
    # this function is a placeholder for any other error finding functions that may be needed in the future
    other_errors = errors_find.find_other_errors(dataset)

    # add functions needed to find errors in the dataset
    print ("Cleaning the dataset started...")
    repaired_missing_labels = errors_repair.repair_mising_labels(missing_labels)
    repaired_missing_values = errors_repair.repair_mising_values(missing_values)
    repaired_duplicates = errors_repair.repair_duplicates(duplicates)
    repaired_leakages = errors_repair.repair_leakages(leakages)
    repaired_distributional_differences = errors_repair.repair_distributional_differences(distributional_differences)
    # this function is a placeholder for any other error finding functions that may be needed in the future
    repaired_other_errors = errors_repair.repair_other_errors(other_errors)

    # add functions needed to merge the repaired errors in the dataset
    print ("Merging the repaired errors in the dataset...")
    __merge_repaired_errors()

    
    # add functions needed to repair errors in the dataset
    print ("creating visualisation...")
    # add functions needed to create visualisation of the dataset
    # publish the visualisation in the artifacts folder
    print ("cleaning the dataset finished...")



