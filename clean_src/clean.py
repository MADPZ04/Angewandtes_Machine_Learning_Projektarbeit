import pandas as pd

# imports of libs
from . import errors_find
from . import errors_repair
from . import errors_plot
#from . import import_basicdataset

# public functions

def clean(df: pd.DataFrame, schema: dict, train_clean: pd.DataFrame | None = None,
          test: pd.DataFrame | None = None) -> pd.DataFrame:
    target = schema["target"]
    is_train = target in df.columns

    df = df.copy()

    # tbd fill correct format of df and schema
    dataset = 0
    train_dataset = 0
    test_dataset = 0

    if is_train:
        # rows may be dropped here, test is only for comparison (never copy test rows into train)
        print ("[train] Finding dataset errors started...")
        missing_labels = errors_find.find_missing_labels(dataset)
        missing_values = errors_find.find_missing_values(dataset)
        duplicates = errors_find.find_duplicates(dataset)
        leakages = errors_find.find_leakages(dataset)
        distributional_differences = errors_find.find_distributional_differences(train_dataset, test_dataset)
        # this function is a placeholder for any other error finding functions that may be needed in the future
        other_errors = errors_find.find_other_errors(dataset)

        print ("[train] Cleaning the dataset started...")
        repaired_missing_labels = errors_repair.repair_missing_labels(missing_labels)
        repaired_missing_values = errors_repair.repair_missing_values(missing_values)
        repaired_duplicates = errors_repair.repair_duplicates(duplicates)
        repaired_leakages = errors_repair.repair_leakages(leakages)
        repaired_distributional_differences = errors_repair.repair_distributional_differences(distributional_differences)
        # this function is a placeholder for any other error finding functions that may be needed in the future
        repaired_other_errors = errors_repair.repair_other_errors(other_errors)

    else:
        # test must keep ALL rows in the same order + row_id -> no duplicate removal
        # use train_clean as reference (e.g. medians, which columns were removed)
        print ("[test] Finding dataset errors started...")
        missing_values = errors_find.find_missing_values(dataset)
        leakages = errors_find.find_leakages(dataset)
        distributional_differences = errors_find.find_distributional_differences(train_dataset, test_dataset)
        # this function is a placeholder for any other error finding functions that may be needed in the future
        other_errors = errors_find.find_other_errors(dataset)

        print ("[test] Cleaning the dataset started...")
        # fill with values from train_clean, not from test itself
        repaired_missing_values = errors_repair.repair_missing_values(missing_values)
        # remove the same columns as in train_clean
        repaired_leakages = errors_repair.repair_leakages(leakages)
        repaired_distributional_differences = errors_repair.repair_distributional_differences(distributional_differences)
        # this function is a placeholder for any other error finding functions that may be needed in the future
        repaired_other_errors = errors_repair.repair_other_errors(other_errors)

    # add functions needed to repair errors in the dataset
    print ("creating visualisation...")
    # add functions needed to create visualisation of the dataset
    # publish the visualisation in the artifacts folder
    print ("cleaning the dataset finished...")
    return df
