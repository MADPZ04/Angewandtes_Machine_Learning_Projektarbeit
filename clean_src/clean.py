import pandas as pd

# imports of libs
from . import errors_find
from . import errors_repair
from . import errors_plot
#from . import import_basicdataset

# public functions
def get_skip_list():
    # order = order in which the steps run in clean()
    return ["unit errors", "missing values", "missing labels", "duplicates", "wrong labels",
            "leakages", "distributional differences", "other"]

def clean(df: pd.DataFrame, schema: dict, train_clean: pd.DataFrame | None = None,
          test: pd.DataFrame | None = None, skip=None) -> pd.DataFrame:
    if skip is None:
        skip = []

    target = schema["target"]
    is_train = target in df.columns

    df = df.copy()

    if is_train:
        # rows may be dropped here, test is only for comparison (never copy test rows into train)
        print("\n-------------------------------------------------------------------")
        print("-------------------------- Train Finding --------------------------")
        print("-------------------------------------------------------------------")
        print ("Finding dataset errors started...\n")
        if "duplicates" not in skip:
            duplicates = errors_find.find_duplicates(df, schema)
        if "unit errors" not in skip:
            unit_errors = errors_find.find_unit_errors(df, schema)
        if "missing values" not in skip:
            missing_values = errors_find.find_missing_values(df, schema)
        if "missing labels" not in skip:
            missing_labels = errors_find.find_missing_labels(df, schema)
        # wrong labels are found later (in the cleaning part): the model-based check needs
        # data whose unit errors and missing values are already repaired
        if "leakages" not in skip:
            leakages = errors_find.find_leakages(df, schema)
        if "distributional differences" not in skip:
            distributional_differences = errors_find.find_distributional_differences(df, test, schema)
        # this function is a placeholder for any other error finding functions that may be needed in the future
        if "other" not in skip:
            other_errors = errors_find.find_other_errors(df)

        print("\n-------------------------------------------------------------------")
        print("-------------------------- Train Cleaning -------------------------")
        print("-------------------------------------------------------------------")
        print ("Cleaning the dataset started...\n")
        if "duplicates" not in skip:
            df = errors_repair.repair_duplicates(df, duplicates)
        if "unit errors" not in skip:
            df = errors_repair.repair_unit_errors(df, unit_errors)
        if "missing values" not in skip:
            df = errors_repair.repair_missing_values(df, missing_values, schema)
        if "missing labels" not in skip:
            df = errors_repair.repair_missing_labels(df, missing_labels)
        if "wrong labels" not in skip:
            wrong_labels = errors_find.find_wrong_labels(df, schema)
            df = errors_repair.repair_wrong_labels(df, wrong_labels)
        if "leakages" not in skip:
            df = errors_repair.repair_leakages(df, leakages)
        if "distributional differences" not in skip:
            # oversampling: adds copies of training rows, so the result has to be taken over into df
            df = errors_repair.repair_distributional_differences(df, distributional_differences, schema)
        # this function is a placeholder for any other error finding functions that may be needed in the future
        if "other" not in skip:
            repaired_other_errors = errors_repair.repair_other_errors(other_errors)
    else:
        # test has no target column -> no missing labels, no wrong labels
        # test must keep ALL rows in the same order + row_id -> no duplicate removal, no oversampling
        # use train_clean as reference (e.g. medians, which columns were removed)
        print("\n------------------------------------------------------------------")
        print("-------------------------- Test Finding --------------------------")
        print("------------------------------------------------------------------")
        print ("Finding dataset errors started...\n")
        if "unit errors" not in skip:
            unit_errors = errors_find.find_unit_errors(df, schema)
        if "missing values" not in skip:
            missing_values = errors_find.find_missing_values(df, schema)
        if "leakages" not in skip:
            # test takes over the decision of train: drop exactly the columns that train_clean no longer has
            leakages = [column for column in df.columns if train_clean is not None and column not in train_clean.columns]
            # clean(test, schema) may also be called without train_clean: then find the id-like columns of test
            for column in errors_find.find_leakages(df, schema):
                if column not in leakages:
                    leakages.append(column)
        # this function is a placeholder for any other error finding functions that may be needed in the future
        if "other" not in skip:
            other_errors = errors_find.find_other_errors(df)

        print("\n-------------------------------------------------------------------")
        print("-------------------------- Test Cleaning --------------------------")
        print("-------------------------------------------------------------------")
        print ("Cleaning the dataset started...\n")
        if "unit errors" not in skip:
            df = errors_repair.repair_unit_errors(df, unit_errors)
        # fill with values from train_clean, not from test itself
        if "missing values" not in skip:
            df = errors_repair.repair_missing_values(df, missing_values, schema, train_clean=train_clean)
        if "leakages" not in skip:
            df = errors_repair.repair_leakages(df, leakages)
        # this function is a placeholder for any other error finding functions that may be needed in the future
        if "other" not in skip:
            repaired_other_errors = errors_repair.repair_other_errors(other_errors)

    # add functions needed to repair errors in the dataset
    print ("creating visualisation...")
    # add functions needed to create visualisation of the dataset
    # publish the visualisation in the artifacts folder
    print ("cleaning the dataset finished...")
    return df
