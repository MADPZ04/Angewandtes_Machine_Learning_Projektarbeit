# this is a dummy caller for our cleaner script
import contextlib
import io
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

#from clean_src import errors_find
#from clean_src.clean import clean, get_skip_list

import clean as errors_find
from clean import clean, get_skip_list

DATA_DIR = Path(__file__).parent / "docs" / "team_01"

# the fixed model (do not change) lives in docs/team_01/festes_modell.py
sys.path.insert(0, str(DATA_DIR))
from festes_modell import fit_predict, macro_f1

# ---- settings ----
# run the ablation (takes a few minutes, 5 LightGBM models per configuration)
RUN_ABLATION = True
# steps that are measured in the ablation, in this order (cumulative = step 1, 1+2, 1+2+3, ...)
# only add steps that are really implemented, placeholders change nothing and only cost time
# careful: validation comes from train, so repairs of train-only leakage (e.g. Survey_ID carries label
# information in train but not in test) look WORSE here although they help on the real test
ABLATION_STEPS = ["unit errors", "missing values", "duplicates", "wrong labels", "leakages", "distributional differences"]
# 1 of VALIDATION_FOLDS parts of train is held back as validation (5 -> 20 %)
# (test.csv has no labels, so we can not measure on it)
VALIDATION_FOLDS = 5
RANDOM_SEED = 42

# load schema
with open(DATA_DIR / "schema.json", encoding="utf-8") as schema_file:
    schema = json.load(schema_file)

# load real train/test data (train contains the target column, test does not)
train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

#list of skipable steps for ablation can be easily used
skip_list = get_skip_list()

# clean the training data, test is passed along for comparison only
train_clean = clean(train, schema, test=test)
# clean the test data, using the cleaned training data as reference
test_clean = clean(test, schema, train_clean=train_clean)

#print(f"train: {train.shape} -> {train_clean.shape}")
#print(f"test:  {test.shape} -> {test_clean.shape}")

# ---- predictions.csv (submission) ----
# fixed model trained on the FULL cleaned train, predictions for the cleaned test.csv
# required: exactly the columns row_id,label and one row per test row in the same order
PREDICTIONS_FILE = Path(__file__).parent / "predictions.csv"

predicted_labels = fit_predict(train_clean, test_clean, schema)
predictions = pd.DataFrame({"row_id": test_clean[schema["id"]].values, "label": predicted_labels})
# clean() must not drop or reorder test rows, otherwise the submission is invalid
assert len(predictions) == len(test), "predictions.csv: number of rows differs from test.csv"
assert (predictions["row_id"].values == test[schema["id"]].values).all(), "predictions.csv: row_id order differs from test.csv"
predictions.to_csv(PREDICTIONS_FILE, index=False)
print(f"predictions written: {PREDICTIONS_FILE.name} ({len(predictions)} rows)")
print(predictions["label"].value_counts().sort_index().to_string())


# ---- ablation ----
def evaluate(train_part, validation_features, validation_labels, active_steps):
    """Clean with only active_steps switched on and return macro F1 on the validation part."""
    skip = [step for step in skip_list if step not in active_steps]
    # clean() prints a lot, hide it here so the table stays readable
    with contextlib.redirect_stdout(io.StringIO()):
        train_part_clean = clean(train_part, schema, test=validation_features, skip=skip)
        validation_clean = clean(validation_features, schema, train_clean=train_part_clean, skip=skip)
    score = macro_f1(train_part_clean, validation_clean, validation_labels, schema)
    return score, len(train_part_clean), train_part_clean.shape[1]


def split_train_validation():
    """Split train into a training part and a validation part.

    stratified: every class is in both parts.
    grouped: all copies of a duplicate group land in the SAME part. otherwise the model
    has already seen a copy of a validation row, the baseline looks too good and
    removing duplicates looks like it makes things worse.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        duplicate_groups = errors_find.find_duplicates(train, schema)
    # every row is its own group, rows of a duplicate group share the index of their original
    group_of_row = pd.Series(train.index, index=train.index)
    for group in duplicate_groups:
        group_of_row.loc[group] = group[0]

    splitter = StratifiedGroupKFold(n_splits=VALIDATION_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    train_positions, validation_positions = next(splitter.split(train, train[schema["target"]], groups=group_of_row))
    return train.iloc[train_positions], train.iloc[validation_positions]


def run_ablation():
    target = schema["target"]
    train_part, validation_part = split_train_validation()
    # validation part is treated like test: features without labels go through clean(),
    # the labels are only used for the score
    validation_labels = validation_part[target]
    validation_features = validation_part.drop(columns=[target])

    # configurations: nothing, each step alone, cumulative
    configurations = [("baseline (no repair)", [])]
    configurations += [("only " + step, [step]) for step in ABLATION_STEPS]
    configurations += [("cumulative up to " + step, ABLATION_STEPS[:position + 1])
                       for position, step in enumerate(ABLATION_STEPS)]

    print("\n-------------------------- Ablation --------------------------")
    print(f"train part: {len(train_part)} rows, validation part: {len(validation_part)} rows\n")
    results = []
    baseline_score = None
    for name, active_steps in configurations:
        score, number_of_rows, number_of_columns = evaluate(
            train_part, validation_features, validation_labels, active_steps)
        if baseline_score is None:
            baseline_score = score
        results.append({"configuration": name,
                        "macro_f1": round(score, 4),
                        "delta_to_baseline": round(score - baseline_score, 4),
                        "train_rows": number_of_rows,
                        "train_columns": number_of_columns})
        print(f"done: {name}")

    print()
    print(pd.DataFrame(results).to_string(index=False))


# ---- score with all steps ----
# test.csv has no labels -> hold back a part of train as validation and use its labels
train_part, validation_part = split_train_validation()
validation_labels = validation_part[schema["target"]]
validation_features = validation_part.drop(columns=[schema["target"]])

train_part_clean = clean(train_part, schema, test=validation_features)
validation_clean = clean(validation_features, schema, train_clean=train_part_clean)
score = macro_f1(train_part_clean, validation_clean, validation_labels, schema)
print(f"Score (macro F1 on validation part): -> {score:.4f}")


if RUN_ABLATION:
    run_ablation()
