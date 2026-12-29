# this is a dummy caller for our cleaner script
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

#from clean_src import errors_find
#from clean_src.clean import clean, get_skip_list

import clean as errors_find
from clean import clean, get_skip_list

DATA_DIR = Path(__file__).parent / "docs" / "team_01"
RESULTS_DIR = Path(__file__).parent / "results"
START_TIME = time.perf_counter()

# the fixed model (do not change) lives in docs/team_01/festes_modell.py
sys.path.insert(0, str(DATA_DIR))
from festes_modell import fit_predict, macro_f1

# ---- settings ----
# run the ablation (takes a few minutes, 5 LightGBM models per configuration)
RUN_ABLATION = True
# steps that are measured in the ablation, in this order (cumulative = step 1, 1+2, 1+2+3, ...)
# only add steps that are really implemented, placeholders ("other") change nothing and only cost time
# (all implemented steps of clean(), same order as get_skip_list(); "missing labels" changes nothing on our
# train data, because it has no empty labels, but the step is implemented, so it is measured too)
# careful: validation comes from train, so repairs of train-only leakage (e.g. Survey_ID carries label
# information in train but not in test) look WORSE here although they help on the real test
ABLATION_STEPS = ["unit errors", "missing values", "missing labels", "duplicates", "wrong labels",
                  "leakages", "distributional differences"]
# 1 of VALIDATION_FOLDS parts of train is held back as validation (5 -> 20 %)
# (test.csv has no labels, so we can not measure on it)
VALIDATION_FOLDS = 5
# every seed = another train/validation split (task: at least 3 seeds per configuration, report mean and spread)
# the seeds are RANDOM_SEED, RANDOM_SEED + 1, ... (the fixed model has its own seeds and does not change)
NUMBER_OF_SEEDS = 3
RANDOM_SEED = 42
SEEDS = [RANDOM_SEED + offset for offset in range(NUMBER_OF_SEEDS)]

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


def split_train_validation(seed=RANDOM_SEED):
    """Split train into a training part and a validation part (the seed decides which rows land where).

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

    splitter = StratifiedGroupKFold(n_splits=VALIDATION_FOLDS, shuffle=True, random_state=seed)
    train_positions, validation_positions = next(splitter.split(train, train[schema["target"]], groups=group_of_row))
    return train.iloc[train_positions], train.iloc[validation_positions]


def run_ablation():
    """Measures every configuration with every seed, prints mean + standard deviation and saves two CSVs."""
    target = schema["target"]

    # configurations: nothing, each step alone, cumulative
    configurations = [("baseline (no repair)", [])]
    configurations += [("only " + step, [step]) for step in ABLATION_STEPS]
    configurations += [("cumulative up to " + step, ABLATION_STEPS[:position + 1])
                       for position, step in enumerate(ABLATION_STEPS)]

    print("\n-------------------------- Ablation --------------------------")
    print(f"{len(configurations)} configurations x {len(SEEDS)} seeds {SEEDS}\n")
    results = []
    for seed in SEEDS:
        # a new split per seed; duplicate groups stay together (see split_train_validation)
        train_part, validation_part = split_train_validation(seed)
        # validation part is treated like test: features without labels go through clean(),
        # the labels are only used for the score
        validation_labels = validation_part[target]
        validation_features = validation_part.drop(columns=[target])
        print(f"seed {seed}: train part {len(train_part)} rows, validation part {len(validation_part)} rows")

        baseline_score = None
        for name, active_steps in configurations:
            score, number_of_rows, number_of_columns = evaluate(
                train_part, validation_features, validation_labels, active_steps)
            if baseline_score is None:
                baseline_score = score
            # the delta is computed per seed (same split), so it measures the effect of the repair, not of the split
            results.append({"seed": seed, "configuration": name, "macro_f1": score,
                            "delta_to_baseline": score - baseline_score,
                            "train_rows": number_of_rows, "train_columns": number_of_columns})
            print(f"  done: {name}")

    # one row per (configuration, seed) -> mean and standard deviation over the seeds
    # (std = sample standard deviation, ddof=1; with only 1 seed it is empty)
    per_seed = pd.DataFrame(results)
    grouped = per_seed.groupby("configuration", sort=False)
    summary = grouped.agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                          delta_mean=("delta_to_baseline", "mean"), delta_std=("delta_to_baseline", "std"),
                          train_rows=("train_rows", "mean"), train_columns=("train_columns", "mean")).reset_index()

    RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(RESULTS_DIR / "ablation_summary.csv", index=False)
    per_seed.to_csv(RESULTS_DIR / "ablation_per_seed.csv", index=False)

    print(f"\nMacro F1 on the validation part, mean +/- std over {len(SEEDS)} seeds\n")
    table = pd.DataFrame({
        "configuration": summary["configuration"],
        "macro_f1": [f"{mean:.4f} +/- {std:.4f}" for mean, std in zip(summary["macro_f1_mean"], summary["macro_f1_std"])],
        "delta_to_baseline": [f"{mean:+.4f} +/- {std:.4f}" for mean, std in zip(summary["delta_mean"], summary["delta_std"])],
        "train_rows (mean)": summary["train_rows"].round(0).astype(int),
        "train_columns": summary["train_columns"].round(0).astype(int)})
    print(table.to_string(index=False))
    print(f"\nCSV written: {RESULTS_DIR / 'ablation_summary.csv'} and ablation_per_seed.csv")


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

print(f"\nTotal runtime: {time.perf_counter() - START_TIME:.1f} s")
