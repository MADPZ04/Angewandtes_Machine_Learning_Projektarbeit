As requested in this file we will add the project documentation and results:


# General rules:

Do not push directly on main.\
Create merge requests. The architect will review and will accept or add comments.
SW-Architect will revert commits on main asap.
Exception SW-Architects.


# Code conventions:

The coding guidelines (naming, private functions, docstrings) are in [docs/CodingGuidelines.md](docs/CodingGuidelines.md).


# Explanation file structur decissions
The decission to arrange files in present structure is due to different reasons:
- reduce possible merge-conflicts for all developpers in this team
- this way we are capsulating each main task of this python package


# Repository structure

| File / folder | What it is |
|---|---|
| `clean.py` | the deliverable: `clean(df, schema, train_clean=None, test=None, skip=None)`, one step per kind of data error |
| `dummy_main.py` | runs the whole pipeline end to end and writes `predictions.csv` |
| `evaluation.py` | validation of the error detection: injects known errors, prints precision / recall / F1 per error type |
| `predictions.csv` | submission: `row_id,label` for every row of `test.csv`, same order (has to be in the root folder, see `docs/team_01/LIESMICH.md`) |
| `plots.py` | creates all figures of the report |
| `tests/test_clean.py` | tests for the cleaning functions (plain script, no pytest needed) |
| `results/` | CSV output of `evaluation.py` (`evaluation_*.csv`) and of the ablation in `dummy_main.py` (`ablation_*.csv`), copy of `predictions.csv` |
| `results/figures/` | figures as PNG, output of `plots.py` |
| `docs/team_01/` | `train.csv`, `test.csv`, `schema.json`, `festes_modell.py` (fixed model - do not change), `Testreport.md` |
| `docs/basic_dataset/` | original CoverType data, only for `evaluation.py` and for analysis - never read it from `clean.py` |


# For User of this python package

## 1. Requirements

Python 3.11 (the versions we are graded with; `clean.py` needs at least 3.10 because of the type annotations).

```bash
pip install -r requirements.txt
```

On macOS LightGBM needs OpenMP. If `import lightgbm` fails with a `libomp` error:

```bash
brew install libomp
```

## 2. Input data

`dummy_main.py`, `evaluation.py` and `plots.py` expect the data in `docs/team_01/`:

- `train.csv` - features plus the label `Cover_Type` and `row_id`
- `test.csv` - features without label, with `row_id`
- `schema.json` - target column, id column and the type of every column (`numeric` / `binary`)

## 3. Run the pipeline (`dummy_main.py`)

```bash
python dummy_main.py
```

The script does, in this order:

1. read `docs/team_01/train.csv`, `test.csv` and `schema.json`,
2. clean train: `clean(train, schema, test=test)` - test is handed in for comparison only,
3. clean test with the cleaned train as reference: `clean(test, schema, train_clean=train_clean)`,
4. train the fixed model from `docs/team_01/festes_modell.py` on the cleaned train and write
   `predictions.csv` (columns `row_id,label`, one row per test row, same order - two asserts check this)
   to the root folder and, with the same content, to `results/`,
5. hold back 20 % of train (`VALIDATION_FOLDS = 5`) and print the macro F1 of the cleaned pipeline,
6. with `RUN_ABLATION = True` additionally run the ablation: every step alone and cumulatively, each with
   3 seeds (3 different train/validation splits). Prints mean +/- standard deviation of `macro_f1` and
   `delta_to_baseline` and writes `results/ablation_summary.csv` and `results/ablation_per_seed.csv`.

Runtime: cleaning train + test takes a few seconds. The ablation runs 15 configurations with
3 seeds and 5 LightGBM models each, so it takes several minutes. Set `RUN_ABLATION = False` (top of
`dummy_main.py`) if you only need `predictions.csv` and the score line.

Output of a run in short:

```
predictions written: results/predictions.csv (20000 rows)
predictions written: predictions.csv (20000 rows)
Score (macro F1 on validation part): -> 0.6042
```

## 4. Use `clean()` in your own code

```python
import json
import pandas as pd
from clean import clean, get_skip_list

with open("docs/team_01/schema.json", encoding="utf-8") as schema_file:
    schema = json.load(schema_file)
train = pd.read_csv("docs/team_01/train.csv")
test = pd.read_csv("docs/team_01/test.csv")

# train: test is handed in for comparison only
train_clean = clean(train, schema, test=test)

# test: takes the cleaned train as reference (medians, removed columns)
test_clean = clean(test, schema, train_clean=train_clean)

# optional: switch off single steps, get_skip_list() returns all step names
print(get_skip_list())
train_without_duplicates_step = clean(train, schema, test=test, skip=["duplicates"])
```

## 5. Tests

```bash
python tests/test_clean.py
```

No extra packages needed. The script prints `passed: <name>` per test and ends with
`<n> tests passed`. The values from the run on the real data are in
[docs/team_01/Testreport.md](docs/team_01/Testreport.md).

## 6. Evaluation of the error detection

```bash
python evaluation.py
```

Builds known errors into two clean bases (the cleaned `train.csv` and the original CoverType data
from `docs/basic_dataset/covtype.data.gz`), runs the `find_*` functions of `clean.py` on them and
prints precision, recall and F1 per error type over 3 seeds. Writes
`results/evaluation_per_seed.csv` and `results/evaluation_summary.csv`.

## 7. Figures

```bash
python plots.py
```

Writes all figures to `results/figures/`: class distribution, unit errors before / after, train / test
distribution, precision / recall of the error detection, ablation and confusion matrix. It reads the CSV files
in `results/`, so run `dummy_main.py` and `evaluation.py` first if `clean.py` has changed.

## Notes

- Do not edit `predictions.csv` or `docs/team_01/festes_modell.py` by hand.
- `clean.py` must not hard-code column names, row ids or thresholds from our dataset: the graded
  variant has the same kinds of errors but other error rates and possibly another base dataset.
