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
| `predictions.csv` | submission: `row_id,label` for every row of `test.csv`, same order |
| `tests/test_clean.py` | tests for the cleaning functions (plain script, no pytest needed) |
| `results/` | CSV output of `evaluation.py` |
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

`dummy_main.py` and `evaluation.py` expect the data in `docs/team_01/`:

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
   `predictions.csv` (columns `row_id,label`, one row per test row, same order - two asserts check this),
5. hold back 20 % of train (`VALIDATION_FOLDS = 5`) and print the macro F1 of the cleaned pipeline,
6. with `RUN_ABLATION = True` additionally print a table with every step alone and cumulatively:
   `macro_f1`, `delta_to_baseline`, rows and columns.

Runtime: cleaning train + test takes a few seconds. The ablation trains 13 configurations with 5
LightGBM models each, so it takes a few minutes. Set `RUN_ABLATION = False` (top of
`dummy_main.py`) if you only need `predictions.csv` and the score line.

Output of a run in short:

```
predictions written: predictions.csv (20000 rows)
Score (macro F1 on validation part): -> 0.6042
```

## 4. Call `clean()` from your own code

```python
import json
import pandas as pd
from clean import clean, get_skip_list

schema = json.load(open("docs/team_01/schema.json"))
train = pd.read_csv("docs/team_01/train.csv")
test = pd.read_csv("docs/team_01/test.csv")

# train: test is handed in for comparison only
train_clean = clean(train, schema, test=test)

# test: takes the cleaned train as reference (medians, removed columns)
test_clean = clean(test, schema, train_clean=train_clean)
```

`clean()` returns a new DataFrame and leaves the handed-in frame untouched. Train may lose rows
(labels that cannot be trusted) and get copies (balancing), test keeps every row in the same order
with its `row_id`. Afterwards every column except target and id is numeric.

To leave steps out, pass their names from `get_skip_list()`:

```python
print(get_skip_list())   # names of the steps in the order clean() runs them

train_clean = clean(train, schema, test=test, skip=["wrong labels"])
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

## Notes

- Do not edit `predictions.csv` or `docs/team_01/festes_modell.py` by hand.
- `clean.py` must not hard-code column names, row ids or thresholds from our dataset: the graded
  variant is another split with other error rates.
