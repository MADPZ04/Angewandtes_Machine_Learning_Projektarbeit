# this is a dummy caller for our cleaner script
import json
from pathlib import Path

import pandas as pd

from clean_src.clean import clean, get_skip_list

DATA_DIR = Path(__file__).parent / "docs" / "team_01"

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

print(f"train: {train.shape} -> {train_clean.shape}")
print(f"test:  {test.shape} -> {test_clean.shape}")
