import pandas as pd

# Read dataset: import as csv scheme, no header in dataset, define columns
df = pd.read_csv("basic_dataset/covtype.data", header=None, names=COLUMNS, dtype=DTYPES)

# Columns 0 to 9: the ten numeric features
NUMERIC = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways", "Hillshade_9am",
    "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]

# Columns 10 to 13: 4 wilderness areas, 14 to 53: 40 soil types, 54: label
COLUMNS = (
    NUMERIC
    + [f"Wilderness_Area{i}" for i in range(1, 5)]
    + [f"Soil_Type{i}" for i in range(1, 41)]
    + ["Cover_Type"]
)

# Data types: the ten numeric ones need int16, the rest fits into int8
# saves a lot of RAM (about 32 MB instead of about 255 MB)
DTYPES = {c: "int16" for c in NUMERIC}
DTYPES.update({c: "int8" for c in COLUMNS if c not in NUMERIC})







# quick sanity check: for testing, delete later
print(df.shape)                                        # (581012, 55)
print(df["Cover_Type"].value_counts().sort_index())    # label distribution
print(df.isna().sum().sum())                           # 0 = no missing values
print(df.memory_usage(deep=True).sum() / 1e6, "MB")    # about 32
