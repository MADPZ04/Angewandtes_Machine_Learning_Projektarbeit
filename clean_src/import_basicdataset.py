import pandas as pd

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
    + [f"Wilderness_Area{number}" for number in range(1, 5)]
    + [f"Soil_Type{number}" for number in range(1, 41)]
    + ["Cover_Type"]
)

# Data types: the ten numeric ones need int16, the rest fits into int8
# saves a lot of RAM (about 32 MB instead of about 255 MB)
DTYPES = {column: "int16" for column in NUMERIC}
DTYPES.update({column: "int8" for column in COLUMNS if column not in NUMERIC})

# Read dataset: import as csv scheme, no header in dataset, define columns
df = pd.read_csv("clean_src/basic_dataset/covtype.data", header=None, names=COLUMNS, dtype=DTYPES)





#-----------------------------------------------------------------------
# ---- quick data check: for testing, delete later -----

# dataset statistics
print("-------------------------- Datensatz --------------------------")
print()
print(f"Shape: {df.shape}")
print(f"Spalten: {len(df.columns)}")
print(f"Zeilen: {len(df):,}")
print(f"Fehlende Werte: {df.isna().sum().sum()}")
print(f"Speicher: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
print("\n")

# information about the dataset
print("-------------------------- Informationen mit df.info --------------------------")
print()
df.info() 
print("\n")

print("-------------------------- Visualisierung der Verteilung --------------------------")
print()
df[NUMERIC].hist(bins=50, figsize=(12, 12), layout=(5, 2), edgecolor="black")
