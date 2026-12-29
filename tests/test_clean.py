"""Tests der Funktionen aus clean.py für die Issues 5, 8, 10, 13 und 16.

Läuft ohne zusätzliche Pakete (kein pytest nötig):
    python tests/test_clean.py
Mit pytest funktionieren die test_*-Funktionen genauso:
    pytest tests
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import clean as cleaning

# feste Zufallszahlen: die Tests liefern immer dieselben Werte
RANDOM_SEED = 0


def _schema():
    """Schema wie in docs/team_01/schema.json, nur mit den Spalten der Testdaten."""
    return {"target": "Cover_Type",
            "id": "row_id",
            "columns": {"Elevation": "numeric",
                        "Hillshade_3pm": "numeric",
                        "Wilderness_Area_3": "binary",
                        "Soil_Type_9": "binary"}}


def _dataset(number_of_rows=200, placeholder_share=0.15):
    """Kleiner Datensatz mit Fehlern (Platzhalter, leere Zelle) als Grundlage für alle Tests."""
    random_generator = np.random.default_rng(RANDOM_SEED)
    dataset = pd.DataFrame({"row_id": range(number_of_rows),
                            "Cover_Type": random_generator.choice([1, 2], number_of_rows, p=[0.9, 0.1]),
                            "Elevation": random_generator.choice(range(100, 281, 20), number_of_rows),
                            "Hillshade_3pm": random_generator.choice(range(50, 251, 10), number_of_rows),
                            "Wilderness_Area_3": (random_generator.random(number_of_rows) < 0.1).astype(int),
                            "Soil_Type_9": (random_generator.random(number_of_rows) < 0.3).astype(int)})
    # -999 als Platzhalter (mindestens _PLACEHOLDER_MIN_COUNT mal) und eine echte leere Zelle
    number_of_placeholders = max(cleaning._PLACEHOLDER_MIN_COUNT, int(placeholder_share * number_of_rows))
    dataset.loc[dataset.index[:number_of_placeholders], "Elevation"] = -999.0
    dataset.loc[dataset.index[0], "Hillshade_3pm"] = np.nan
    return dataset


def test_find_wrong_datatypes():
    """find_wrong_datatypes findet Zahlen, die als Text gespeichert sind (Issue 16)."""
    dataset = _dataset()
    dataset["Elevation"] = dataset["Elevation"].astype(str)
    dataset["Hillshade_3pm"] = dataset["Hillshade_3pm"].astype(str)
    dataset.loc[dataset.index[2], "Hillshade_3pm"] = "keine Zahl"

    found_wrong_datatypes = cleaning.find_wrong_datatypes(dataset, _schema())

    assert set(found_wrong_datatypes) == {"Elevation", "Hillshade_3pm"}
    assert found_wrong_datatypes["Elevation"]["expected"] == "numeric"
    assert found_wrong_datatypes["Elevation"]["found"] == "object"
    # nur der dtype ist falsch, jede Zelle ist eine Zahl
    assert found_wrong_datatypes["Elevation"]["rows"] == []
    assert found_wrong_datatypes["Hillshade_3pm"]["rows"] == [0, 2]   # NaN als Text zählt auch
    # binäre Spalten sind Zahlen und werden nicht gemeldet
    assert "Wilderness_Area_3" not in found_wrong_datatypes


def test_repair_wrong_datatypes():
    """repair_wrong_datatypes macht aus Text Zahlen, Komma als Dezimaltrennzeichen, Rest NaN."""
    dataset = _dataset()
    dataset["Elevation"] = dataset["Elevation"].astype(str)
    dataset.loc[dataset.index[3], "Elevation"] = "6,5"
    dataset.loc[dataset.index[4], "Elevation"] = " keine Zahl "
    found_wrong_datatypes = cleaning.find_wrong_datatypes(dataset, _schema())

    cleaned_dataset = cleaning.repair_wrong_datatypes(dataset, found_wrong_datatypes)

    assert cleaned_dataset["Elevation"].dtype == float
    assert cleaned_dataset["Elevation"].iloc[3] == 6.5
    assert pd.isna(cleaned_dataset["Elevation"].iloc[4])
    # alle anderen Zellen bleiben erhalten
    assert cleaned_dataset["Elevation"].notna().sum() == len(dataset) - 1


def test_clean_converts_text_columns_first():
    """clean() wandelt Textspalten vor allen anderen Schritten um, sonst brechen die Prüfungen ab."""
    dataset = _dataset()
    dataset["Hillshade_3pm"] = dataset["Hillshade_3pm"].astype(str)

    cleaned_dataset = cleaning.clean(dataset, _schema(), skip=["wrong labels", "other"])

    assert cleaned_dataset["Hillshade_3pm"].dtype == float
    assert not cleaned_dataset["Hillshade_3pm"].isna().any()


def test_find_missing_values():
    """find_missing_values findet NaN und Platzhalter, aber nicht das Target."""
    dataset = _dataset()
    found_missing_values = cleaning.find_missing_values(dataset, _schema())

    assert set(found_missing_values) == {"Elevation", "Hillshade_3pm"}
    assert found_missing_values["Elevation"]["placeholders"] == [-999.0]
    assert len(found_missing_values["Elevation"]["rows"]) == 30
    assert found_missing_values["Hillshade_3pm"]["placeholders"] == []
    assert found_missing_values["Hillshade_3pm"]["rows"] == [0]


def test_repair_missing_values():
    """repair_missing_values ersetzt Platzhalter durch NaN und füllt mit Median bzw. häufigstem Wert."""
    dataset = _dataset()
    dataset.loc[dataset.index[1], "Wilderness_Area_3"] = np.nan
    found_missing_values = cleaning.find_missing_values(dataset, _schema())

    cleaned_dataset = cleaning.repair_missing_values(dataset, found_missing_values, _schema())
    feature_columns = [column for column in dataset.columns if column not in ("row_id", "Cover_Type")]

    assert not cleaned_dataset[feature_columns].isna().any().any()
    assert -999.0 not in cleaned_dataset["Elevation"].values
    # Median der Zeilen ohne Platzhalter
    expected_median = dataset.loc[dataset.index[30:], "Elevation"].median()
    assert (cleaned_dataset.loc[dataset.index[:30], "Elevation"] == expected_median).all()
    # binäre Spalte: häufigster Wert (0 oder 1), nie ein Mittelwert dazwischen
    assert cleaned_dataset["Wilderness_Area_3"].iloc[1] in (0.0, 1.0)


def test_repair_missing_values_test_uses_train_clean():
    """Im Test kommen die Füllwerte aus train_clean, nie aus dem Test selbst."""
    train = _dataset()
    train_clean = cleaning.repair_missing_values(train, cleaning.find_missing_values(train, _schema()), _schema())

    test = _dataset()
    # Test-Median wäre 0, train_clean hat einen viel höheren Median
    test["Hillshade_3pm"] = 0.0
    test.loc[test.index[0], "Hillshade_3pm"] = np.nan
    found_missing_values = cleaning.find_missing_values(test, _schema())
    cleaned_test = cleaning.repair_missing_values(test, found_missing_values, _schema(), train_clean=train_clean)

    assert cleaned_test["Hillshade_3pm"].iloc[0] == train_clean["Hillshade_3pm"].median()
    assert cleaned_test["Hillshade_3pm"].iloc[0] != 0.0


def test_find_distributional_differences():
    """find_distributional_differences meldet nur deutlich unterschiedliche binäre Spalten."""
    train = _dataset()
    test = _dataset()
    test["Wilderness_Area_3"] = 0
    test.loc[test.index[:100], "Wilderness_Area_3"] = 1   # 50 % statt 10 %
    test["Elevation"] = train["Elevation"] * 2            # numerisch verschoben: nur melden

    found = cleaning.find_distributional_differences(train, test, _schema())

    assert set(found["binary"]) == {"Wilderness_Area_3"}
    assert found["binary"]["Wilderness_Area_3"]["test"] == 0.5
    assert "Elevation" in found["numeric"]
    assert "Hillshade_3pm" not in found["binary"]
    # ohne Testdaten gibt es nichts zu vergleichen
    assert cleaning.find_distributional_differences(train, None, _schema()) == {"binary": {}, "numeric": {}}


def test_repair_distributional_differences():
    """repair_distributional_differences kopiert nur Trainingszeilen bis zum Testanteil und hebt kleine Klassen an."""
    dataset = _dataset(number_of_rows=400)
    found = {"binary": {"Wilderness_Area_3": {"train": 0.1, "test": 0.3}},
             "numeric": {}}

    repaired_dataset = cleaning.repair_distributional_differences(dataset, found, _schema())

    assert len(repaired_dataset) > len(dataset)
    # Anteil der Einsen kommt näher an den Testanteil, ohne ihn zu überschreiten
    assert repaired_dataset["Wilderness_Area_3"].mean() > dataset["Wilderness_Area_3"].mean()
    assert repaired_dataset["Wilderness_Area_3"].mean() <= 0.3 + 0.02
    # jede Klasse hat mindestens _MIN_CLASS_SHARE_OF_LARGEST der größten Klasse
    class_counts = repaired_dataset["Cover_Type"].value_counts()
    assert class_counts.min() >= cleaning._MIN_CLASS_SHARE_OF_LARGEST * class_counts.max() - 1
    # nichts zu reparieren -> Datensatz bleibt unverändert
    unchanged = cleaning.repair_distributional_differences(dataset, {"binary": {}, "numeric": {}}, _schema())
    assert len(unchanged) == len(dataset)


def test_find_categorical_values():
    """find_categorical_values findet Textspalten mit wenigen Kategorien (Issue 21)."""
    dataset = _dataset()
    dataset["Soil_Type_9"] = ["sandig" if value else "lehmig" for value in dataset["Soil_Type_9"]]
    dataset.loc[dataset.index[5], "Soil_Type_9"] = "tonig"

    found_categorical_values = cleaning.find_categorical_values(dataset, _schema())

    assert set(found_categorical_values) == {"Soil_Type_9"}
    assert found_categorical_values["Soil_Type_9"]["categories"] == ["lehmig", "sandig", "tonig"]
    # Zahlen- und Binärspalten sind keine Kategorien
    assert "Elevation" not in found_categorical_values


def test_repair_categorical_values():
    """repair_categorical_values macht One-Hot-Spalten; im Test kommen die Kategorien aus train_clean."""
    dataset = _dataset()
    dataset["Soil_Type_9"] = ["sandig" if value else "lehmig" for value in dataset["Soil_Type_9"]]
    cleaned_train = cleaning.repair_categorical_values(dataset, cleaning.find_categorical_values(dataset, _schema()))

    assert "Soil_Type_9" not in cleaned_train.columns
    assert cleaned_train["Soil_Type_9_lehmig"].dtype == float
    # jede Zeile gehört zu genau einer Kategorie
    assert cleaned_train["Soil_Type_9_lehmig"].sum() + cleaned_train["Soil_Type_9_sandig"].sum() == len(dataset)

    # Test mit einer Kategorie, die es in train nicht gab: gleiche Spalten wie train_clean, unbekannt wird 0
    test = _dataset()
    test["Soil_Type_9"] = ["tonig" if value else "sandig" for value in test["Soil_Type_9"]]
    number_of_sandig_rows = (test["Soil_Type_9"] == "sandig").sum()
    cleaned_test = cleaning.repair_categorical_values(test, cleaning.find_categorical_values(test, _schema()),
                                                      train_clean=cleaned_train)
    assert "Soil_Type_9_tonig" not in cleaned_test.columns
    assert cleaned_test["Soil_Type_9_lehmig"].sum() == 0
    assert cleaned_test["Soil_Type_9_sandig"].sum() == number_of_sandig_rows


def test_find_discordant_values():
    """find_discordant_values findet einzelne unmögliche Werte, aber keine häufigen Platzhalter."""
    dataset = _dataset()
    dataset.loc[dataset.index[3], "Hillshade_3pm"] = 99999.0
    dataset.loc[dataset.index[7], "Hillshade_3pm"] = 99999.0

    found_discordant_values = cleaning.find_discordant_values(dataset, _schema())

    assert found_discordant_values["Hillshade_3pm"]["rows"] == [3, 7]
    assert found_discordant_values["Hillshade_3pm"]["upper"] < 99999.0
    # -999 kommt in Elevation 30-mal vor: Platzhalter, kein Einzelfall -> nicht gemeldet
    assert "Elevation" not in found_discordant_values


def test_find_discordant_values_ignores_large_group():
    """Viele verschiedene Extremwerte sind eine eigene Gruppe, keine Einzelfälle."""
    dataset = _dataset()
    dataset.loc[dataset.index[:20], "Hillshade_3pm"] = [100000.0 + number for number in range(20)]   # 10 %

    assert "Hillshade_3pm" not in cleaning.find_discordant_values(dataset, _schema())


def test_repair_discordant_values():
    """repair_discordant_values kappt nur den unmöglichen Wert, die Zeile bleibt erhalten."""
    dataset = _dataset()
    dataset.loc[dataset.index[3], "Hillshade_3pm"] = 99999.0
    found_discordant_values = cleaning.find_discordant_values(dataset, _schema())

    cleaned_dataset = cleaning.repair_discordant_values(dataset, found_discordant_values)

    assert len(cleaned_dataset) == len(dataset)
    assert cleaned_dataset["Hillshade_3pm"].iloc[3] == found_discordant_values["Hillshade_3pm"]["upper"]
    # alle anderen Werte bleiben unverändert
    assert cleaned_dataset["Hillshade_3pm"].drop(index=cleaned_dataset.index[3]).equals(
        dataset["Hillshade_3pm"].drop(index=dataset.index[3]))


def test_repair_scaling():
    """repair_scaling standardisiert mit den Kennzahlen aus train_clean (Issue 22)."""
    dataset = _dataset()
    scaled_dataset = cleaning.repair_scaling(dataset, _schema())

    assert abs(scaled_dataset["Hillshade_3pm"].mean()) < 1e-9
    assert abs(scaled_dataset["Hillshade_3pm"].std() - 1) < 1e-9
    # Test: die Kennzahlen kommen aus train_clean, nicht aus dem Test selbst
    test = dataset.copy()
    test["Hillshade_3pm"] = test["Hillshade_3pm"] * 100
    scaled_test = cleaning.repair_scaling(test, _schema(), train_clean=dataset)
    assert scaled_test["Hillshade_3pm"].median() > 10


def test_compare_datasets():
    """compare_datasets meldet die Spalten mit Unterschied, ohne etwas zu verändern (Issue 24)."""
    train = _dataset()
    test = _dataset()
    test["Wilderness_Area_3"] = 0
    test.loc[test.index[:100], "Wilderness_Area_3"] = 1   # 50 % statt 10 %
    test["Elevation"] = train["Elevation"] * 2

    comparison = cleaning.compare_datasets(train, test, _schema())

    assert comparison["Wilderness_Area_3"]["difference"] is True
    assert comparison["Elevation"]["difference"] is True
    assert comparison["Hillshade_3pm"]["difference"] is False
    assert comparison["Wilderness_Area_3"]["test"]["ones"] == 0.5
    # ohne Testdaten gibt es nichts zu vergleichen
    assert cleaning.compare_datasets(train, None, _schema()) == {}


def test_clean_handles_categorical_column():
    """clean() one-hot-kodiert Textspalten, bevor die Prüfungen rechnen (Issue 21)."""
    dataset = _dataset()
    dataset["Wilderness_Area_3"] = ["wald" if value else "offen" for value in dataset["Wilderness_Area_3"]]

    cleaned_dataset = cleaning.clean(dataset, _schema(), skip=["wrong labels", "other"])

    assert "Wilderness_Area_3" not in cleaned_dataset.columns
    assert {"Wilderness_Area_3_wald", "Wilderness_Area_3_offen"}.issubset(cleaned_dataset.columns)


def _clean_train_and_test(train_values, test_values, column="Wilderness_Area_3"):
    """Setzt in train und test die Werte einer Spalte und lässt beide durch clean() laufen."""
    train, test = _dataset(), _dataset().drop(columns=["Cover_Type"])
    train[column], test[column] = train_values, test_values
    skip = ["wrong labels", "other"]
    train_clean = cleaning.clean(train, _schema(), test=test, skip=skip)
    return train_clean, cleaning.clean(test, _schema(), train_clean=train_clean, skip=skip)


def test_clean_text_columns_same_columns_in_train_and_test():
    """Train und Test haben nach clean() dieselben, rein numerischen Spalten, egal welche Kategorien vorkommen."""
    both = ["wald", "offen"] * 100
    cases = {"gleiche Kategorien": (both, both),
             "Test nur eine Kategorie": (both, "wald"),
             "Test leer": (both, np.nan),
             "Test freier Text": (both, ["Text {}".format(number) for number in range(200)]),
             "Train nur eine Kategorie": ("wald", both),
             "Train freier Text": (["Text {}".format(number) for number in range(200)], both),
             "Train Zahl, Test Text": ([0, 1] * 100, both),
             "Train Zahl, Test Zahl als Text": ([0, 1] * 100, ["0", "1"] * 100)}
    for name, (train_values, test_values) in cases.items():
        train_clean, test_clean = _clean_train_and_test(train_values, test_values)
        assert set(train_clean.columns) - {"Cover_Type"} == set(test_clean.columns), name
        assert all(test_clean[column].dtype.kind in "ifb" for column in test_clean.columns), name
        assert len(test_clean) == 200 and not test_clean.isna().any().any(), name


def test_repair_categorical_values_with_similar_names():
    """Eine Spalte, deren Name mit dem Namen einer anderen beginnt, bekommt nicht deren Kategorien."""
    schema = {"target": "y", "id": "row_id", "columns": {"Soil": "binary", "Soil_Type": "binary"}}
    train = pd.DataFrame({"Soil": ["a", "b"] * 5, "Soil_Type": ["c", "d"] * 5})
    train_clean = cleaning.repair_categorical_values(train, cleaning.find_categorical_values(train, schema))
    test_clean = cleaning.repair_categorical_values(train, cleaning.find_categorical_values(train, schema),
                                                    train_clean=train_clean)

    assert set(train_clean.columns) == {"Soil_a", "Soil_b", "Soil_Type_c", "Soil_Type_d"}
    assert test_clean[train_clean.columns].equals(train_clean)


def test_real_dataset():
    """Die Funktionen laufen auf den echten Projektdaten (Issues 5, 8, 10, 13, 16, 21, 24)."""
    data_directory = REPO / "docs" / "team_01"
    with open(data_directory / "schema.json", encoding="utf-8") as schema_file:
        schema = json.load(schema_file)
    train = pd.read_csv(data_directory / "train.csv")
    test = pd.read_csv(data_directory / "test.csv")

    found_missing_values = cleaning.find_missing_values(train, schema)
    assert found_missing_values["Hillshade_3pm"]["placeholders"] == [-999.0]
    cleaned_train = cleaning.repair_missing_values(train, found_missing_values, schema)
    assert not cleaned_train.drop(columns=[schema["target"]]).isna().any().any()

    found_differences = cleaning.find_distributional_differences(train, test, schema)
    assert "Wilderness_Area_3" in found_differences["binary"]
    repaired_train = cleaning.repair_distributional_differences(cleaned_train, found_differences, schema)
    assert len(repaired_train) >= len(cleaned_train)

    # die neuen Schritte (Issues 21, 24) ändern auf den echten Daten nichts
    assert cleaning.find_categorical_values(train, schema) == {}
    assert len(cleaning.compare_datasets(train, test, schema)) > 0


if __name__ == "__main__":
    test_functions = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test_function in test_functions:
        test_function()
        print("passed: {}".format(test_function.__name__))
    print("\n{} tests passed".format(len(test_functions)))
