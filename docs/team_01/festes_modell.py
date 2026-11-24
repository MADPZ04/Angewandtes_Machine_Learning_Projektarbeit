"""
Thema 1 - Das festgelegte Modell. NICHT VERÄNDERN: genau so wird bewertet.

Fünf LightGBM-Modelle mit Zufallsstichproben (Zeilen und Spalten je 80 %),
Seeds 0 bis 4; ihre Wahrscheinlichkeiten werden gemittelt. Deterministisch mit
4 Threads, damit dieselben Daten immer dieselbe Bewertung ergeben. Ein einzelnes Modell
reagiert auf kleine Änderungen der Daten sprunghaft; das Mittel ist stabiler,
damit eure Verbesserungen messbar sind und nicht im Zufall untergehen.

Verwendung zum Ausprobieren eurer Pipeline (z. B. mit einem Validierungs-Split):

    from festes_modell import macro_f1
    print(macro_f1(train_clean, val_clean, y_val, schema))
"""
import numpy as np

SEEDS = (0, 1, 2, 3, 4)


def features(train_clean, schema):
    """Alle Spalten außer Ziel und ID; sie müssen numerisch sein."""
    return [c for c in train_clean.columns if c not in (schema["target"], schema["id"])]


def fit_predict(train_clean, test_clean, schema):
    import lightgbm as lgb
    feats = features(train_clean, schema)
    proba, classes = 0, None
    for s in SEEDS:
        m = lgb.LGBMClassifier(random_state=s, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, verbose=-1,
                               deterministic=True, force_row_wise=True, n_jobs=4)
        m.fit(train_clean[feats], train_clean[schema["target"]])
        proba = proba + m.predict_proba(test_clean[feats])
        classes = m.classes_
    return classes[np.argmax(proba, axis=1)]


def macro_f1(train_clean, test_clean, y_test, schema):
    from sklearn.metrics import f1_score
    return float(f1_score(y_test, fit_predict(train_clean, test_clean, schema), average="macro"))
