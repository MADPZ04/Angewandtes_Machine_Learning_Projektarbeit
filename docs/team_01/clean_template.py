"""
Thema 1 - Vorlage für eure Reinigungs-Pipeline (clean.py)

So wird eure Pipeline bewertet:

  1. train_clean = clean(train, schema, test=test)
     - train enthält die Zielspalte (schema["target"]) und die ID-Spalte (schema["id"]).
     - test enthält nur die Merkmale (keine Labels). Ihr dürft ihn nutzen, um
       Train und Test zu vergleichen, aber keine Test-Zeilen ins Train übernehmen.
     - Ihr dürft Zeilen entfernen, hinzufügen oder gewichten (durch Kopieren),
       Werte ändern, Labels korrigieren, Spalten entfernen oder hinzufügen.
       Zielspalte und ID-Spalte müssen erhalten bleiben.

  2. test_clean = clean(test, schema, train_clean=train_clean)
     - test enthält KEINE Zielspalte.
     - Im Test dürfen keine Zeilen entfernt, hinzugefügt oder umsortiert werden,
       Werte dürft ihr aber korrigieren.
     - Über train_clean könnt ihr Informationen aus dem Train nutzen
       (z. B. Mediane für Imputation, welche Spalten entfernt wurden).

  3. Auf train_clean wird das festgelegte Modell aus festes_modell.py trainiert
     (Mittel aus fünf LightGBM-Modellen) und auf test_clean mit Macro-F1 ausgewertet.
     Verwendet werden alle Spalten außer Ziel und ID; sie müssen numerisch sein.
     Nutzt festes_modell.macro_f1 auch selbst, um eure Schritte zu prüfen.

Bewertet wird auf einer GEHEIMEN Variante mit denselben Arten von Fehlern, aber
anderen Fehlerraten und eventuell anderen Spalten. Deshalb:
  - keine fest eingetragenen Spaltennamen, Zeilen-IDs oder Schwellwerte aus
    eurem Datensatz; nutzt schema["columns"] (Typ: "numeric" oder "binary")
  - keine externen Daten, kein Internet
  - Laufzeit maximal 10 Minuten auf einer CPU

Empfohlenes Vorgehen: in Runden arbeiten. Pro Runde eine Hypothese ("in Spalte X
stimmt etwas nicht, weil ..."), sie mit einer Abbildung oder Zahl belegen, einen
Schritt einbauen und mit einer Validierung prüfen, ob er hilft. Manche Fehler
sieht man in einer einzelnen Spalte, manche erst im Vergleich von Train und Test,
manche erst mit einem Modell.
"""
from __future__ import annotations  # damit "X | None" auch unter Python 3.9 läuft

import pandas as pd


def clean(df: pd.DataFrame, schema: dict, train_clean: pd.DataFrame | None = None,
          test: pd.DataFrame | None = None) -> pd.DataFrame:
    target = schema["target"]
    is_train = target in df.columns

    # TODO: eure Schritte, z. B.
    #   - verdächtige Spalten erkennen und entfernen
    #   - versteckte Fehlwerte erkennen und auf NaN setzen
    #   - Duplikate behandeln
    #   - Train und Test vergleichen
    #   - Label-Fehler finden und korrigieren oder entfernen
    #   - ...

    return df
