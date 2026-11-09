# Datengetriebene ML: Reinigungs-Pipeline für einen beschädigten Tabellendatensatz

**Team:** <Name 1>, <Name 2>, <Name 3> · **Kurs:** AML, Wintersemester 2026
**Bearbeitungszeitraum:** 17.11.2026 bis 01.01.2027
**Repository:** <Link> · **Abgabe:** clean.py, Vorhersagen, Bericht

<!-- Abstract, 4 bis 5 Sätze: Datensatz, vermutete Schadensarten, Kern der
Pipeline, wichtigstes Ablationsergebnis. -->

## Inhaltsverzeichnis

1. [Problembeschreibung](#1-problembeschreibung)
2. [Datenquelle und Datenbeschreibung](#2-datenquelle-und-datenbeschreibung)
3. [Explorative Datenanalyse](#3-explorative-datenanalyse)
4. [Datenvorverarbeitung: die Reinigungs-Pipeline](#4-datenvorverarbeitung-die-reinigungs-pipeline)
5. [Fehlerinjektion zur Validierung](#5-fehlerinjektion-zur-validierung)
6. [Modell und Pipeline-Architektur](#6-modell-und-pipeline-architektur)
7. [Trainings- und Evaluationsprotokoll](#7-trainings--und-evaluationsprotokoll)
8. [Evaluation und Ergebnisse](#8-evaluation-und-ergebnisse)
9. [Diskussion und Fazit](#9-diskussion-und-fazit)

---

## 1. Problembeschreibung

### 1.1 Problemdefinition

<!-- Multi-Class-Klassifikation mit 7 Klassen auf Covertype. Der Punkt: Das
Modell ist vorgegeben, die einzige Stellschraube sind die Daten. -->

### 1.2 Relevanz und Anwendungskontext

<!-- Warum ist automatische Datenreinigung ohne Referenzdaten praxisrelevant?
Kurzer Bezug auf Data-Centric AI. -->

### 1.3 Zielsetzung

<!-- Konkret und messbar: clean(df, schema) -> df, das auf der eigenen
Test-Datei und auf einer unbekannten Variante mit denselben Fehlerarten
funktioniert. Formuliere das Ziel über Macro-F1 nach Reinigung, nicht über
den Score des Modells. -->

### 1.4 Forschungsfragen

<!-- Die drei Fragen aus der Aufgabenstellung, in eigenen Worten:
1. Welche Schäden enthält der Datensatz und wie weist die Pipeline sie
   ohne Referenzdaten nach?
2. Wie viel bringt jede einzelne Reparatur, einzeln und kumuliert?
3. Wie zuverlässig ist die Erkennung, gemessen mit selbst eingebauten
   Fehlern (Precision/Recall pro Fehlerart)? -->

### 1.5 Erwartete Herausforderungen

<!-- z.B. Fehlerarten, die sich nur über Verteilungsannahmen erkennen lassen;
Gefahr des Overfits auf die eigene Variante; Laufzeitbudget von 10 Minuten
auf einer CPU; Verbot fester Spaltennamen und Zeilenindizes. -->

## 2. Datenquelle und Datenbeschreibung

| Merkmal | Wert |
|---|---|
| Datensatz | Covertype (UCI), teamspezifisch modifizierte Variante |
| Quelle | ILIAS-Verteilung, Schema in `schema.json` |
| Lizenz | <eintragen> |
| Datenpunkte | 581.012 (Originaldatensatz) |
| Features | 54 (10 numerisch, 44 binär) |
| Klassen | 7 Waldflächentypen |
| Labels | Train-Datei gelabelt, Test-Datei ungelabelt |

### 2.1 Wichtigste Features

| Feature | Typ | Wertebereich | Bedeutung |
|---|---|---|---|
| Elevation | numerisch | | Höhe über NN |
| Aspect | numerisch | 0–360 | Hangrichtung |
| Slope | numerisch | | Hangneigung |
| Horizontal_Distance_To_Hydrology | numerisch | | Distanz zu Gewässern |
| <weitere> | | | |

### 2.2 Klassenverteilung

<!-- Verteilung der 7 Klassen in der eigenen Train-Datei. Stark unbalanciert,
deshalb Macro-F1 als Metrik. Tabelle mit absoluten und relativen Häufigkeiten. -->

## 3. Explorative Datenanalyse

Der Fokus liegt hier auf der Frage, welche Schäden überhaupt sichtbar sind.

### 3.1 Grundstatistik und Datentypen

<!-- describe(), dtypes, Abgleich mit schema.json. Gibt es Spalten, die im
Schema anders typisiert sind als in den Daten? -->

### 3.2 Auffälligkeiten in den Features

<!-- Histogramme und Boxplots der numerischen Features. Werte außerhalb
physikalisch plausibler Bereiche, Sentinel-Werte wie -9999, Ausreißercluster. -->

### 3.3 Fehlende Werte und Duplikate

<!-- Anteil NaN pro Spalte, exakte Duplikate, Near-Duplicates über
Feature-Hashing. -->

### 3.4 Verteilungsunterschiede zwischen Train und Test

<!-- Der zentrale Punkt bei ungelabelten Testdaten: Vergleich der
Feature-Verteilungen über KS-Test, PSI oder einfache Quantilsvergleiche pro
Spalte. Welche Spalten driften, und was bedeutet das für die Pipeline? -->

### 3.5 Verdacht auf Label-Fehler

<!-- Konsistenzchecks: gibt es identische Feature-Kombinationen mit
unterschiedlichen Labels? Wie viele? Welche Klassen sind betroffen? -->

### 3.6 Class Imbalance

<!-- Verhältnis größte zu kleinste Klasse, Auswirkung auf Macro-F1 und auf
die Frage, ob Fehler in kleinen Klassen stärker durchschlagen. -->

## 4. Datenvorverarbeitung: die Reinigungs-Pipeline

Kern des Berichts. Eine Unterkapitel-Struktur pro Schadensart, die die
Pipeline tatsächlich findet.

### 4.1 Aufbau von `clean.py`

```python
def clean(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Repair a corrupted tabular dataset without access to reference data.

    Only uses df and schema, no external files, no network.
    """
```

<!-- Hier die Architektur der Pipeline: Reihenfolge der Schritte, warum
genau diese Reihenfolge, wie Entscheidungen datengetrieben statt über feste
Spaltennamen getroffen werden. Schema-getrieben heißt: Rollen der Spalten
kommen aus schema.json, nicht aus Strings im Code. -->

### 4.2 Schadensart A: <z. B. implausible numerische Werte>

- **Nachweis ohne Referenzdaten:** <Methode, z. B. IQR plus Domain-Grenzen
  aus dem Schema>
- **Reparatur:** <Imputation, Clipping, Zeilenentfernung>
- **Wie viele Zeilen betroffen:** <n>

### 4.3 Schadensart B: <z. B. Duplikate>

- **Nachweis ohne Referenzdaten:** <...>
- **Reparatur:** <...>
- **Wie viele Zeilen betroffen:** <n>

### 4.4 Schadensart C: <z. B. Label-Rauschen>

- **Nachweis ohne Referenzdaten:** <z. B. Cross-Validated Confident Learning,
  Modellensemble, Nachbarschaftsmehrheit>
- **Reparatur:** <...>
- **Wie viele Zeilen betroffen:** <n>

### 4.5 Schadensart D: <z. B. Verteilungsunterschied Train/Test>

- **Nachweis ohne Referenzdaten:** <...>
- **Reparatur:** <...>
- **Wie viele Zeilen betroffen:** <n>

### 4.6 Schadensart E: <z. B. Leakage>

- **Nachweis ohne Referenzdaten:** <z. B. auffällig prädiktive einzelne
  Spalte, die in Testdaten anders verteilt ist>
- **Reparatur:** <...>

### 4.7 Laufzeit und Robustheit

<!-- Laufzeit auf einer CPU, Messung mit Zeitmessung im Skript. Tests mit
leeren Zellen, konstanten Spalten, anderer Zeilenzahl. Was passiert bei einer
Variante mit anderen Fehlerraten? -->

## 5. Fehlerinjektion zur Validierung

Statt Data Augmentation: kontrolliertes Einbringen bekannter Fehler, um die
Erkennung zu messen.

### 5.1 Injektionsplan

| Fehlerart | Injektionsmechanismus | Rate | Anzahl Seeds |
|---|---|---|---|
| <Art A> | <z. B. 5 % der Werte auf NaN setzen> | | 3 |
| <Art B> | | | |

### 5.2 Detection-Metriken

<!-- Definition von Precision und Recall pro Fehlerart: eine Zeile gilt als
erkannt, wenn die Pipeline sie als verdächtig markiert. Detektion und
Reparatur getrennt bewerten, sonst ist nicht unterscheidbar, ob ein Fehler
übersehen oder falsch repariert wurde. -->

### 5.3 Ergebnisse der Detektion

| Fehlerart | Precision | Recall | F1 | Übersehen | Falsch positiv |
|---|---|---|---|---|---|
| | | | | | |

### 5.4 Grenzen der Selbstvalidierung

<!-- Kurz: Injektionen, die man selbst entwirft, sind leichter zu finden als
fremde. Wo könnte die Pipeline auf der geheimen Variante scheitern? -->

## 6. Modell und Pipeline-Architektur

### 6.1 Das feste Modell

<!-- LightGBM mit Default-Parametern, vorgegebener Seed. Bewusst keine
Optimierung, um zu zeigen, dass der Effekt aus den Daten kommt. -->

### 6.2 Abgrenzung: Was darf variiert werden

<!-- Explizit: nur die Daten. Reihenfolge und Parameter der Pipeline sind die
einzigen Freiheitsgrade. -->

## 7. Trainings- und Evaluationsprotokoll

### 7.1 Datenaufteilung

<!-- Split der eigenen gelabelten Daten in Train und interne Validierung,
feste Seeds, stratifiziert. -->

### 7.2 Training

<!-- LightGBM-Defaults, ein Seed vorgegeben, für die Ablation 3 Seeds.
Keine Hyperparametertuning, das ist eine Vorgabe, keine Nachlässigkeit. -->

### 7.3 Ablationsprotokoll

<!-- Genau festhalten: Baseline = Rohdaten ohne Reinigung. Dann jede
Maßnahme einzeln, dann kumuliert in fester Reihenfolge. Gleiche Seeds in
allen Läufen, um Streuung nicht mit Konfigurationsunterschieden zu
verwechseln. -->

### 7.4 Reproduzierbarkeit

<!-- Ein Skript oder Notebook erzeugt alle Tabellen und Abbildungen.
Feste Seeds, requirements.txt, Laufzeit, Hardware. -->

## 8. Evaluation und Ergebnisse

### 8.1 Metriken

<!-- Macro-F1 als Hauptmetrik, Begründung über die Klassenimbalance. Warum
nicht Accuracy. Ergänzend per-Class-F1. -->

### 8.2 Baseline ohne Reinigung

<!-- Macro-F1 der Rohdaten, über 3 Seeds: Mittelwert und Streuung. -->

### 8.3 Ablationstabelle

| Konfiguration | Macro-F1 (Mittel) | Std | Delta zur Baseline |
|---|---|---|---|
| Rohdaten (Baseline) | | | |
| nur Maßnahme A | | | |
| nur Maßnahme B | | | |
| nur Maßnahme C | | | |
| nur Maßnahme D | | | |
| kumuliert A→B | | | |
| kumuliert A→B→C | | | |
| kumuliert, alle Maßnahmen | | | |

### 8.4 Analyse des besten Modells

<!-- Confusion Matrix, per-Class-F1, welche Klassen profitieren am stärksten
und warum. -->

### 8.5 Fehleranalyse

<!-- Konkrete Fehlklassifikationen: Liegen sie an verbleibenden Datenfehlern,
an Klassen, die im Featureraum überlappen, oder an Randfällen? Beispiele
zeigen. -->

### 8.6 Vorhersagen für die eigene Test-Datei

<!-- Format der abgegebenen predictions, Klassenverteilung im Vergleich zur
Train-Verteilung. -->

## 9. Diskussion und Fazit

### 9.1 Beantwortung der Forschungsfragen

<!-- Zurück zu 1.4, jede Frage mit Zahlen beantworten. -->

### 9.2 Welche Schäden am meisten gekostet haben

<!-- Kernaussage des Berichts. Rangfolge der Schäden nach F1-Verlust, mit
Begründung, warum gerade diese so teuer waren. -->

### 9.3 Kritische Reflexion

<!-- Was lief gut, was nicht. Wo war die Pipeline auf die eigene Variante
zugeschnitten? Welche Heuristik ist fragil? -->

### 9.4 Limitationen

<!-- Annahmen über Fehlerarten, Übertragbarkeit auf die geheime Variante,
Grenzen der Detektion ohne Referenzdaten. -->

### 9.5 Ausblick

<!-- Sinnvolle nächste Schritte. -->

---

## Anhang

### A. Projektstruktur

```
.
├── README.md
├── CONTRIBUTIONS.md
├── AI_USAGE.md
├── requirements.txt
├── clean.py
├── schema.json
├── data/
├── src/
└── notebooks/
```

### B. Aufruf

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

### C. Eingesetzte KI-Werkzeuge

<!-- Verweis auf AI_USAGE.md, hier nur ein bis zwei Sätze. -->