# Thema 1: Data-Centric ML – Rette den kaputten Datensatz

## Kurzbeschreibung

Jedes Team bekommt eine eigene, gezielt beschädigte Version eines Tabellendatensatzes.
Aufgabe ist eine Reinigungs-Pipeline, die solche Schäden automatisch findet und behebt.
Das Modell ist fest verdrahtet. Alles, was zählt, passiert an den Daten.

## Daten

| Punkt | Details |
|---|---|
| Basis | Covertype (UCI) |
| Umfang | 581.012 Waldflächen, 54 Merkmale, 7 Klassen |
| Bereitstellung | über ILIAS: Train-Datei, ungelabelte Test-Datei, `schema.json` mit Spaltentypen |
| Besonderheit | Jede Team-Variante ist individuell beschädigt |
| Verdeckte Prüfung | geheime Variante mit denselben Fehlerarten, anderen Fehlerraten, evtl. anderem Basisdatensatz |

## Fragestellung

1. Welche Datenprobleme enthält der Datensatz? Beispiele: fehlerhafte Labels, fehlende Werte,
   Duplikate, Leakage, Verteilungsunterschiede zwischen Train und Test. Wie weist die Pipeline
   sie nach, ohne Referenzdaten zu haben?
2. Wie viel verbessert jede einzelne Reparatur die Testleistung? Darstellung als Ablation:
   jede Maßnahme einzeln und kumuliert.
3. Wie zuverlässig sind die Erkennungsmethoden? Validierung durch selbst eingebaute, bekannte
   Fehler. Bericht von Precision und Recall pro Fehlerart.

## Verbindliche Vorgaben

- **Modell ist fix:** LightGBM mit Default-Parametern, Seed vorgegeben.
  Verbessert werden darf ausschließlich an den Daten.
- **Schnittstelle:** Funktion `clean(df, schema) -> df` in `clean.py`
- **Laufzeitumgebung:** läuft ohne Internet und ohne externe Daten,
  maximal 10 Minuten auf einer CPU
- **Verboten:** fest eingetragene Spaltennamen oder Zeilenindizes

## Bewertung

- Der Dozent wendet `clean()` auf die geheime Variante an, trainiert das feste Modell
  und misst Macro-F1 auf den sauberen Labels.
- Zusätzlich sind Vorhersagen für die eigene Test-Datei abzugeben.
- Im Bericht erscheinen nur Fehler, die die eigene Pipeline auch selbst findet.

## Ergebnis / Abgabe

- `clean.py` mit `clean(df, schema)`
- Liste der gefundenen Schäden mit Nachweis
- Validierung der Erkennung anhand selbst eingebauter Fehler
- Ablationstabelle (einzeln und kumuliert)
- Kurze Diskussion: welche Schäden haben am meisten gekostet?

## Empfohlene Struktur des Berichts

1. Datensatz und vermutete Schadensbilder
2. Nachweismethoden ohne Referenzdaten
3. Aufbau der Pipeline in `clean.py`
4. Fehlerinjektion und Messung von Precision/Recall pro Fehlerart
5. Ablationstabelle
6. Diskussion und Fazit

## Nebenbedingungen aus den Rahmenbedingungen

- Zeitraum: 17.11.2026 bis 01.01.2027
- Teams zu zweit oder zu dritt
- Keine GPU nötig
- Mindestens 3 Seeds pro Konfiguration, Mittelwert und Streuung berichten
- Negative Ergebnisse sind erlaubt und willkommen
- Pflichtdateien: `README.md`, `CONTRIBUTIONS.md`, `AI_USAGE.md`, `requirements.txt`
- Fremder Code ist mit Quelle zu kennzeichnen
- Ein Skript oder Notebook muss alle Tabellen und Abbildungen erzeugen