# Rollen im Projekt

**Lennart Heine**: Entwickler, verantwortlich für die Umsetzung der User Stories/Issues\
**Oliver Mann**: Entwickler, verantwortlich für die Umsetzung der User Stories/Issues\
**Mergim Ademaj**: SW-Architekt, verantwortlich für Code-Reviews, Struktur und Planung

# Beiträge

**Lennart Heine**
- Original-Covertype-Datensatz als Referenz, inklusive Import-Skript (#23)
- Verteilungsunterschiede zwischen Train und Test: Erkennung und Oversampling (#28)
- Falsche Datentypen: Erkennung und Reparatur (#30)
- Ausreißer (discordant values), kategorische Textspalten, Skalierung und Vergleich von Train und Test (#31)
- Tests (`tests/test_clean.py`) und Testreport (#30, #31)
- Dokumentation: Zusammenfassung der Projektanforderungen (#15), Themenbeschreibung (#23), README mit Projektstruktur und Anleitung zur Ausführung (#30, #32)
- Issues zu weiteren Fehlerarten und zur `requirements.txt` (#16, #17, #18, #21, #22, #24)

**Oliver Mann**
- Team-Datensatz, Schema und festes Modell ins Repository aufgenommen (#25)
- Falsche Labels: widersprüchliche Duplikate und modellbasierte Prüfung (#26), strenge Variante (#29)
- Fehlende Labels und Leakage: Erkennung und Reparatur (#26)
- Zweite Platzhalter-Regel für fehlende Werte (#29)
- `evaluation.py`: eingebaute Fehler, Precision und Recall pro Fehlerart über 3 Seeds, `results/` (#29)
- Erweiterung der Ablation auf 3 Seeds mit Mittelwert und Standardabweichung (#34)
- `plots.py`: alle Abbildungen des Berichts in `results/figures/` (#34)

**Mergim Ademaj**
- Projektaufbau, Paketstruktur und Schnittstelle von `clean()` mit getrennter Behandlung von Train und Test und Skip-Liste
- Einheitenfehler Erkennung und Reparatur
- Fehlende Werte (Platzhalter) Erkennung und Reparatur 
- Duplikate: Erkennung und Reparatur
- `run_pipeline.py`: Validierungssplit, Ablation und Export der `predictions.csv`
- Korrelationsanalyse in `plots.py`: Zusammenhang der Features mit der Zielvariable und untereinander
- Interne Funktionen in `plots.py` und `evaluation.py` nach den Coding Guidelines benannt (`_` am Anfang)
- Optionaler Parameter `quiet` in `clean()`: unterdrückt die Ausgaben bis auf Start und Ende
- `predictions.csv` zusätzlich in `results/`
- `run_all.py`: führt Tests, Pipeline, Bewertung und Abbildungen nacheinander aus
- `requirements.txt`, README und Coding Guidelines
- Zusammenführung aller Module in eine einzige `clean.py`
- Planung: erste Issues
- Code-Reviews (#15, #19, #23, #26, #29, #30, #31, #32, #34) und Merge der Pull Requests
- Behebung der im Review gefundenen Fehler direkt auf `main` (nach #29, #30, #31 und #32)

Die Nummern beziehen sich auf Pull Requests und Issues auf GitHub. Die Nutzung von KI-Werkzeugen ist in [AI_USAGE.md](AI_USAGE.md) dokumentiert.
