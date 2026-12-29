# Führt alles einmal nacheinander aus: Tests, Pipeline mit Ablation, Bewertung, Abbildungen
# Aufruf: python run_all.py (dauert etwa 5 Minuten)
# Achtung: überschreibt predictions.csv und die Dateien in results/

import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).parent

# Reihenfolge wichtig: plots.py liest die CSV-Dateien, die run_pipeline.py und evaluation.py schreiben
SCRIPTS = ["tests/test_clean.py", "run_pipeline.py", "evaluation.py", "plots.py"]


def main():
    """Startet alle Skripte nacheinander, bricht beim ersten Fehler ab und zeigt am Ende die Laufzeiten."""
    print(f"Python {sys.version.split()[0]}", flush=True)
    durations = {}
    for script in SCRIPTS:
        print(f"\n================ {script} ================\n", flush=True)
        start_time = time.perf_counter()
        # gleiches Python wie dieses Skript, damit dieselben Pakete benutzt werden
        result = subprocess.run([sys.executable, str(PROJECT_DIR / script)], cwd=PROJECT_DIR)
        durations[script] = time.perf_counter() - start_time
        if result.returncode != 0:
            print(f"\nFEHLER in {script} (Exit-Code {result.returncode}), Rest wird nicht ausgeführt")
            sys.exit(1)

    print("\n================ Alles erfolgreich ================\n")
    for script, seconds in durations.items():
        print(f"{script:<22} {seconds:7.1f} s")


if __name__ == "__main__":
    main()
