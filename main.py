"""
main.py — Run all assignment tasks in order.

Usage:
    python main.py

Prerequisites (install once):
    pip install mne torch scikit-learn matplotlib seaborn numpy pandas
"""

import subprocess
import sys

tasks = [
    ("Task 1 — EEG Preprocessing",          "task1_preprocessing.py"),
    ("Task 2 — LSTM Model",                  "task2_lstm.py"),
    ("Task 3 — Transformer Model",           "task3_transformer.py"),
    ("Tasks 4/5/6 — Evaluation + Simulation + Explainability", "task4_5_6_combined.py"),
]

for title, script in tasks:
    print(f"\n{'='*60}")
    print(f"  Running: {title}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable, script], check=False)
    if result.returncode != 0:
        print(f"\n[ERROR] {script} failed. Fix the error above, then re-run.\n")
        break

print("\nAll tasks complete!")