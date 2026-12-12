#!/usr/bin/env bash
# Reproduce the whole project in order (run from the project root, with the environment activated).
# Finished CV folds are skipped, so the script can be re-run after an interruption.
# PL: Odtwarza cały projekt po kolei (uruchamiać z głównego folderu projektu, z aktywnym środowiskiem).
# PL: Gotowe foldy są pomijane, więc po przerwaniu wystarczy uruchomić skrypt ponownie.
set -euo pipefail

run_nb () {
  # Execute a notebook in place (outputs and figures are saved).
  # PL: Wykonuje notebook w miejscu (zapisuje wyniki i wykresy).
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/$1"
}

# Stage 1–2: EDA, test split and folds, baselines (E1–E3)
run_nb 01_eda.ipynb
run_nb 02_validation_baselines.ipynb

# Input caches (2.5D planes and 3D crops)
python scripts/build_cache.py
python scripts/build_cache.py --mode 3d

# E4 – field of view
for crop in 32 48 64 96; do
  python scripts/train.py --config configs/e4_2p5d_crop${crop}.yaml
done
run_nb 03_crop_size.ipynb

# E5 – 2.5D vs 3D (+ cost benchmark)
python scripts/train.py --config configs/e5_2p5d_scratch_crop32.yaml
python scripts/train.py --config configs/e5_3d_scratch_crop32.yaml
python scripts/benchmark.py configs/e4_2p5d_crop32.yaml configs/e5_2p5d_scratch_crop32.yaml configs/e5_3d_scratch_crop32.yaml
run_nb 04_representation.ipynb

# E6 – training objective
python scripts/train.py --config configs/e6_2p5d_scratch_soft_crop32.yaml
python scripts/train.py --config configs/e6_2p5d_scratch_hard_crop32.yaml
run_nb 05_objectives.ipynb

# Stage 5 – single test-set evaluation and inspection
python scripts/final_eval.py --baselines --config configs/e5_2p5d_scratch_crop32.yaml \
    configs/e6_2p5d_scratch_soft_crop32.yaml configs/e6_2p5d_scratch_hard_crop32.yaml
python scripts/final_eval.py --config configs/e5_2p5d_scratch_crop32.yaml --full
run_nb 06_test_evaluation.ipynb
run_nb 07_inspection.ipynb
echo "All stages finished."
