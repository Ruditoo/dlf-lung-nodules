# Pulmonary Nodule Characterization under Inter-Observer Disagreement

Individual project for **Deep Learning Fundamentals** (Lodz University of Technology, AI & ML, 2026/27).
Author: Adrian Król (264045). Instructor: mgr inż. Kacper Kubicki.

The project predicts the malignancy suspicion of pulmonary nodules from 96 mm CT cubes of LIDC-IDRI on the
**whole cohort**, including indeterminate lesions (mean rating 3) that the literature usually discards, and treats
the disagreement between radiologists as information. Every design choice (number of folds, metrics, baselines,
field of view, 2.5D vs 3D input, training objective) was made by a controlled comparison with a selection criterion
fixed before the results, on validation folds only; the held-out test set was used once. The full analysis is in the
technical report (`report/`).

## Main results

Held-out test set (384 lesions, 125 patients); MAE against the mean reader rating (primary metric), 95 %
patient-bootstrap intervals in brackets.

| Model | MAE ↓ | Spearman ↑ | AUC ↑ (binary subset) |
|---|---|---|---|
| B1 – diameter only | 0.642 [0.585, 0.697] | 0.466 | 0.892 |
| B2 – size + HU features, gradient boosting | 0.521 [0.477, 0.569] | 0.611 | 0.915 |
| B3 – naive CNN (hard labels, mean-3 lesions removed) | – | 0.587 | 0.876 |
| Soft-label CNN (vote distribution), ensemble | 0.515 [0.473, 0.563] | 0.588 | 0.884 |
| **Final model: 2.5D ResNet18 from scratch, regression, 32 mm – ensemble of 5 CV models** | **0.504 [0.459, 0.556]** | **0.598** | **0.866** |

The network clearly beats the diameter shortcut on the rating scale, is statistically indistinguishable from the
hand-crafted baseline B2 on MAE and worse on AUC; it is best on lesions below 6 mm, and the soft-label variant is best
on indeterminate lesions and gives an uncertainty that follows reader disagreement.

## Repository structure

```
configs/        one YAML file per network experiment (E4–E6)
src/            library code
  data.py         labels from reader votes, input caches, Datasets, LightningDataModule
  splits.py       patient-level test split and StratifiedGroupKFold folds
  baselines.py    baselines B0–B2
  models.py       2.5D ResNet18 and small 3D CNN (plain nn.Module)
  losses.py       regression / soft-label / hard-label objectives
  lit_module.py   LightningModule
  train.py        cross-validation runner (inner validation split, checkpoints, curves, Comet/CSV logging)
  evaluate.py     shared metrics, subgroups, calibration and patient bootstrap from prediction CSVs
  final_eval.py   single test-set evaluation (ensemble, retraining on all development data, baselines)
  inspection.py   Grad-CAM, embeddings, k-NN probes
scripts/        command-line entry points (build_cache, train, benchmark, final_eval, run_all.sh)
notebooks/      01_eda … 07_inspection – analysis and figures, one notebook per stage
colab/          optional Google Colab setup notebook
data/splits/    the official test split and CV folds (the data itself is not in the repository)
results/        tables (CSV), figures (PNG), predictions of every model, learning curves
docs/data/      dataset documentation (lesions.txt, cubes.txt)
data_preprocessing/  scripts used by the course team to extract the cubes (documentation only)
report/         technical report (PDF)
```

## Setup

Tested with Python 3.14, PyTorch 2.14 (CUDA), Lightning 2.6 on an NVIDIA GTX 1650 (4 GB) in WSL 2 (Ubuntu).

```bash
git clone https://github.com/Ruditoo/dlf-lung-nodules.git
cd dlf-lung-nodules
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch build matching your CUDA version first if needed (see pytorch.org). `umap-learn` is optional:
without it notebook 07 draws only t-SNE projections.

**Data.** The LIDC-IDRI cubes are not redistributed here. Place the course dataset as

```
data/lesions.csv
data/cubes.csv
data/cubes/*.npy        (2,681 cubes, 96 x 96 x 96, int16 HU; data/*.npy is also accepted)
```

`data/splits/` is part of the repository, so the test split and the folds are identical on every machine.

**Experiment tracking (optional).** Configs have `comet: true`. With a Comet ML API key (`comet_ml.login()` locally,
or the `COMET_API_KEY` environment variable / Colab secret) runs are logged to Comet; set `comet: false` to log to
local CSV files instead. The key is never stored in the repository.

**GPU notes.** On GTX 16xx cards float16 gives NaN losses, so the code switches to float32 automatically
(`--precision` overrides it); on other GPUs mixed precision is used.

## Reproducing the results

Everything can be run in order with

```bash
bash scripts/run_all.sh
```

(about 2–3 h on a GTX 1650, most of it the 3D arm of E5). Individual steps:

| Step | Command | Output |
|---|---|---|
| 1. EDA | run `notebooks/01_eda.ipynb` | `results/stage1_*` |
| 2. Test split, folds, E1–E3 baselines | run `notebooks/02_validation_baselines.ipynb` | `data/splits/`, `results/stage2_*` |
| 3. Input caches | `python scripts/build_cache.py` and `python scripts/build_cache.py --mode 3d` | `data/cache/` |
| 4. E4 – field of view | `python scripts/train.py --config configs/e4_2p5d_crop{32,48,64,96}.yaml`, then notebook 03 | `results/stage3_*` |
| 5. E5 – 2.5D vs 3D | `python scripts/train.py --config configs/e5_2p5d_scratch_crop32.yaml` and `configs/e5_3d_scratch_crop32.yaml`; `python scripts/benchmark.py <configs>`; notebook 04 | `results/stage3_e5_*`, `results/benchmark.csv` |
| 6. E6 – objective | `python scripts/train.py --config configs/e6_2p5d_scratch_{soft,hard}_crop32.yaml`, notebook 05 | `results/stage4_*` |
| 7. Test set (once) | `python scripts/final_eval.py --baselines --config <final, soft, hard configs> --full`, notebook 06 | `results/stage5_test_*` |
| 8. Inspection | notebook 07 | `results/stage5_inspect_*` |

`scripts/train.py` trains one network per fold (with an inner, patient-level validation split for checkpointing
and early stopping), writes `results/predictions/<experiment>_fold<k>.csv` and skips folds that are already done,
so an interrupted run continues with the same command. Useful flags: `--folds 0`, `--fast_dev_run`,
`--overfit_batches 1`. All runs use seed 42.

**Google Colab (optional).** `colab/00_colab_setup.ipynb` clones the repository, unpacks a data zip from Google
Drive onto the local disk, logs in to Comet from Colab secrets and sets `DLF_OUTPUT_DIR` so that checkpoints and
results are written to Drive; training is then started with the same commands. All reported results were
produced locally.

## Data licence and acknowledgment

Code: MIT licence (`LICENSE`). Data: LIDC-IDRI, Creative Commons Attribution 3.0 Unported.
Armato III, S. G., et al. (2015). Data From LIDC-IDRI. The Cancer Imaging Archive.
https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX. We acknowledge the National Cancer Institute and the Foundation for
the National Institutes of Health, and their critical role in the creation of the free publicly available LIDC/IDRI
Database used in this study.
