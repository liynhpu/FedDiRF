# FedDiRF

Reference implementation for the paper **FedDiRF: Federated Disentangled Representation with Dual Aggregation for Domain Generalization** (submitted to *Pattern Recognition*).

This repository contains the source code of the FedDiRF framework and the compared methods on PACS, VLCS, KAT and CWRU. Datasets and training logs are not included.

## Repository layout

| Directory | Description |
|---|---|
| `algorithm_PACS/` | Training entry points for PACS (FedDiRF / FADMix-2A, FedAvg, FedAM, FedSR, FADGN, FedGMA, FedDGGA and compared methods) |
| `algorithm_VLCS/` | Training entry points for VLCS |
| `network/` | Backbone and domain-disentanglement modules (ResNet, ASME, mixture-of-experts variants) |
| `data/` | Dataset loaders (PACS, VLCS, CWRU, OfficeHome, Terra Incognita, meta-learning splits) |
| `utils/` | Federated aggregation, training/evaluation loops, metrics and loss utilities |
| `loss/` | Loss functions |
| `processDataset/` | Scripts that convert raw datasets into federated task splits |
| `run_algorithm_PACS/`, `run_algorithm_KAT/`, `run_algorithm_VLCS/` | Batch shell scripts that launch experiments |
| `analysis/` | Post-hoc analysis scripts |
| `configs/` | Default configuration |

## Environment

The code was developed with Python 3.7 and PyTorch 1.13 / CUDA 11.7.

```bash
conda env create -f environment.yml
conda activate feddirf
```

If the pinned CUDA build does not match your driver, adjust the PyTorch/CUDA versions in `environment.yml` before creating the environment. A minimal interactive setup can use the template in `envname.yml`.

## Data preparation

Datasets are not distributed with this repository because of their size.

- **PACS**: place the raw PACS images under `dataset/PACS_Data/raw_images`, then run the scripts in `processDataset/` to generate the federated task directories (`dataset/PACS/T1-S1-0/...`). `pacs_dataset.py` and `pacs_dataset_h5.py` load the generated tasks.
- **VLCS**: download from [Kaggle](https://www.kaggle.com/datasets/imraazib2/vlcs-dataset), then follow `processDataset/vlcs_preprocess_test.py`.
- **CWRU / KAT**: split with the corresponding `processDataset/cwru_preprocess*.py` and `kat_preprocess_*.py` scripts.

Each task directory contains one subfolder per client (`0`, `1`, `2`) and the target domain (`3`).

## Running an experiment

All algorithms take the same core arguments:

```
python algorithm_PACS/FADMix-2A-PACS.py \
  --task T1-S1-0 \
  --gpu 0 \
  --num_classes 7 \
  --dataroot /path/to/FedDiRF/dataset/PACS \
  --root_dir /path/to/FedDiRF/logs/FADMix-PACS
```

`--dataroot` points to the generated task data and `--root_dir` to the output directory. Paths marked `/path/to/FedDiRF/...` in the source are placeholders; replace them with your local paths. Batch scripts under `run_algorithm_*/` show the full grid used in the paper.

Main FedDiRF / FADMix-2A entry points:

- PACS: `algorithm_PACS/FADMix-2A-PACS.py`
- VLCS: `algorithm_VLCS/FADMix-2A-VLCS.py`
- Domain-aware baseline: `algorithm_PACS/FADMix-2A-PACS-DAwareBaseline.py`
- Feature export for analysis: `algorithm_PACS/FADMix-2A-PACS-ExportFeat.py`

## Notes

- The implementation is research code. Some comparison methods are re-implementations of the mechanisms described in their papers inside the FedDiRF framework, with a unified backbone and training budget for fair comparison.
- The repository intentionally excludes datasets, logs, virtual environments and Python caches; see `.gitignore`.

## Citation

If you use this code, please cite the corresponding *Pattern Recognition* paper once published.
