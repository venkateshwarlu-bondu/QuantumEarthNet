# QuantumEarthNet (Functional Codebase)

This repository contains a complete functional reference implementation for the planned pipeline:

- Milestone A: ERA5 + OISST preprocessing (regrid, daily aggregation, normalization, Zarr caching)
- Milestone A (CMIP6): CMIP6 preprocessing to aligned Zarr
- Milestone B: Patch tokenization + sliding windows + PyTorch Dataset
- Milestone C: Classical baseline (Temporal Token Encoder + Direct Multi-Horizon Decoder)
- Milestone D: Graph Teleconnection Module (GAT) + NoGraph ablation switch
- Milestone E: Quantum-Assisted Latent Refinement (QLR) using PennyLane + NoQLR ablation switch
- Milestone F: Multi-scale iterative rollout workflow (short/medium/long) + fusion
- Milestone G: Physics smoothness + regime consistency regularization losses
- Milestone H: Transfer evaluation (ERA5 -> CMIP6) + ablation runner

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

> ERA5 download requires CDS credentials and ~/.cdsapirc.

## Data layout

Place raw files under:

- `data/raw/era5/` (downloaded by script)
- `data/raw/oisst/` (daily .nc files)
- `data/raw/cmip6/` (tas/uas/vas/pr/tos .nc files)

## Milestone A (ERA5/OISST)

```bash
python scripts/download_era5.py
python scripts/download_oisst.py   # placeholder check
python scripts/preprocess_all.py
```

Outputs:
- `data/interim/era5_1deg_daily.zarr`
- `data/interim/oisst_1deg_daily.zarr`
- `data/interim/qen_merged_1deg_daily.zarr`

## Milestone A (CMIP6)

```bash
python scripts/preprocess_cmip6.py
```

Output:
- `data/interim/cmip6_1deg_daily.zarr`

## Milestone B sanity check

```bash
python scripts/make_splits_and_test_loader.py
```

## Milestone C/D/E training

Classical baseline:
```bash
python scripts/train_baseline.py
```

Graph (teleconnection) model:
```bash
python scripts/train_classical_graph.py
```

Hybrid (Graph + QLR):
```bash
python scripts/train_hybrid_qen.py
```

## Milestone F rollout demo

```bash
python scripts/run_rollout_demo.py
```

## Milestone G/H (regularization + ablations + transfer)

```bash
python scripts/make_cmip6_ref_stats.py
python scripts/run_ablations.py
python scripts/evaluate_transfer.py
```

## Notes
- QLR training runs on CPU by default due to quantum simulation cost.
- Patch size is fixed at `p=10` for the default `180×360` grid.
