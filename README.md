# QuantumEarthNet

## A Quantum-Assisted Deep Learning Framework for Spatio-Temporal Climate and Earth System Forecasting

------------------------------------------------------------------------

## Overview

QuantumEarthNet is a hybrid classical--quantum deep learning framework
for multi-horizon spatio-temporal forecasting of Earth system variables.

The framework integrates:

-   Transformer-based spatio-temporal encoding
-   Graph attention for teleconnections
-   Variational Quantum Circuits (VQC) for latent refinement
-   Multi-scale iterative forecasting
-   Physics-aware and regime-consistency regularization
-   Cross-regime transfer evaluation (ERA5 → CMIP6)

This repository contains the complete research implementation aligned
with the associated SCI manuscript methodology.

------------------------------------------------------------------------

## Architecture Summary

### 1. Spatio-Temporal Encoder

-   Patch-based tokenization
-   Temporal Transformer
-   Optional Graph Teleconnection Block

### 2. Quantum-Assisted Latent Refinement (QLR)

-   Linear compression to qubit dimension
-   Angle encoding
-   Variational quantum circuit
-   Entanglement layers
-   Measurement and projection
-   Residual fusion

### 3. Multi-Horizon Decoder

-   Direct multi-step forecasting
-   Supports autoregressive rollout

### 4. Multi-Scale Iterative Forecasting Workflow

-   Short-term branch (daily)
-   Medium-term branch (3-day aggregation)
-   Long-term branch (7-day aggregation)
-   Fusion with stability control

------------------------------------------------------------------------

## Repository Structure

    QuantumEarthNet/

    ├── configs/
    │   └── default.yaml
    │
    ├── data/
    │   ├── raw/
    │   │   ├── era5/
    │   │   ├── oisst/
    │   │   └── cmip6/
    │   └── interim/
    │
    ├── runs/
    │   ├── ablations/
    │   └── qen_hybrid_best.pt
    │
    ├── scripts/
    │   ├── preprocess_all.py
    │   ├── preprocess_cmip6.py
    │   ├── make_cmip6_ref_stats.py
    │   ├── train_hybrid_qen.py
    │   ├── run_rollout_demo.py
    │   ├── run_ablations.py
    │   └── evaluate_transfer.py
    │
    ├── src/
    │   ├── datasets/
    │   ├── models/
    │   ├── preprocessing/
    │   ├── training/
    │   ├── losses/
    │   └── evaluation/
    │
    ├── requirements.txt
    └── README.md

------------------------------------------------------------------------

## Datasets

This project uses public climate datasets:

-   ERA5 Reanalysis (1° × 1°)
-   NOAA OISST (1° × 1°)
-   CMIP6 Projections (regridded to 1°)

Required variables: - t2m (near-surface temperature) - u10 (zonal
wind) - v10 (meridional wind) - tp (precipitation) - sst (sea surface
temperature)

------------------------------------------------------------------------

## Installation

### Create environment

conda create -n qen python=3.10\
conda activate qen

### Install dependencies

pip install -r requirements.txt

Main dependencies include: - PyTorch - xarray - zarr - numpy - scipy -
PennyLane

------------------------------------------------------------------------

## Workflow Execution

1.  Preprocess ERA5 + OISST\
    python scripts/preprocess_all.py

2.  Preprocess CMIP6\
    python scripts/preprocess_cmip6.py

3.  Compute CMIP6 Reference Statistics\
    python scripts/make_cmip6_ref_stats.py

4.  Train Hybrid Model\
    python scripts/train_hybrid_qen.py

5.  Run Multi-Scale Forecast Demo\
    python scripts/run_rollout_demo.py

6.  Run Ablation Studies\
    python scripts/run_ablations.py

7.  Cross-Regime Transfer Evaluation\
    python scripts/evaluate_transfer.py

------------------------------------------------------------------------

## Evaluation Metrics

-   RMSE
-   MAE
-   Anomaly Correlation Coefficient (ACC)
-   Transfer degradation Δ_transfer(h)

------------------------------------------------------------------------

## Quantum Module Details

-   Qubits: 8 (default)
-   Circuit depth: 3
-   Encoding: Angle encoding
-   Entanglement: Ring CNOT
-   Gradient method: Parameter-shift rule
-   Backend: PennyLane lightning.qubit

------------------------------------------------------------------------

## Reproducibility Notes

-   Default batch size: 1
-   CPU recommended for hybrid prototype
-   Random seeds configurable
-   Deterministic splits via config

------------------------------------------------------------------------

## License

MIT License (recommended for research code)

------------------------------------------------------------------------

## Citation

If you use this code in your research, please cite:

QuantumEarthNet: A Quantum-Assisted Deep Learning Model for
Spatio-Temporal Climate and Earth System Forecasting.

------------------------------------------------------------------------

## Contact

Dr. Bondu Venkateswarlu  (Corresponding Author)
Professor, Department of Computer Science and Engineering, Dayananda Sagar University, Bangalore, Karnataka, India
Email: bonduvenkat-cse@dsu.edu.in
