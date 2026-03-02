________________________________________
🌍 QuantumEarthNet
A Quantum-Assisted Deep Learning Framework for Spatio-Temporal Climate and Earth System Forecasting
________________________________________
📌 Overview
QuantumEarthNet is a hybrid classical–quantum deep learning framework for multi-horizon spatio-temporal forecasting of Earth system variables.
The model integrates:
	Transformer-based spatio-temporal encoding
	Graph attention for teleconnections
	Variational Quantum Circuits (VQC) for latent refinement
	Multi-scale iterative forecasting
	Physics-aware and regime-consistency regularization
	Cross-regime transfer evaluation (ERA5 → CMIP6)
This repository contains the complete functional research implementation aligned with the SCI manuscript methodology.
________________________________________
🧠 Architecture Summary
QuantumEarthNet consists of:
	Spatio-Temporal Encoder
	Patch-based tokenization
	Temporal Transformer
	Optional Graph Teleconnection Block
	Quantum-Assisted Latent Refinement (QLR)
	Linear compression to qubit dimension
	Angle encoding
	Variational quantum circuit
	Entanglement layers
	Measurement and projection
	Residual fusion
	Multi-Horizon Decoder
	Direct multi-step forecasting
	Supports autoregressive rollout
	Multi-Scale Iterative Forecasting Workflow
	Short-term branch (daily)
	Medium-term branch (3-day aggregation)
	Long-term branch (7-day aggregation)
	Fusion with stability control
________________________________________
📂 Repository Structure
QuantumEarthNet/
│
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
________________________________________
📊 Datasets
This project uses SCI-safe public datasets:
Dataset	Purpose	Resolution
ERA5 Reanalysis	Training + validation	1° × 1°
NOAA OISST	SST enrichment	1° × 1°
CMIP6 Projections	Cross-regime transfer	Regridded to 1°
Required Variables
	t2m (near-surface temperature)
	u10 (zonal wind)
	v10 (meridional wind)
	tp (precipitation)
	sst (sea surface temperature)
________________________________________
⚙️ Installation
1️⃣ Create environment
conda create -n qen python=3.10
conda activate qen
2️⃣ Install dependencies
pip install -r requirements.txt
Includes:
	PyTorch
	xarray
	zarr
	numpy
	scipy
	PennyLane (quantum simulation)
________________________________________
🔄 Workflow Execution
Step 1: Preprocess ERA5 + OISST
python scripts/preprocess_all.py
Generates:
data/interim/qen_merged_1deg_daily.zarr
________________________________________
Step 2: Preprocess CMIP6
python scripts/preprocess_cmip6.py
Generates:
data/interim/cmip6_1deg_daily.zarr
________________________________________
Step 3: Compute CMIP6 Reference Statistics
python scripts/make_cmip6_ref_stats.py
________________________________________
Step 4: Train Hybrid Model (Full Model)
python scripts/train_hybrid_qen.py
Outputs:
runs/qen_hybrid_best.pt
________________________________________
Step 5: Run Multi-Scale Iterative Forecast Demo
python scripts/run_rollout_demo.py
________________________________________
Step 6: Run Ablation Studies
python scripts/run_ablations.py
Variants:
	Full
	NoQLR
	NoGraph
	NoPhys
________________________________________
Step 7: Cross-Regime Transfer Evaluation
python scripts/evaluate_transfer.py
Outputs:
	RMSE per horizon
	MAE per horizon
	ACC per horizon
	Δ_transfer(h)
________________________________________
📐 Grid Configuration
Global 1° grid (patch-friendly):
	Latitude: -89.5 → 89.5 (180 points)
	Longitude: 0 → 359 (360 points)
	Patch size: 10 × 10
	Tokens: 648
________________________________________
🧪 Evaluation Metrics
	RMSE
	MAE
	Anomaly Correlation Coefficient (ACC)
	Transfer degradation Δ_transfer(h)
________________________________________
🔬 Ablation Design
Variant	QLR	Graph	Physics Loss
Full	✓	✓	✓
NoQLR	✗	✓	✓
NoGraph	✓	✗	✓
NoPhys	✓	✓	✗
________________________________________
🧮 Mathematical Objective
L=L_pred+λ_1 L_phys+λ_2 L_cons

Where:
	𝓛_pred: Multi-horizon MAE
	𝓛_phys: Spatial smoothness regularization
	𝓛_cons: Regime-consistency alignment
________________________________________
⚡ Quantum Module Details
	Qubits: 8 (default)
	Circuit depth: 3
	Encoding: Angle encoding
	Entanglement: Ring CNOT
	Gradient method: Parameter-shift rule
Quantum simulation uses:
PennyLane lightning.qubit backend
________________________________________
🧩 Reproducibility Notes
	Default batch size: 1 (quantum simulation heavy)
	Device: CPU recommended for hybrid prototype
	Random seeds configurable in training scripts
	Deterministic splits via config
________________________________________
📈 Performance Considerations
Quantum simulation increases runtime.
To speed up:
	Reduce qubits (e.g., q=4)
	Reduce circuit depth
	Reduce token count (regional crop)
	Disable QLR for baseline comparison
________________________________________
🧾 Citation
If you use this code in research, please cite:
QuantumEarthNet: A Quantum-Assisted Deep Learning Model for Spatio-Temporal Climate and Earth System Forecasting.
________________________________________
📜 License
Specify your preferred license here (MIT recommended for research code).
Example:
MIT License
________________________________________
🤝 Contributing
Contributions welcome.
Please open an issue before major architectural changes.
________________________________________
📬 Contact
For research collaboration or questions:
	Open a GitHub Issue
	Or contact the corresponding author (as per manuscript)

