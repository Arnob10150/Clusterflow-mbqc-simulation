# ClusterFlow

Clean simulation repository for ClusterFlow, a measurement-based quantum computing
resource optimization experiment.

The repository contains only executable code and generated result artifacts. Paper
drafts, LaTeX templates, zip packages, and document-generation files are excluded.

## Project Layout

```text
src/clusterflow/simulation.py        Core MBQC and gate-baseline simulator
scripts/run_simulation.py            Convenience entry point
results/*.csv                        Result tables
results/simulation_raw/*.json        Full raw simulation output
results/figures/*.png                Generated result figures
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run

```bash
python scripts/run_simulation.py
```

The run regenerates:

- `results/table_comparison.csv`
- `results/table_resources.csv`
- `results/table_noise.csv`
- `results/table_photonic_loss.csv`
- `results/simulation_raw/simulation_results.json`

## Current Results

Primary subroutine: 4-qubit QFT.

Noiseless validation:

- QFT gate-list vs MBQC fidelity: `1.0`
- Qiskit gate circuit vs MBQC fidelity: `1.0`
- 2-qubit Grover gate-list vs MBQC fidelity: `1.0`

Best method in the committed result table:

- `MBQC optimized (proposed)`
- State fidelity: `0.9762`
- Loss threshold: `0.0652`
- Feed-forward depth: `55`
- Cluster qubits: `80`
