# ClusterFlow MBQC Simulation

ClusterFlow is a reproducible simulation project for studying resource optimization
in measurement-based quantum computing (MBQC). The project implements a
self-contained MBQC statevector executor and compares optimized cluster-state
patterns with naive MBQC and gate-based baselines.

This repository contains only source code and generated result artifacts. Paper
materials, LaTeX files, PDFs, DOCX drafts, templates, and packaging files are
kept outside version control.

## Scope

The current experiment evaluates a four-qubit quantum Fourier transform (QFT) as
the primary benchmark and a two-qubit Grover subroutine as an additional
validation case. The simulator records adaptive measurements, byproduct
corrections, cluster-qubit usage, feed-forward depth, two-qubit-equivalent
operations, local noise behavior, photon-loss survival, and runtime.

All reported values are simulation outputs. No physical quantum hardware
experiment is claimed.

## Repository Structure

```text
src/clusterflow/simulation.py        Core simulator and benchmark pipeline
src/clusterflow/__init__.py          Package metadata
scripts/run_simulation.py            Reproducible command-line entry point
results/*.csv                        Generated benchmark tables
results/simulation_raw/*.json        Full raw simulation output
results/figures/*.png                Generated analysis figures
```

## Installation

Create a virtual environment and install the project requirements:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

On Linux or macOS, activate the environment with:

```bash
source .venv/bin/activate
```

## Reproducing the Results

Run the simulation pipeline from the repository root:

```bash
python scripts/run_simulation.py
```

The command regenerates the committed result files:

- `results/table_comparison.csv`
- `results/table_resources.csv`
- `results/table_noise.csv`
- `results/table_photonic_loss.csv`
- `results/simulation_raw/simulation_results.json`

The simulation uses a fixed seed (`20260607`) for reproducibility.

## Current Benchmark Summary

Primary benchmark: four-qubit QFT.

Noiseless validation:

- QFT gate-list vs. MBQC fidelity: `1.0`
- Qiskit gate circuit vs. MBQC fidelity: `1.0`
- Two-qubit Grover gate-list vs. MBQC fidelity: `1.0`

Reference comparison:

| Method | State fidelity | Cluster qubits | Feed-forward depth | Loss threshold | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate-based baseline | 0.9752 | 0 | 0 | 0.0395 | 0.0014 |
| Naive MBQC pattern | 0.9671 | 92 | 79 | 0.0076 | 0.0040 |
| Optimized MBQC pattern | 0.9762 | 80 | 55 | 0.0652 | 0.0034 |

## Optional External Validation

The core simulation does not require external MBQC or photonic toolkits beyond
the listed requirements. Optional Graphix and Perceval validation checks can be
enabled by setting:

```bash
set CLUSTERFLOW_OPTIONAL_VALIDATION=1
```

On Linux or macOS:

```bash
export CLUSTERFLOW_OPTIONAL_VALIDATION=1
```

## License

Add a license before public release if reuse permissions should be explicit.
