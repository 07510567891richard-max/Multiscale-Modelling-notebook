# Multiscale Modelling Notebook

This repository contains a small notebook-style Python exploration for understanding multiscale modelling ideas through neuronal dynamics. The current scripts focus on the classical Hodgkin-Huxley neuron model, varying the sodium activation exponent `p_m` and potassium activation exponent `p_n`, then comparing how those choices affect action potential timing, spike count, recovery, energy-like current cost, and robustness to noisy input.

## Files

- `HH exponent control.py`: baseline Hodgkin-Huxley simulation with plots for voltage, gating variables, input current, and exponent sweeps.
- `HH exponent control scoring.py`: adds current tracking and a simple design score for comparing exponent choices.
- `HH exponent control design space.py`: expands the analysis into design-space metrics, heatmaps, trade-off plots, noisy-current tests, and Pareto-style comparisons.
- `fruits.txt`: a simple text file used during Git practice.

## Setup

Create and activate a Python environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run one of the scripts from the repository folder:

```bash
python "HH exponent control.py"
python "HH exponent control scoring.py"
python "HH exponent control design space.py"
```

The scripts display plots with Matplotlib. The design-space script is the most complete version and is the best starting point for comparing parameter choices.

## Notes

The model uses standard Hodgkin-Huxley rate equations and explores exponent changes as a design parameter. The scoring and energy measures are simple exploratory proxies, not experimentally calibrated biological cost functions.
