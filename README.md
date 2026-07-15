# PEBBLE Multiscale Neuro Tutorial

This repository contains `PEBBLE_multiscale_neuro_tutorial_beta.ipynb`, an interactive notebook tutorial titled **When is firing rate enough?**

The tutorial introduces multiscale modelling through two linked examples:

- Michaelis-Menten kinetics, showing how a fast intermediate can be removed to produce a simpler model.
- A neuron-to-gene-expression model, showing when spike timing can or cannot be compressed into a firing-rate description.

## What You Will Learn

The notebook is designed to help you:

- Understand when a reduced model preserves the important behaviour of a larger system.
- Explore what information is lost when fast dynamics are averaged away.
- Compare spike timing, calcium dynamics, and downstream gene-expression readouts.
- Use interactive experiments to test when firing rate is an adequate summary and when precise spike timing matters.

## How To Use It

Open the notebook in JupyterLab, Jupyter Notebook, VS Code, or another notebook environment:

```bash
jupyter lab PEBBLE_multiscale_neuro_tutorial_beta.ipynb
```

Run the cells from top to bottom. Some sections use interactive widgets, so if a slider or control appears, adjust it and rerun nearby cells to explore how the model changes.

## Python Dependencies

The notebook uses:

- `numpy`
- `scipy`
- `matplotlib`
- `ipywidgets`

If needed, install them with:

```bash
pip install numpy scipy matplotlib ipywidgets jupyterlab
```

## Notebook Structure

- **Part 1: Michaelis-Menten** explores removing a fast intermediate.
- **Part 2: From spikes to gene expression** connects neuronal spike trains to calcium and gene-expression dynamics.
- **Guided challenges** ask you to tune the model so it ignores spike timing, behaves like a burst detector, and reveals where reduced modelling fails.
- **Final synthesis** compares the same modelling logic across enzyme kinetics and neuronal signalling.
