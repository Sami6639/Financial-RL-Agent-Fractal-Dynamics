# Reproducibility Package for "Beyond Random Walks: The Learnability Threshold of AI Agents in Fractal Financial Markets"

This repository contains the source code and the computational environment required to reproduce the primary findings presented in the manuscript.

Our study presents a comparative analysis of two distinct agent architectures:
1.  **The Benchmark Heuristic**: A rule-based agent tested in a challenging, noisy Fractional Brownian Motion (`fBm`) environment to assess its robustness.
2.  **The DRL Agent**: A learning agent trained via Imitation Learning, tested in its canonical, cleaner GBM-based environment to analyze its capabilities and fragility.

This package provides the necessary scripts to replicate the backtests for both agents in their respective environments.

## Requirements

*   **Anaconda** or **Miniconda**: This project uses the `conda` package and environment manager.

## Setup Instructions

**Step 1: Create the Conda Environment**

Open your terminal (Anaconda Prompt on Windows) and navigate to the project's root directory. Run the following command to create an exact replica of the computational environment:

```bash
conda env create -f environment.yml

This will create a new environment named fractal_env with all necessary libraries.
Step 2: Activate the Environment
Activate the newly created environment by running:

conda activate fractal_env

Running the Experiments
With the fractal_env environment active, you can now run the experiments. Each script will generate performance plots and print a detailed metrics table to the console.
Experiment 1: The Benchmark Heuristic (in fBm environment)
To run the backtest for the rule-based agent and generate its results (Table 2 and Figures 2, 3, 4 of the manuscript), execute:

python sezgisel_virtuoz_testi.py

Experiment 2: The DRL Agent (in GBM environment)
To train and evaluate the Imitation Learning agent and generate its results (Table 3 and Figures 5, 6, 7 of the manuscript), execute:

python The_DRL_Agent.py```
*(Please note: This script involves a lengthy training process for each of the three market regimes and may take a significant amount of time to complete.)*