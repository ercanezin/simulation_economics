# Synthetic Macroeconomic Forecasting Simulation

This repository contains the minimal code required to run the synthetic macroeconomic forecasting case study. It generates a synthetic dataset, fits an Ordinary Least Squares (OLS) baseline and a Random Forest model, and outputs the performance metrics along with a feature importance plot.

## Prerequisites

* **Python 3.8+**

## Installation

Install the required libraries (only `matplotlib` is needed to generate the plot):

```bash
pip install -r requirements.txt
```

## Running the Simulation

Execute the python script to run the models and generate the results:

```bash
python simulate_case_study.py
```

The script will print the evaluation metrics to the console and save the feature importance plot as `figure1_feature_importance.png` in the current directory.