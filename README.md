# Advanced Time Series Forecasting with Neural Networks

## Project Overview
This project implements advanced deep learning models (LSTM and Transformer) for multi-step time series forecasting with explainability analysis.

## Features
- **Data Generation**: Realistic multivariate time series with trends and seasonality
- **Model Architectures**: LSTM and Transformer encoder-only models
- **Hyperparameter Optimization**: Automated tuning using Optuna
- **Explainability**: Integrated Gradients for understanding feature importance
- **Comprehensive Evaluation**: RMSE, MAE, MASE, sMAPE metrics
- **Production-Ready**: Modular code, logging, error handling

## Project Structure
```
project/
├── data_generator.py      # Generate synthetic time series data
├── models.py              # LSTM and Transformer model definitions
├── train.py               # Training pipeline with validation
├── optimize.py            # Hyperparameter optimization
├── explainability.py      # Integrated Gradients analysis
├── evaluate.py            # Evaluation metrics and baseline
├── main.py                # Main execution script
├── requirements.txt       # Dependencies
└── README.md             # This file
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start
```bash
python main.py
```

### Individual Components
```bash
# Generate data
python data_generator.py

# Train models
python train.py --model lstm --epochs 100
python train.py --model transformer --epochs 100

# Optimize hyperparameters
python optimize.py --model lstm --trials 50

# Run explainability analysis
python explainability.py --model lstm

# Evaluate models
python evaluate.py
```

## Requirements
- Python 3.8+
- PyTorch 1.12+
- NumPy, Pandas, Scikit-learn
- Optuna for hyperparameter optimization
- Captum for explainability

## Model Details

### LSTM Architecture
- Bidirectional LSTM layers
- Dropout regularization
- Dense output layer for multi-step forecasting

### Transformer Architecture
- Positional encoding
- Multi-head self-attention
- Feed-forward networks
- Layer normalization

## Explainability
Uses Integrated Gradients to identify which past timesteps and features most influence predictions.

## Results
Models are evaluated using:
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)
- MASE (Mean Absolute Scaled Error)
- sMAPE (Symmetric Mean Absolute Percentage Error)

Baseline: ARIMA model for comparison

## Author
Created for Cultus Skills Center Job Readiness Project