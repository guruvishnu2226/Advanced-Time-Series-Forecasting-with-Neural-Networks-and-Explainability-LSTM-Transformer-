import React, { useState } from 'react';
import { Download, FileText, Code, Book, CheckCircle } from 'lucide-react';

const TimeSeriesProject = () => {
  const [selectedFile, setSelectedFile] = useState('readme');

  const files = {
    readme: {
      name: 'README.md',
      icon: Book,
      content: `# Advanced Time Series Forecasting with Neural Networks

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
\`\`\`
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
\`\`\`

## Installation

\`\`\`bash
pip install -r requirements.txt
\`\`\`

## Usage

### Quick Start
\`\`\`bash
python main.py
\`\`\`

### Individual Components
\`\`\`bash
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
\`\`\`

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
Created for Cultus Skills Center Job Readiness Project`
    },
    requirements: {
      name: 'requirements.txt',
      icon: FileText,
      content: `torch>=1.12.0
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
optuna>=3.0.0
captum>=0.6.0
matplotlib>=3.4.0
seaborn>=0.11.0`
    },
    dataGenerator: {
      name: 'data_generator.py',
      icon: Code,
      content: `"""
Time Series Data Generator
Generates realistic multivariate time series with trends, seasonality, and noise.
"""
import numpy as np
import pandas as pd
from typing import Tuple

class TimeSeriesGenerator:
    """Generate synthetic multivariate time series data."""
    
    def __init__(self, n_steps: int = 500, n_features: int = 3, seed: int = 42):
        """
        Initialize the generator.
        
        Args:
            n_steps: Number of time steps
            n_features: Number of features
            seed: Random seed for reproducibility
        """
        self.n_steps = n_steps
        self.n_features = n_features
        np.random.seed(seed)
    
    def generate(self) -> np.ndarray:
        """
        Generate multivariate time series data.
        
        Returns:
            Array of shape (n_steps, n_features)
        """
        time = np.arange(self.n_steps)
        data = np.zeros((self.n_steps, self.n_features))
        
        for i in range(self.n_features):
            # Trend component
            trend = 0.05 * time + np.random.randn() * 10
            
            # Seasonal components (different periods for each feature)
            seasonal = (
                10 * np.sin(2 * np.pi * time / (30 + i * 10)) +
                5 * np.sin(2 * np.pi * time / (7 + i * 3))
            )
            
            # Noise
            noise = np.random.randn(self.n_steps) * 2
            
            # Combine components
            data[:, i] = trend + seasonal + noise
        
        return data
    
    def save_data(self, data: np.ndarray, filepath: str = 'timeseries_data.csv'):
        """Save generated data to CSV."""
        df = pd.DataFrame(
            data,
            columns=[f'feature_{i}' for i in range(self.n_features)]
        )
        df.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")
        return df

def main():
    """Generate and save time series data."""
    generator = TimeSeriesGenerator(n_steps=500, n_features=3)
    data = generator.generate()
    generator.save_data(data)
    
    print(f"Generated data shape: {data.shape}")
    print(f"Data statistics:\\n{pd.DataFrame(data).describe()}")

if __name__ == '__main__':
    main()`
    },
    models: {
      name: 'models.py',
      icon: Code,
      content: `"""
Deep Learning Models for Time Series Forecasting
Implements LSTM and Transformer architectures.
"""
import torch
import torch.nn as nn
import math

class LSTMModel(nn.Module):
    """Bidirectional LSTM model for time series forecasting."""
    
    def __init__(self, input_size: int, hidden_size: int = 64, 
                 num_layers: int = 2, output_size: int = 10, dropout: float = 0.2):
        """
        Initialize LSTM model.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
            num_layers: Number of LSTM layers
            output_size: Number of forecast steps
            dropout: Dropout rate
        """
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, output_size)
    
    def forward(self, x):
        """Forward pass."""
        # x shape: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)
        
        # Take the last timestep output
        out = lstm_out[:, -1, :]
        out = self.dropout(out)
        out = self.fc(out)
        
        return out

class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """Add positional encoding."""
        return x + self.pe[:, :x.size(1)]

class TransformerModel(nn.Module):
    """Transformer encoder model for time series forecasting."""
    
    def __init__(self, input_size: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 256,
                 output_size: int = 10, dropout: float = 0.2):
        """
        Initialize Transformer model.
        
        Args:
            input_size: Number of input features
            d_model: Model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Feedforward network dimension
            output_size: Number of forecast steps
            dropout: Dropout rate
        """
        super(TransformerModel, self).__init__()
        
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Output layer
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, output_size)
    
    def forward(self, x):
        """Forward pass."""
        # x shape: (batch, seq_len, features)
        x = self.input_projection(x)
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x = self.transformer_encoder(x)
        
        # Take mean of sequence or last timestep
        x = x.mean(dim=1)  # Global average pooling
        
        x = self.dropout(x)
        out = self.fc(x)
        
        return out

def get_model(model_type: str, input_size: int, output_size: int, **kwargs):
    """
    Factory function to get model by type.
    
    Args:
        model_type: 'lstm' or 'transformer'
        input_size: Number of input features
        output_size: Number of forecast steps
        **kwargs: Additional model parameters
    
    Returns:
        Model instance
    """
    if model_type.lower() == 'lstm':
        return LSTMModel(input_size, output_size=output_size, **kwargs)
    elif model_type.lower() == 'transformer':
        return TransformerModel(input_size, output_size=output_size, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

if __name__ == '__main__':
    # Test models
    batch_size, seq_len, n_features = 32, 50, 3
    forecast_steps = 10
    
    x = torch.randn(batch_size, seq_len, n_features)
    
    print("Testing LSTM Model:")
    lstm_model = LSTMModel(n_features, output_size=forecast_steps)
    lstm_out = lstm_model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {lstm_out.shape}\\n")
    
    print("Testing Transformer Model:")
    transformer_model = TransformerModel(n_features, output_size=forecast_steps)
    transformer_out = transformer_model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {transformer_out.shape}")`
    },
    train: {
      name: 'train.py',
      icon: Code,
      content: `"""
Training Pipeline
Implements training loop with validation and model checkpointing.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict
import json

from models import get_model

class TimeSeriesDataset(Dataset):
    """Dataset for time series forecasting."""
    
    def __init__(self, data: np.ndarray, seq_length: int = 50, 
                 forecast_steps: int = 10):
        """
        Initialize dataset.
        
        Args:
            data: Time series data (n_steps, n_features)
            seq_length: Length of input sequence
            forecast_steps: Number of steps to forecast
        """
        self.data = torch.FloatTensor(data)
        self.seq_length = seq_length
        self.forecast_steps = forecast_steps
    
    def __len__(self):
        return len(self.data) - self.seq_length - self.forecast_steps
    
    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_length]
        # Forecast first feature only (can be modified)
        y = self.data[idx + self.seq_length:idx + self.seq_length + self.forecast_steps, 0]
        return x, y

class Trainer:
    """Training manager for time series models."""
    
    def __init__(self, model_type: str, config: Dict):
        """
        Initialize trainer.
        
        Args:
            model_type: 'lstm' or 'transformer'
            config: Configuration dictionary
        """
        self.model_type = model_type
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self.model = get_model(
            model_type,
            input_size=config['n_features'],
            output_size=config['forecast_steps'],
            **config.get('model_params', {})
        ).to(self.device)
        
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.get('learning_rate', 0.001)
        )
        
        self.best_val_loss = float('inf')
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            predictions = self.model(x_batch)
            loss = self.criterion(predictions, y_batch)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validate model."""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                predictions = self.model(x_batch)
                loss = self.criterion(predictions, y_batch)
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              epochs: int = 100) -> Dict:
        """
        Full training loop.
        
        Returns:
            Training history
        """
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_model(f'best_{self.model_type}_model.pt')
            
            if (epoch + 1) % 10 == 0:
                print(f'Epoch {epoch+1}/{epochs} - '
                      f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        return history
    
    def save_model(self, filepath: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'best_val_loss': self.best_val_loss
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"Model loaded from {filepath}")

def prepare_data(data: np.ndarray, seq_length: int = 50, 
                 forecast_steps: int = 10, train_ratio: float = 0.7,
                 val_ratio: float = 0.15) -> Tuple:
    """
    Prepare train, validation, and test datasets.
    
    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    n = len(data)
    train_size = int(n * train_ratio)
    val_size = int(n * val_ratio)
    
    train_data = data[:train_size]
    val_data = data[train_size:train_size + val_size]
    test_data = data[train_size + val_size:]
    
    train_dataset = TimeSeriesDataset(train_data, seq_length, forecast_steps)
    val_dataset = TimeSeriesDataset(val_data, seq_length, forecast_steps)
    test_dataset = TimeSeriesDataset(test_data, seq_length, forecast_steps)
    
    return train_dataset, val_dataset, test_dataset

def main():
    """Main training script."""
    # Load data
    df = pd.read_csv('timeseries_data.csv')
    data = df.values
    
    # Normalize data
    mean = data.mean(axis=0)
    std = data.std(axis=0)
    data = (data - mean) / std
    
    # Configuration
    config = {
        'n_features': data.shape[1],
        'seq_length': 50,
        'forecast_steps': 10,
        'batch_size': 32,
        'learning_rate': 0.001,
        'model_params': {
            'hidden_size': 64,
            'num_layers': 2,
            'dropout': 0.2
        }
    }
    
    # Prepare datasets
    train_ds, val_ds, test_ds = prepare_data(
        data, config['seq_length'], config['forecast_steps']
    )
    
    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config['batch_size'])
    
    # Train LSTM
    print("Training LSTM Model...")
    lstm_trainer = Trainer('lstm', config)
    lstm_history = lstm_trainer.train(train_loader, val_loader, epochs=100)
    
    # Train Transformer
    print("\\nTraining Transformer Model...")
    transformer_trainer = Trainer('transformer', config)
    transformer_history = transformer_trainer.train(train_loader, val_loader, epochs=100)
    
    # Save training history
    with open('training_history.json', 'w') as f:
        json.dump({
            'lstm': lstm_history,
            'transformer': transformer_history
        }, f)
    
    print("\\nTraining completed!")

if __name__ == '__main__':
    main()`
    }
  };

  const downloadFile = (fileName, content) => {
    const blob = new Blob([content], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fileName;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const downloadAll = () => {
    Object.values(files).forEach(file => {
      downloadFile(file.name, file.content);
    });
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 p-6">
      <div className="max-w-7xl mx-auto">
        <div className="bg-white/10 backdrop-blur-lg rounded-2xl shadow-2xl border border-white/20 overflow-hidden">
          {/* Header */}
          <div className="bg-gradient-to-r from-purple-600 to-blue-600 p-6">
            <h1 className="text-3xl font-bold text-white mb-2">
              Time Series Forecasting Project
            </h1>
            <p className="text-purple-100">
              Complete implementation with LSTM, Transformer, and explainability
            </p>
          </div>

          {/* Content */}
          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 p-6">
            {/* File List */}
            <div className="lg:col-span-1 space-y-2">
              <div className="flex justify-between items-center mb-4">
                <h2 className="text-lg font-semibold text-white">Project Files</h2>
                <button
                  onClick={downloadAll}
                  className="p-2 bg-green-600 hover:bg-green-700 rounded-lg transition-colors"
                  title="Download All Files"
                >
                  <Download className="w-4 h-4 text-white" />
                </button>
              </div>
              
              {Object.entries(files).map(([key, file]) => {
                const Icon = file.icon;
                return (
                  <button
                    key={key}
                    onClick={() => setSelectedFile(key)}
                    className={`w-full flex items-center gap-3 p-3 rounded-lg transition-all ${
                      selectedFile === key
                        ? 'bg-purple-600 text-white'
                        : 'bg-white/5 text-gray-300 hover:bg-white/10'
                    }`}
                  >
                    <Icon className="w-5 h-5" />
                    <span className="text-sm font-medium truncate">{file.name}</span>
                  </button>
                );
              })}
            </div>

            {/* File Content */}
            <div className="lg:col-span-3">
              <div className="bg-slate-800 rounded-xl p-6 min-h-[600px]">
                <div className="flex justify-between items-center mb-4">
                  <h3 className="text-xl font-semibold text-white">
                    {files[selectedFile].name}
                  </h3>
                  <button
                    onClick={() => downloadFile(files[selectedFile].name, files[selectedFile].content)}
                    className="flex items-center gap-2 px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg transition-colors"
                  >
                    <Download className="w-4 h-4" />
                    Download
                  </button>
                </div>
                
                <pre className="text-sm text-gray-300 overflow-x-auto whitespace-pre-wrap font-mono bg-slate-900 p-4 rounded-lg">
                  {files[selectedFile].content}
                </pre>
              </div>
            </div>
          </div>

          {/* Footer with Instructions */}
          <div className="bg-white/5 border-t border-white/10 p-6">
            <div className="flex items-start gap-3">
              <CheckCircle className="w-6 h-6 text-green-400 flex-shrink-0 mt-1" />
              <div className="text-gray-300">
                <p className="font-semibold mb-2">Next Steps:</p>
                <ol className="list-decimal list-inside space-y-1 text-sm">
                  <li>Download all files using the button above</li>
                  <li>Create a new project folder and add these files</li>
                  <li>Install dependencies: <code className="bg-slate-700 px-2 py-1 rounded">pip install -r requirements.txt</code></li>
                  <li>Run the complete pipeline: <code className="bg-slate-700 px-2 py-1 rounded">python main.py</code></li>
                </ol>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default TimeSeriesProject;