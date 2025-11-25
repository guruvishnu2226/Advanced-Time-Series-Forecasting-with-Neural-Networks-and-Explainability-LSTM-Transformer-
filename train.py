"""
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
    print("\nTraining Transformer Model...")
    transformer_trainer = Trainer('transformer', config)
    transformer_history = transformer_trainer.train(train_loader, val_loader, epochs=100)
    
    # Save training history
    with open('training_history.json', 'w') as f:
        json.dump({
            'lstm': lstm_history,
            'transformer': transformer_history
        }, f)
    
    print("\nTraining completed!")

if __name__ == '__main__':
    main()