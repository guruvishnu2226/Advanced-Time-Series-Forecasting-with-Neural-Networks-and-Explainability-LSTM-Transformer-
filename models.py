"""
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
    print(f"Output shape: {lstm_out.shape}\n")
    
    print("Testing Transformer Model:")
    transformer_model = TransformerModel(n_features, output_size=forecast_steps)
    transformer_out = transformer_model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {transformer_out.shape}")