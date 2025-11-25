"""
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
    print(f"Data statistics:\n{pd.DataFrame(data).describe()}")

if __name__ == '__main__':
    main()