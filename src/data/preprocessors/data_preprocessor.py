"""
Data Preprocessor for Stock Price Forecasting
Handles data cleaning, feature engineering, and time series preparation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import logging
from typing import Tuple, Optional, Dict, List
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """
    Preprocesses stock data for machine learning models
    """
    
    def __init__(self):
        self.scalers = {}
        self.feature_columns = []
        self.target_column = 'Close'
        
    def prepare_arima_data(
        self, 
        data: pd.DataFrame, 
        target_column: str = 'Close'
    ) -> pd.Series:
        """
        Prepare data for ARIMA model
        
        Args:
            data: Stock data DataFrame
            target_column: Column to use as target
            
        Returns:
            Time series data for ARIMA
        """
        logger.info("Preparing data for ARIMA model")
        
        # Extract the target column
        ts_data = data[target_column].copy()
        
        # Remove any remaining NaN values
        ts_data = ts_data.dropna()
        
        # Ensure data is sorted by date
        ts_data = ts_data.sort_index()
        
        logger.info(f"ARIMA data prepared: {len(ts_data)} observations")
        return ts_data
    
    def prepare_lstm_data(
        self, 
        data: pd.DataFrame, 
        sequence_length: int = 60,
        target_column: str = 'Close',
        feature_columns: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Prepare data for LSTM model
        
        Args:
            data: Stock data DataFrame
            sequence_length: Number of time steps to look back
            target_column: Column to use as target
            feature_columns: Columns to use as features
            
        Returns:
            X, y arrays and scaler information
        """
        logger.info("Preparing data for LSTM model")
        
        # Define feature columns if not provided
        if feature_columns is None:
            feature_columns = [
                'Open', 'High', 'Low', 'Close', 'Volume',
                'SMA_5', 'SMA_20', 'SMA_50',
                'EMA_12', 'EMA_26',
                'MACD', 'MACD_Signal', 'MACD_Histogram',
                'RSI', 'BB_Upper', 'BB_Lower', 'BB_Width', 'BB_Position',
                'Price_Change', 'Price_Change_5d', 'Price_Change_20d',
                'Volume_Ratio'
            ]
        
        # Filter available columns
        available_columns = [col for col in feature_columns if col in data.columns]
        available_columns.append(target_column)
        
        # Select and clean data
        model_data = data[available_columns].copy()
        model_data = model_data.dropna()
        
        # Separate features and target
        feature_data = model_data[available_columns[:-1]]
        target_data = model_data[target_column]
        
        # Scale the data
        feature_scaler = MinMaxScaler()
        target_scaler = MinMaxScaler()
        
        scaled_features = feature_scaler.fit_transform(feature_data)
        scaled_target = target_scaler.fit_transform(target_data.values.reshape(-1, 1))
        
        # Create sequences
        X, y = self._create_sequences(scaled_features, scaled_target, sequence_length)
        
        # Store scalers for later use
        scaler_info = {
            'feature_scaler': feature_scaler,
            'target_scaler': target_scaler,
            'feature_columns': available_columns[:-1],
            'target_column': target_column
        }
        
        logger.info(f"LSTM data prepared: {X.shape[0]} sequences, {X.shape[1]} timesteps, {X.shape[2]} features")
        
        return X, y, scaler_info
    
    def _create_sequences(
        self, 
        features: np.ndarray, 
        target: np.ndarray, 
        sequence_length: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM model
        
        Args:
            features: Feature data
            target: Target data
            sequence_length: Length of each sequence
            
        Returns:
            X, y arrays
        """
        X, y = [], []
        
        for i in range(sequence_length, len(features)):
            X.append(features[i-sequence_length:i])
            y.append(target[i])
        
        return np.array(X), np.array(y)
    
    def split_data(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        test_size: float = 0.2,
        validation_size: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets
        
        Args:
            X: Feature data
            y: Target data
            test_size: Proportion of data for testing
            validation_size: Proportion of data for validation
            
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        logger.info("Splitting data into train, validation, and test sets")
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )
        
        # Second split: train vs val
        val_size_adjusted = validation_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, shuffle=False
        )
        
        logger.info(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def create_feature_matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create feature matrix with additional engineered features
        
        Args:
            data: Stock data DataFrame
            
        Returns:
            Feature matrix DataFrame
        """
        logger.info("Creating feature matrix")
        
        feature_data = data.copy()
        
        # Price-based features
        feature_data['High_Low_Ratio'] = feature_data['High'] / feature_data['Low']
        feature_data['Close_Open_Ratio'] = feature_data['Close'] / feature_data['Open']
        
        # Volatility features
        feature_data['Volatility'] = feature_data['Price_Change'].rolling(window=20).std()
        feature_data['Price_Range'] = feature_data['High'] - feature_data['Low']
        feature_data['Price_Range_Ratio'] = feature_data['Price_Range'] / feature_data['Close']
        
        # Volume features
        feature_data['Volume_Price_Trend'] = feature_data['Volume'] * feature_data['Price_Change']
        feature_data['Volume_MA_Ratio'] = feature_data['Volume'] / feature_data['Volume'].rolling(window=10).mean()
        
        # Trend features
        feature_data['Trend_5d'] = (feature_data['Close'] > feature_data['Close'].shift(5)).astype(int)
        feature_data['Trend_20d'] = (feature_data['Close'] > feature_data['Close'].shift(20)).astype(int)
        
        # Momentum features
        feature_data['Momentum_5d'] = feature_data['Close'] / feature_data['Close'].shift(5) - 1
        feature_data['Momentum_10d'] = feature_data['Close'] / feature_data['Close'].shift(10) - 1
        
        # Support and resistance levels
        feature_data['Support_Level'] = feature_data['Low'].rolling(window=20).min()
        feature_data['Resistance_Level'] = feature_data['High'].rolling(window=20).max()
        feature_data['Support_Distance'] = (feature_data['Close'] - feature_data['Support_Level']) / feature_data['Close']
        feature_data['Resistance_Distance'] = (feature_data['Resistance_Level'] - feature_data['Close']) / feature_data['Close']
        
        # Market regime features
        feature_data['Market_Regime'] = pd.cut(
            feature_data['Volatility'], 
            bins=3, 
            labels=['Low_Vol', 'Medium_Vol', 'High_Vol']
        )
        feature_data['Market_Regime_Encoded'] = pd.get_dummies(feature_data['Market_Regime'], prefix='Regime')
        
        # Drop original market regime column
        feature_data = feature_data.drop('Market_Regime', axis=1)
        
        # Fill NaN values
        feature_data = feature_data.fillna(method='ffill').fillna(method='bfill')
        
        logger.info(f"Feature matrix created with {feature_data.shape[1]} features")
        
        return feature_data
    
    def normalize_data(self, data: pd.DataFrame, method: str = 'minmax') -> Tuple[pd.DataFrame, Dict]:
        """
        Normalize data using specified method
        
        Args:
            data: DataFrame to normalize
            method: Normalization method ('minmax' or 'standard')
            
        Returns:
            Normalized DataFrame and scaler info
        """
        logger.info(f"Normalizing data using {method} method")
        
        scaler_info = {}
        normalized_data = data.copy()
        
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        for column in numeric_columns:
            if method == 'minmax':
                scaler = MinMaxScaler()
            else:
                scaler = StandardScaler()
            
            # Fit and transform
            normalized_data[column] = scaler.fit_transform(data[column].values.reshape(-1, 1))
            
            # Store scaler
            scaler_info[column] = scaler
        
        logger.info("Data normalization completed")
        
        return normalized_data, scaler_info
    
    def inverse_transform_target(self, scaled_values: np.ndarray, scaler_info: Dict) -> np.ndarray:
        """
        Inverse transform target values back to original scale
        
        Args:
            scaled_values: Scaled target values
            scaler_info: Scaler information dictionary
            
        Returns:
            Original scale target values
        """
        target_scaler = scaler_info.get('target_scaler')
        if target_scaler is None:
            raise ValueError("Target scaler not found in scaler_info")
        
        return target_scaler.inverse_transform(scaled_values.reshape(-1, 1)).flatten()
    
    def create_prediction_input(
        self, 
        data: pd.DataFrame, 
        sequence_length: int,
        feature_columns: List[str]
    ) -> np.ndarray:
        """
        Create input for prediction using recent data
        
        Args:
            data: Recent stock data
            sequence_length: Length of sequence needed
            feature_columns: Feature columns to use
            
        Returns:
            Input array for prediction
        """
        # Select the last sequence_length rows
        recent_data = data[feature_columns].tail(sequence_length)
        
        # Scale the data using stored scalers
        if hasattr(self, 'feature_scaler'):
            scaled_data = self.feature_scaler.transform(recent_data)
        else:
            # If no scaler available, use MinMaxScaler
            scaler = MinMaxScaler()
            scaled_data = scaler.fit_transform(recent_data)
        
        # Reshape for LSTM input
        return scaled_data.reshape(1, sequence_length, len(feature_columns))

# Example usage
if __name__ == "__main__":
    # This would typically be used with actual stock data
    preprocessor = DataPreprocessor()
    print("DataPreprocessor initialized successfully")
