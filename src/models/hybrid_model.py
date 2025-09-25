"""
Hybrid Model combining ARIMA and LSTM for Stock Price Forecasting
Implements ensemble approach using both linear and non-linear models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
from typing import Tuple, Optional, Dict, List
import warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
import pickle
import os

from .arima_model import ARIMAModel
from .lstm_model import LSTMModel

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridModel:
    """
    Hybrid model combining ARIMA and LSTM for stock price forecasting
    """
    
    def __init__(
        self,
        arima_order: Optional[Tuple[int, int, int]] = None,
        lstm_sequence_length: int = 60,
        lstm_hidden_units: List[int] = [50, 50],
        combination_method: str = 'weighted_average'
    ):
        """
        Initialize hybrid model
        
        Args:
            arima_order: ARIMA order (p, d, q)
            lstm_sequence_length: Sequence length for LSTM
            lstm_hidden_units: Hidden units for LSTM layers
            combination_method: Method to combine predictions ('weighted_average', 'linear_regression', 'stacking')
        """
        self.arima_order = arima_order
        self.lstm_sequence_length = lstm_sequence_length
        self.lstm_hidden_units = lstm_hidden_units
        self.combination_method = combination_method
        
        # Initialize models
        self.arima_model = ARIMAModel(order=arima_order)
        self.lstm_model = LSTMModel(
            sequence_length=lstm_sequence_length,
            hidden_units=lstm_hidden_units
        )
        
        # Combination model
        self.combination_model = None
        self.model_weights = None
        self.is_fitted = False
        
        # Performance tracking
        self.individual_performances = {}
        self.hybrid_performance = {}
    
    def prepare_data(
        self, 
        data: pd.DataFrame,
        target_column: str = 'Close',
        feature_columns: Optional[List[str]] = None
    ) -> Tuple[pd.Series, np.ndarray, np.ndarray, Dict]:
        """
        Prepare data for both ARIMA and LSTM models
        
        Args:
            data: Stock data DataFrame
            target_column: Column to use as target
            feature_columns: Columns to use as features for LSTM
            
        Returns:
            Tuple of (arima_data, lstm_X, lstm_y, scaler_info)
        """
        logger.info("Preparing data for hybrid model")
        
        # Prepare ARIMA data
        arima_data = self.arima_model.prepare_arima_data(data, target_column)
        
        # Prepare LSTM data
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
        
        lstm_X, lstm_y, scaler_info = self.lstm_model.prepare_lstm_data(
            data, self.lstm_sequence_length, target_column, feature_columns
        )
        
        logger.info("Data preparation completed for hybrid model")
        
        return arima_data, lstm_X, lstm_y, scaler_info
    
    def fit(
        self, 
        arima_data: pd.Series,
        lstm_X: np.ndarray,
        lstm_y: np.ndarray,
        lstm_X_val: Optional[np.ndarray] = None,
        lstm_y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32
    ) -> None:
        """
        Train both ARIMA and LSTM models
        
        Args:
            arima_data: Time series data for ARIMA
            lstm_X: Feature data for LSTM
            lstm_y: Target data for LSTM
            lstm_X_val: Validation features for LSTM
            lstm_y_val: Validation targets for LSTM
            epochs: Number of epochs for LSTM training
            batch_size: Batch size for LSTM training
        """
        logger.info("Training hybrid model")
        
        # Train ARIMA model
        logger.info("Training ARIMA model...")
        self.arima_model.fit(arima_data)
        
        # Train LSTM model
        logger.info("Training LSTM model...")
        self.lstm_model.fit(lstm_X, lstm_y, lstm_X_val, lstm_y_val, epochs, batch_size)
        
        # Train combination model
        self._train_combination_model(arima_data, lstm_X, lstm_y)
        
        self.is_fitted = True
        
        logger.info("Hybrid model training completed")
    
    def _train_combination_model(
        self, 
        arima_data: pd.Series, 
        lstm_X: np.ndarray, 
        lstm_y: np.ndarray
    ) -> None:
        """
        Train the combination model for ensemble predictions
        
        Args:
            arima_data: ARIMA training data
            lstm_X: LSTM training features
            lstm_y: LSTM training targets
        """
        logger.info(f"Training combination model using {self.combination_method} method")
        
        # Generate predictions from both models for training
        arima_predictions = self._get_arima_predictions_for_combination(arima_data, lstm_X.shape[0])
        lstm_predictions = self.lstm_model.predict(lstm_X)
        
        # Flatten predictions
        arima_pred_flat = arima_predictions.flatten()
        lstm_pred_flat = lstm_predictions.flatten()
        actual_values = lstm_y.flatten()
        
        if self.combination_method == 'weighted_average':
            # Find optimal weights based on individual model performance
            arima_mse = mean_squared_error(actual_values, arima_pred_flat)
            lstm_mse = mean_squared_error(actual_values, lstm_pred_flat)
            
            # Inverse MSE weights (better models get higher weights)
            arima_weight = 1 / (arima_mse + 1e-8)
            lstm_weight = 1 / (lstm_mse + 1e-8)
            
            # Normalize weights
            total_weight = arima_weight + lstm_weight
            self.model_weights = {
                'arima': arima_weight / total_weight,
                'lstm': lstm_weight / total_weight
            }
            
            logger.info(f"Model weights - ARIMA: {self.model_weights['arima']:.3f}, LSTM: {self.model_weights['lstm']:.3f}")
            
        elif self.combination_method == 'linear_regression':
            # Use linear regression to learn optimal combination
            X_combine = np.column_stack([arima_pred_flat, lstm_pred_flat])
            self.combination_model = LinearRegression()
            self.combination_model.fit(X_combine, actual_values)
            
            logger.info(f"Linear combination model trained - ARIMA coef: {self.combination_model.coef_[0]:.3f}, "
                       f"LSTM coef: {self.combination_model.coef_[1]:.3f}, Intercept: {self.combination_model.intercept_:.3f}")
            
        elif self.combination_method == 'stacking':
            # Simple stacking with linear regression
            X_combine = np.column_stack([arima_pred_flat, lstm_pred_flat])
            self.combination_model = LinearRegression()
            self.combination_model.fit(X_combine, actual_values)
            
            logger.info("Stacking model trained successfully")
        
        # Store individual model performances
        self.individual_performances = {
            'arima': {
                'mse': mean_squared_error(actual_values, arima_pred_flat),
                'mae': mean_absolute_error(actual_values, arima_pred_flat)
            },
            'lstm': {
                'mse': mean_squared_error(actual_values, lstm_pred_flat),
                'mae': mean_absolute_error(actual_values, lstm_pred_flat)
            }
        }
    
    def _get_arima_predictions_for_combination(
        self, 
        arima_data: pd.Series, 
        n_predictions: int
    ) -> np.ndarray:
        """
        Get ARIMA predictions for combination training
        
        Args:
            arima_data: ARIMA training data
            n_predictions: Number of predictions needed
            
        Returns:
            ARIMA predictions array
        """
        # Use the last portion of data for predictions to match LSTM sequence length
        start_idx = max(0, len(arima_data) - n_predictions - 50)  # Extra buffer for ARIMA
        end_idx = len(arima_data)
        
        # Create temporary ARIMA model for this subset
        temp_arima = ARIMAModel(order=self.arima_order)
        temp_arima.fit(arima_data.iloc[start_idx:end_idx])
        
        # Get predictions
        predictions = temp_arima.predict(n_predictions)['predictions']
        
        return predictions.values.reshape(-1, 1)
    
    def predict(
        self, 
        steps: int,
        arima_data: Optional[pd.Series] = None,
        lstm_last_sequence: Optional[np.ndarray] = None,
        confidence_intervals: bool = True
    ) -> Dict:
        """
        Make hybrid predictions
        
        Args:
            steps: Number of steps ahead to predict
            arima_data: Historical data for ARIMA prediction
            lstm_last_sequence: Last sequence for LSTM prediction
            confidence_intervals: Whether to include confidence intervals
            
        Returns:
            Dictionary with hybrid predictions and individual model predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        logger.info(f"Making {steps} step ahead hybrid predictions")
        
        # Get ARIMA predictions
        arima_result = self.arima_model.predict(steps, confidence_intervals)
        arima_predictions = arima_result['predictions']
        
        # Get LSTM predictions
        if lstm_last_sequence is not None:
            lstm_predictions = self.lstm_model.predict_future(lstm_last_sequence, steps)
        else:
            # If no last sequence provided, use ARIMA predictions as fallback
            logger.warning("No LSTM sequence provided, using ARIMA predictions only")
            lstm_predictions = arima_predictions.values
        
        # Combine predictions
        hybrid_predictions = self._combine_predictions(
            arima_predictions.values, 
            lstm_predictions
        )
        
        result = {
            'hybrid_predictions': hybrid_predictions,
            'arima_predictions': arima_predictions.values,
            'lstm_predictions': lstm_predictions,
            'model_weights': self.model_weights
        }
        
        if confidence_intervals:
            result['confidence_intervals'] = arima_result.get('confidence_intervals')
        
        logger.info("Hybrid predictions completed")
        
        return result
    
    def _combine_predictions(
        self, 
        arima_pred: np.ndarray, 
        lstm_pred: np.ndarray
    ) -> np.ndarray:
        """
        Combine predictions from both models
        
        Args:
            arima_pred: ARIMA predictions
            lstm_pred: LSTM predictions
            
        Returns:
            Combined predictions
        """
        if self.combination_method == 'weighted_average':
            return (self.model_weights['arima'] * arima_pred + 
                   self.model_weights['lstm'] * lstm_pred)
        
        elif self.combination_method in ['linear_regression', 'stacking']:
            X_combine = np.column_stack([arima_pred, lstm_pred])
            return self.combination_model.predict(X_combine)
        
        else:
            # Default to equal weights
            return 0.5 * arima_pred + 0.5 * lstm_pred
    
    def evaluate(
        self, 
        test_data: pd.DataFrame,
        target_column: str = 'Close',
        feature_columns: Optional[List[str]] = None
    ) -> Dict:
        """
        Evaluate hybrid model performance
        
        Args:
            test_data: Test data DataFrame
            target_column: Target column name
            feature_columns: Feature columns for LSTM
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        logger.info("Evaluating hybrid model")
        
        # Prepare test data
        arima_test = test_data[target_column].copy()
        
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
        
        # Get predictions
        predictions = self.predict(len(test_data), arima_test)
        
        # Calculate metrics
        actual_values = test_data[target_column].values
        
        metrics = {
            'hybrid': {
                'mse': mean_squared_error(actual_values, predictions['hybrid_predictions']),
                'mae': mean_absolute_error(actual_values, predictions['hybrid_predictions']),
                'rmse': np.sqrt(mean_squared_error(actual_values, predictions['hybrid_predictions'])),
                'mape': np.mean(np.abs((actual_values - predictions['hybrid_predictions']) / actual_values)) * 100
            },
            'arima': {
                'mse': mean_squared_error(actual_values, predictions['arima_predictions']),
                'mae': mean_absolute_error(actual_values, predictions['arima_predictions']),
                'rmse': np.sqrt(mean_squared_error(actual_values, predictions['arima_predictions'])),
                'mape': np.mean(np.abs((actual_values - predictions['arima_predictions']) / actual_values)) * 100
            },
            'lstm': {
                'mse': mean_squared_error(actual_values, predictions['lstm_predictions']),
                'mae': mean_absolute_error(actual_values, predictions['lstm_predictions']),
                'rmse': np.sqrt(mean_squared_error(actual_values, predictions['lstm_predictions'])),
                'mape': np.mean(np.abs((actual_values - predictions['lstm_predictions']) / actual_values)) * 100
            }
        }
        
        self.hybrid_performance = metrics
        
        logger.info("Hybrid model evaluation completed")
        logger.info(f"Hybrid RMSE: {metrics['hybrid']['rmse']:.4f}")
        logger.info(f"ARIMA RMSE: {metrics['arima']['rmse']:.4f}")
        logger.info(f"LSTM RMSE: {metrics['lstm']['rmse']:.4f}")
        
        return metrics
    
    def plot_forecast(
        self, 
        historical_data: pd.Series, 
        predictions: Dict,
        title: str = "Hybrid Model Forecast",
        figsize: Tuple[int, int] = (15, 8)
    ) -> None:
        """
        Plot hybrid model forecast
        
        Args:
            historical_data: Historical time series data
            predictions: Prediction results from predict method
            title: Plot title
            figsize: Figure size
        """
        plt.figure(figsize=figsize)
        
        # Plot historical data
        plt.plot(historical_data.index, historical_data.values, label='Historical Data', color='blue', linewidth=2)
        
        # Create future dates
        last_date = historical_data.index[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), 
                                   periods=len(predictions['hybrid_predictions']), freq='D')
        
        # Plot predictions
        plt.plot(future_dates, predictions['hybrid_predictions'], 
                label='Hybrid Forecast', color='red', linewidth=2, linestyle='-')
        plt.plot(future_dates, predictions['arima_predictions'], 
                label='ARIMA Forecast', color='green', linewidth=1, linestyle='--', alpha=0.7)
        plt.plot(future_dates, predictions['lstm_predictions'], 
                label='LSTM Forecast', color='orange', linewidth=1, linestyle='--', alpha=0.7)
        
        # Plot confidence intervals if available
        if 'confidence_intervals' in predictions:
            plt.fill_between(
                future_dates,
                predictions['confidence_intervals']['lower'],
                predictions['confidence_intervals']['upper'],
                alpha=0.3,
                color='red',
                label='95% Confidence Interval'
            )
        
        plt.title(title)
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def save_model(self, filepath_prefix: str) -> None:
        """
        Save hybrid model components
        
        Args:
            filepath_prefix: Prefix for model file paths
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        # Save ARIMA model
        arima_filepath = f"{filepath_prefix}_arima.pkl"
        self.arima_model.save_model(arima_filepath)
        
        # Save LSTM model
        lstm_filepath = f"{filepath_prefix}_lstm.h5"
        self.lstm_model.save_model(lstm_filepath)
        
        # Save hybrid model information
        hybrid_info = {
            'combination_method': self.combination_method,
            'model_weights': self.model_weights,
            'individual_performances': self.individual_performances,
            'hybrid_performance': self.hybrid_performance,
            'arima_order': self.arima_order,
            'lstm_sequence_length': self.lstm_sequence_length,
            'lstm_hidden_units': self.lstm_hidden_units
        }
        
        if self.combination_model is not None:
            hybrid_info['combination_model'] = self.combination_model
        
        hybrid_filepath = f"{filepath_prefix}_hybrid.pkl"
        with open(hybrid_filepath, 'wb') as f:
            pickle.dump(hybrid_info, f)
        
        logger.info(f"Hybrid model saved with prefix {filepath_prefix}")
    
    def load_model(self, filepath_prefix: str) -> None:
        """
        Load hybrid model components
        
        Args:
            filepath_prefix: Prefix for model file paths
        """
        # Load ARIMA model
        arima_filepath = f"{filepath_prefix}_arima.pkl"
        self.arima_model.load_model(arima_filepath)
        
        # Load LSTM model
        lstm_filepath = f"{filepath_prefix}_lstm.h5"
        self.lstm_model.load_model(lstm_filepath)
        
        # Load hybrid model information
        hybrid_filepath = f"{filepath_prefix}_hybrid.pkl"
        with open(hybrid_filepath, 'rb') as f:
            hybrid_info = pickle.load(f)
        
        self.combination_method = hybrid_info['combination_method']
        self.model_weights = hybrid_info['model_weights']
        self.individual_performances = hybrid_info['individual_performances']
        self.hybrid_performance = hybrid_info['hybrid_performance']
        self.arima_order = hybrid_info['arima_order']
        self.lstm_sequence_length = hybrid_info['lstm_sequence_length']
        self.lstm_hidden_units = hybrid_info['lstm_hidden_units']
        
        if 'combination_model' in hybrid_info:
            self.combination_model = hybrid_info['combination_model']
        
        self.is_fitted = True
        
        logger.info(f"Hybrid model loaded from prefix {filepath_prefix}")

# Example usage
if __name__ == "__main__":
    # This would typically be used with actual stock data
    model = HybridModel()
    print("Hybrid model initialized successfully")
