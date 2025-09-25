"""
LSTM Model for Stock Price Forecasting
Implements Long Short-Term Memory neural network for time series prediction
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import logging
from typing import Tuple, Optional, Dict, List
import warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LSTMModel:
    """
    LSTM model for stock price forecasting
    """
    
    def __init__(
        self,
        sequence_length: int = 60,
        n_features: int = 1,
        hidden_units: List[int] = [50, 50],
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001
    ):
        """
        Initialize LSTM model
        
        Args:
            sequence_length: Number of time steps to look back
            n_features: Number of features
            hidden_units: List of hidden units for each LSTM layer
            dropout_rate: Dropout rate for regularization
            learning_rate: Learning rate for optimizer
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.hidden_units = hidden_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        
        self.model = None
        self.is_fitted = False
        self.history = None
        self.scaler_info = None
        
        # Set random seeds for reproducibility
        tf.random.set_seed(42)
        np.random.seed(42)
    
    def build_model(self) -> Sequential:
        """
        Build LSTM model architecture
        
        Returns:
            Compiled Keras model
        """
        logger.info("Building LSTM model architecture")
        
        model = Sequential()
        
        # First LSTM layer
        model.add(LSTM(
            units=self.hidden_units[0],
            return_sequences=True,
            input_shape=(self.sequence_length, self.n_features)
        ))
        model.add(BatchNormalization())
        model.add(Dropout(self.dropout_rate))
        
        # Additional LSTM layers
        for units in self.hidden_units[1:]:
            model.add(LSTM(
                units=units,
                return_sequences=True
            ))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate))
        
        # Final LSTM layer (no return sequences)
        model.add(LSTM(
            units=self.hidden_units[-1],
            return_sequences=False
        ))
        model.add(BatchNormalization())
        model.add(Dropout(self.dropout_rate))
        
        # Dense layers
        model.add(Dense(units=25, activation='relu'))
        model.add(Dropout(self.dropout_rate))
        
        # Output layer
        model.add(Dense(units=1, activation='linear'))
        
        # Compile model
        optimizer = Adam(learning_rate=self.learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        self.model = model
        
        logger.info("LSTM model built successfully")
        logger.info(f"Model parameters: {model.count_params()}")
        
        return model
    
    def prepare_data(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        scaler_info: Dict
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for LSTM training
        
        Args:
            X: Feature data
            y: Target data
            scaler_info: Scaler information
            
        Returns:
            Prepared X and y arrays
        """
        logger.info("Preparing data for LSTM training")
        
        # Store scaler info for later use
        self.scaler_info = scaler_info
        
        # Update model parameters based on data
        self.n_features = X.shape[2]
        
        # Build model if not already built
        if self.model is None:
            self.build_model()
        
        logger.info(f"Data prepared: {X.shape[0]} samples, {X.shape[1]} timesteps, {X.shape[2]} features")
        
        return X, y
    
    def fit(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: int = 1
    ) -> Dict:
        """
        Train LSTM model
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        logger.info("Training LSTM model")
        
        # Build model if not already built
        if self.model is None:
            self.build_model()
        
        # Define callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=20,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        else:
            validation_data = None
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose,
            shuffle=False  # Important for time series data
        )
        
        self.is_fitted = True
        
        logger.info("LSTM model training completed")
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using fitted model
        
        Args:
            X: Input data for prediction
            
        Returns:
            Predictions array
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        logger.info("Making predictions with LSTM model")
        
        predictions = self.model.predict(X, verbose=0)
        
        logger.info(f"Predictions completed: {len(predictions)} predictions")
        
        return predictions
    
    def predict_future(
        self, 
        last_sequence: np.ndarray, 
        steps: int
    ) -> np.ndarray:
        """
        Predict future values recursively
        
        Args:
            last_sequence: Last sequence of historical data
            steps: Number of steps to predict ahead
            
        Returns:
            Future predictions array
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        logger.info(f"Making {steps} step ahead predictions")
        
        predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(steps):
            # Make prediction for next step
            next_pred = self.model.predict(current_sequence.reshape(1, self.sequence_length, self.n_features), verbose=0)
            predictions.append(next_pred[0, 0])
            
            # Update sequence: remove first element, add prediction
            current_sequence = np.append(current_sequence[1:], next_pred, axis=0)
        
        return np.array(predictions)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate model performance
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        # Make predictions
        predictions = self.predict(X_test)
        
        # Inverse transform if scaler is available
        if self.scaler_info is not None and 'target_scaler' in self.scaler_info:
            target_scaler = self.scaler_info['target_scaler']
            y_test_original = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            predictions_original = target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
        else:
            y_test_original = y_test.flatten()
            predictions_original = predictions.flatten()
        
        # Calculate metrics
        mse = mean_squared_error(y_test_original, predictions_original)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_original, predictions_original)
        mape = np.mean(np.abs((y_test_original - predictions_original) / y_test_original)) * 100
        
        metrics = {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape
        }
        
        logger.info(f"Model evaluation - RMSE: {rmse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.2f}%")
        
        return metrics
    
    def plot_training_history(self, figsize: Tuple[int, int] = (12, 4)) -> None:
        """
        Plot training history
        
        Args:
            figsize: Figure size
        """
        if self.history is None:
            raise ValueError("No training history available")
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        if 'val_loss' in self.history.history:
            axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # MAE
        axes[1].plot(self.history.history['mae'], label='Training MAE')
        if 'val_mae' in self.history.history:
            axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
        axes[1].set_title('Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True)
        
        # MAPE
        axes[2].plot(self.history.history['mape'], label='Training MAPE')
        if 'val_mape' in self.history.history:
            axes[2].plot(self.history.history['val_mape'], label='Validation MAPE')
        axes[2].set_title('Model MAPE')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('MAPE')
        axes[2].legend()
        axes[2].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def plot_predictions(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        title: str = "LSTM Predictions vs Actual",
        figsize: Tuple[int, int] = (12, 6)
    ) -> None:
        """
        Plot predictions vs actual values
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            title: Plot title
            figsize: Figure size
        """
        plt.figure(figsize=figsize)
        
        # Inverse transform if scaler is available
        if self.scaler_info is not None and 'target_scaler' in self.scaler_info:
            target_scaler = self.scaler_info['target_scaler']
            y_true_original = target_scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()
            y_pred_original = target_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
        else:
            y_true_original = y_true.flatten()
            y_pred_original = y_pred.flatten()
        
        plt.plot(y_true_original, label='Actual', alpha=0.7)
        plt.plot(y_pred_original, label='Predicted', alpha=0.7)
        plt.title(title)
        plt.xlabel('Time')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def save_model(self, filepath: str) -> None:
        """
        Save model to file
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        # Save the model
        self.model.save(filepath)
        
        # Save additional information
        info_filepath = filepath.replace('.h5', '_info.npz')
        np.savez(
            info_filepath,
            sequence_length=self.sequence_length,
            n_features=self.n_features,
            hidden_units=self.hidden_units,
            dropout_rate=self.dropout_rate,
            learning_rate=self.learning_rate
        )
        
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load model from file
        
        Args:
            filepath: Path to load the model from
        """
        # Load the model
        self.model = tf.keras.models.load_model(filepath)
        
        # Load additional information
        info_filepath = filepath.replace('.h5', '_info.npz')
        if os.path.exists(info_filepath):
            info = np.load(info_filepath, allow_pickle=True)
            self.sequence_length = int(info['sequence_length'])
            self.n_features = int(info['n_features'])
            self.hidden_units = info['hidden_units'].tolist()
            self.dropout_rate = float(info['dropout_rate'])
            self.learning_rate = float(info['learning_rate'])
        
        self.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_model_summary(self) -> str:
        """
        Get model summary
        
        Returns:
            Model summary string
        """
        if self.model is None:
            return "Model not built yet"
        
        return self.model.summary()

# Example usage
if __name__ == "__main__":
    # This would typically be used with actual stock data
    model = LSTMModel()
    print("LSTM model initialized successfully")
