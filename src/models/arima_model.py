"""
ARIMA Model for Stock Price Forecasting
Implements AutoRegressive Integrated Moving Average model for time series prediction
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib.pyplot as plt
import logging
from typing import Tuple, Optional, Dict, List
import warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pickle
import os

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ARIMAModel:
    """
    ARIMA model for stock price forecasting
    """
    
    def __init__(self, order: Optional[Tuple[int, int, int]] = None):
        """
        Initialize ARIMA model
        
        Args:
            order: ARIMA order (p, d, q). If None, will be determined automatically
        """
        self.order = order
        self.model = None
        self.fitted_model = None
        self.is_fitted = False
        self.stationarity_test_results = {}
        self.model_diagnostics = {}
        
    def check_stationarity(self, series: pd.Series) -> Dict:
        """
        Check stationarity of time series using ADF and KPSS tests
        
        Args:
            series: Time series to test
            
        Returns:
            Dictionary with test results
        """
        logger.info("Checking stationarity of time series")
        
        # ADF Test
        adf_result = adfuller(series.dropna())
        
        # KPSS Test
        kpss_result = kpss(series.dropna(), regression='c')
        
        results = {
            'adf_statistic': adf_result[0],
            'adf_pvalue': adf_result[1],
            'adf_critical_values': adf_result[4],
            'adf_stationary': adf_result[1] < 0.05,
            'kpss_statistic': kpss_result[0],
            'kpss_pvalue': kpss_result[1],
            'kpss_critical_values': kpss_result[3],
            'kpss_stationary': kpss_result[1] > 0.05
        }
        
        self.stationarity_test_results = results
        
        logger.info(f"ADF Test - Statistic: {results['adf_statistic']:.4f}, "
                   f"P-value: {results['adf_pvalue']:.4f}, "
                   f"Stationary: {results['adf_stationary']}")
        
        logger.info(f"KPSS Test - Statistic: {results['kpss_statistic']:.4f}, "
                   f"P-value: {results['kpss_pvalue']:.4f}, "
                   f"Stationary: {results['kpss_stationary']}")
        
        return results
    
    def make_stationary(self, series: pd.Series, max_diff: int = 3) -> Tuple[pd.Series, int]:
        """
        Make time series stationary by differencing
        
        Args:
            series: Time series to make stationary
            max_diff: Maximum number of differences to try
            
        Returns:
            Tuple of (stationary series, number of differences applied)
        """
        logger.info("Making time series stationary")
        
        diff_count = 0
        current_series = series.copy()
        
        for i in range(max_diff + 1):
            # Check stationarity
            adf_stat, adf_pvalue, _, _, _, _ = adfuller(current_series.dropna())
            
            if adf_pvalue < 0.05:  # Stationary
                logger.info(f"Series is stationary after {diff_count} differences")
                break
            
            if i < max_diff:
                current_series = current_series.diff()
                diff_count += 1
                logger.info(f"Applied difference {diff_count}")
        
        return current_series, diff_count
    
    def find_optimal_order(
        self, 
        series: pd.Series, 
        max_p: int = 5, 
        max_d: int = 2, 
        max_q: int = 5
    ) -> Tuple[int, int, int]:
        """
        Find optimal ARIMA order using AIC criterion
        
        Args:
            series: Time series data
            max_p: Maximum autoregressive order
            max_d: Maximum differencing order
            max_q: Maximum moving average order
            
        Returns:
            Optimal ARIMA order (p, d, q)
        """
        logger.info("Finding optimal ARIMA order")
        
        best_aic = float('inf')
        best_order = (0, 0, 0)
        
        # First, determine differencing order
        stationary_series, d = self.make_stationary(series, max_d)
        
        # Grid search for optimal p and q
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    model = ARIMA(series, order=(p, d, q))
                    fitted_model = model.fit()
                    
                    if fitted_model.aic < best_aic:
                        best_aic = fitted_model.aic
                        best_order = (p, d, q)
                        
                except Exception as e:
                    logger.debug(f"Failed to fit ARIMA({p}, {d}, {q}): {str(e)}")
                    continue
        
        logger.info(f"Optimal ARIMA order: {best_order} (AIC: {best_aic:.2f})")
        
        return best_order
    
    def fit(self, series: pd.Series, order: Optional[Tuple[int, int, int]] = None) -> None:
        """
        Fit ARIMA model to time series data
        
        Args:
            series: Time series data
            order: ARIMA order. If None, will be determined automatically
        """
        logger.info("Fitting ARIMA model")
        
        # Determine order if not provided
        if order is None:
            if self.order is None:
                order = self.find_optimal_order(series)
            else:
                order = self.order
        else:
            self.order = order
        
        # Create and fit model
        self.model = ARIMA(series, order=order)
        self.fitted_model = self.model.fit()
        self.is_fitted = True
        
        # Store model diagnostics
        self.model_diagnostics = {
            'aic': self.fitted_model.aic,
            'bic': self.fitted_model.bic,
            'hqic': self.fitted_model.hqic,
            'log_likelihood': self.fitted_model.llf,
            'order': order
        }
        
        logger.info(f"ARIMA model fitted successfully with order {order}")
        logger.info(f"AIC: {self.fitted_model.aic:.2f}, BIC: {self.fitted_model.bic:.2f}")
    
    def predict(self, steps: int, confidence_intervals: bool = True) -> Dict:
        """
        Make predictions using fitted ARIMA model
        
        Args:
            steps: Number of steps ahead to predict
            confidence_intervals: Whether to include confidence intervals
            
        Returns:
            Dictionary with predictions and optional confidence intervals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        logger.info(f"Making {steps} step ahead predictions")
        
        # Make predictions
        forecast = self.fitted_model.forecast(steps=steps)
        
        if confidence_intervals:
            # Get confidence intervals
            conf_int = self.fitted_model.get_forecast(steps=steps).conf_int()
            
            result = {
                'predictions': forecast,
                'confidence_intervals': {
                    'lower': conf_int.iloc[:, 0].values,
                    'upper': conf_int.iloc[:, 1].values
                }
            }
        else:
            result = {
                'predictions': forecast
            }
        
        logger.info("Predictions completed")
        return result
    
    def evaluate(self, test_data: pd.Series, predictions: np.ndarray) -> Dict:
        """
        Evaluate model performance
        
        Args:
            test_data: Actual test data
            predictions: Model predictions
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Calculate metrics
        mse = mean_squared_error(test_data, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(test_data, predictions)
        mape = np.mean(np.abs((test_data - predictions) / test_data)) * 100
        
        metrics = {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape
        }
        
        logger.info(f"Model evaluation - RMSE: {rmse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.2f}%")
        
        return metrics
    
    def plot_diagnostics(self, figsize: Tuple[int, int] = (12, 8)) -> None:
        """
        Plot model diagnostics
        
        Args:
            figsize: Figure size for plots
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before plotting diagnostics")
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Residuals
        residuals = self.fitted_model.resid
        axes[0, 0].plot(residuals)
        axes[0, 0].set_title('Residuals')
        axes[0, 0].set_ylabel('Residuals')
        
        # Residuals histogram
        axes[0, 1].hist(residuals, bins=30, alpha=0.7)
        axes[0, 1].set_title('Residuals Distribution')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Frequency')
        
        # ACF of residuals
        plot_acf(residuals, ax=axes[1, 0], lags=40)
        axes[1, 0].set_title('ACF of Residuals')
        
        # PACF of residuals
        plot_pacf(residuals, ax=axes[1, 1], lags=40)
        axes[1, 1].set_title('PACF of Residuals')
        
        plt.tight_layout()
        plt.show()
    
    def plot_forecast(
        self, 
        historical_data: pd.Series, 
        predictions: np.ndarray,
        confidence_intervals: Optional[Dict] = None,
        title: str = "ARIMA Forecast",
        figsize: Tuple[int, int] = (12, 6)
    ) -> None:
        """
        Plot historical data and forecasts
        
        Args:
            historical_data: Historical time series data
            predictions: Forecast predictions
            confidence_intervals: Optional confidence intervals
            title: Plot title
            figsize: Figure size
        """
        plt.figure(figsize=figsize)
        
        # Plot historical data
        plt.plot(historical_data.index, historical_data.values, label='Historical Data', color='blue')
        
        # Create future dates for predictions
        last_date = historical_data.index[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=len(predictions), freq='D')
        
        # Plot predictions
        plt.plot(future_dates, predictions, label='Forecast', color='red', linestyle='--')
        
        # Plot confidence intervals if available
        if confidence_intervals is not None:
            plt.fill_between(
                future_dates,
                confidence_intervals['lower'],
                confidence_intervals['upper'],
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
    
    def save_model(self, filepath: str) -> None:
        """
        Save fitted model to file
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'fitted_model': self.fitted_model,
            'order': self.order,
            'model_diagnostics': self.model_diagnostics,
            'stationarity_test_results': self.stationarity_test_results
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load fitted model from file
        
        Args:
            filepath: Path to load the model from
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.fitted_model = model_data['fitted_model']
        self.order = model_data['order']
        self.model_diagnostics = model_data['model_diagnostics']
        self.stationarity_test_results = model_data['stationarity_test_results']
        self.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_model_summary(self) -> str:
        """
        Get model summary
        
        Returns:
            Model summary string
        """
        if not self.is_fitted:
            return "Model not fitted yet"
        
        return self.fitted_model.summary()

# Example usage
if __name__ == "__main__":
    # This would typically be used with actual stock data
    model = ARIMAModel()
    print("ARIMA model initialized successfully")
