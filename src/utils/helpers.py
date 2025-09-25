"""
Helper utilities for the stock forecasting system
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime, timedelta
import json
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_ticker(ticker: str) -> bool:
    """
    Validate stock ticker format
    
    Args:
        ticker: Stock ticker symbol
        
    Returns:
        True if valid, False otherwise
    """
    if not ticker or not isinstance(ticker, str):
        return False
    
    # Basic validation: 1-5 uppercase letters
    ticker = ticker.upper().strip()
    if not ticker.isalpha() or len(ticker) > 5:
        return False
    
    return True

def calculate_returns(prices: pd.Series, periods: List[int] = [1, 5, 10, 20]) -> Dict[str, float]:
    """
    Calculate returns for different periods
    
    Args:
        prices: Price series
        periods: List of periods to calculate returns for
        
    Returns:
        Dictionary with returns for each period
    """
    returns = {}
    
    for period in periods:
        if len(prices) > period:
            returns[f'return_{period}d'] = (prices.iloc[-1] / prices.iloc[-period-1]) - 1
    
    return returns

def calculate_volatility(prices: pd.Series, window: int = 20) -> float:
    """
    Calculate rolling volatility
    
    Args:
        prices: Price series
        window: Rolling window size
        
    Returns:
        Volatility value
    """
    if len(prices) < window:
        return 0.0
    
    returns = prices.pct_change().dropna()
    volatility = returns.tail(window).std() * np.sqrt(252)  # Annualized
    
    return volatility

def detect_trend(prices: pd.Series, window: int = 20) -> str:
    """
    Detect trend direction
    
    Args:
        prices: Price series
        window: Window size for trend detection
        
    Returns:
        Trend direction: 'uptrend', 'downtrend', or 'sideways'
    """
    if len(prices) < window:
        return 'insufficient_data'
    
    recent_prices = prices.tail(window)
    
    # Calculate slope using linear regression
    x = np.arange(len(recent_prices))
    y = recent_prices.values
    
    slope = np.polyfit(x, y, 1)[0]
    
    # Normalize slope by price level
    normalized_slope = slope / recent_prices.mean()
    
    if normalized_slope > 0.001:
        return 'uptrend'
    elif normalized_slope < -0.001:
        return 'downtrend'
    else:
        return 'sideways'

def calculate_support_resistance(prices: pd.Series, window: int = 50) -> Tuple[float, float]:
    """
    Calculate support and resistance levels
    
    Args:
        prices: Price series
        window: Window size for calculation
        
    Returns:
        Tuple of (support_level, resistance_level)
    """
    if len(prices) < window:
        return prices.min(), prices.max()
    
    recent_prices = prices.tail(window)
    
    support_level = recent_prices.min()
    resistance_level = recent_prices.max()
    
    return support_level, resistance_level

def format_currency(amount: float, currency: str = 'USD') -> str:
    """
    Format currency amount
    
    Args:
        amount: Amount to format
        currency: Currency code
        
    Returns:
        Formatted currency string
    """
    if currency == 'USD':
        return f"${amount:,.2f}"
    else:
        return f"{amount:,.2f} {currency}"

def format_percentage(value: float, decimals: int = 2) -> str:
    """
    Format percentage value
    
    Args:
        value: Value to format (0-1 or 0-100)
        decimals: Number of decimal places
        
    Returns:
        Formatted percentage string
    """
    # Assume value is between 0-1 if less than 1
    if abs(value) < 1:
        value *= 100
    
    return f"{value:.{decimals}f}%"

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safe division that handles zero denominator
    
    Args:
        numerator: Numerator
        denominator: Denominator
        default: Default value if denominator is zero
        
    Returns:
        Division result or default value
    """
    if denominator == 0 or np.isnan(denominator):
        return default
    
    return numerator / denominator

def create_date_range(start_date: str, end_date: str, freq: str = 'D') -> pd.DatetimeIndex:
    """
    Create date range
    
    Args:
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
        freq: Frequency string
        
    Returns:
        DatetimeIndex
    """
    return pd.date_range(start=start_date, end=end_date, freq=freq)

def calculate_moving_average(prices: pd.Series, window: int) -> pd.Series:
    """
    Calculate moving average
    
    Args:
        prices: Price series
        window: Window size
        
    Returns:
        Moving average series
    """
    return prices.rolling(window=window).mean()

def calculate_ema(prices: pd.Series, span: int) -> pd.Series:
    """
    Calculate exponential moving average
    
    Args:
        prices: Price series
        span: Span parameter
        
    Returns:
        EMA series
    """
    return prices.ewm(span=span).mean()

def calculate_bollinger_bands(prices: pd.Series, window: int = 20, std_dev: int = 2) -> Dict[str, pd.Series]:
    """
    Calculate Bollinger Bands
    
    Args:
        prices: Price series
        window: Window size
        std_dev: Standard deviation multiplier
        
    Returns:
        Dictionary with upper, middle, lower bands
    """
    middle_band = calculate_moving_average(prices, window)
    std = prices.rolling(window=window).std()
    
    upper_band = middle_band + (std * std_dev)
    lower_band = middle_band - (std * std_dev)
    
    return {
        'upper': upper_band,
        'middle': middle_band,
        'lower': lower_band
    }

def calculate_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """
    Calculate RSI (Relative Strength Index)
    
    Args:
        prices: Price series
        window: Window size
        
    Returns:
        RSI series
    """
    delta = prices.diff()
    
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi

def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
    """
    Calculate MACD
    
    Args:
        prices: Price series
        fast: Fast EMA period
        slow: Slow EMA period
        signal: Signal line period
        
    Returns:
        Dictionary with MACD, signal, and histogram
    """
    ema_fast = calculate_ema(prices, fast)
    ema_slow = calculate_ema(prices, slow)
    
    macd_line = ema_fast - ema_slow
    signal_line = calculate_ema(macd_line, signal)
    histogram = macd_line - signal_line
    
    return {
        'macd': macd_line,
        'signal': signal_line,
        'histogram': histogram
    }

def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from JSON file
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Error loading configuration: {e}")
        return {}

def save_config(config: Dict[str, Any], config_path: str) -> bool:
    """
    Save configuration to JSON file
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
        
    Returns:
        True if successful, False otherwise
    """
    try:
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f"Configuration saved to {config_path}")
        return True
    except Exception as e:
        logger.error(f"Error saving configuration: {e}")
        return False

def ensure_directory(directory_path: str) -> bool:
    """
    Ensure directory exists
    
    Args:
        directory_path: Path to directory
        
    Returns:
        True if directory exists or was created, False otherwise
    """
    try:
        if not os.path.exists(directory_path):
            os.makedirs(directory_path)
            logger.info(f"Created directory: {directory_path}")
        return True
    except Exception as e:
        logger.error(f"Error creating directory {directory_path}: {e}")
        return False

def get_market_status() -> Dict[str, Any]:
    """
    Get current market status
    
    Returns:
        Dictionary with market status information
    """
    now = datetime.now()
    
    # Simple market hours check (9:30 AM - 4:00 PM EST, Monday-Friday)
    is_weekday = now.weekday() < 5
    market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
    
    is_market_hours = market_open <= now <= market_close
    
    status = {
        'is_market_open': is_weekday and is_market_hours,
        'current_time': now.strftime('%Y-%m-%d %H:%M:%S'),
        'market_status': 'OPEN' if is_weekday and is_market_hours else 'CLOSED',
        'next_open': 'Monday 9:30 AM' if not is_weekday else 'Tomorrow 9:30 AM' if not is_market_hours else 'Already Open'
    }
    
    return status

def validate_date_format(date_string: str) -> bool:
    """
    Validate date string format (YYYY-MM-DD)
    
    Args:
        date_string: Date string to validate
        
    Returns:
        True if valid format, False otherwise
    """
    try:
        datetime.strptime(date_string, '%Y-%m-%d')
        return True
    except ValueError:
        return False

def days_between_dates(date1: str, date2: str) -> int:
    """
    Calculate days between two dates
    
    Args:
        date1: First date string (YYYY-MM-DD)
        date2: Second date string (YYYY-MM-DD)
        
    Returns:
        Number of days between dates
    """
    try:
        date1_obj = datetime.strptime(date1, '%Y-%m-%d')
        date2_obj = datetime.strptime(date2, '%Y-%m-%d')
        return abs((date2_obj - date1_obj).days)
    except ValueError:
        return 0

# Example usage
if __name__ == "__main__":
    # Test helper functions
    print("Helper functions loaded successfully")
    
    # Test ticker validation
    print(f"AAPL valid: {validate_ticker('AAPL')}")
    print(f"INVALID valid: {validate_ticker('INVALID123')}")
    
    # Test market status
    status = get_market_status()
    print(f"Market status: {status}")
