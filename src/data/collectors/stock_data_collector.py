"""
Stock Data Collector using Yahoo Finance API
Collects historical stock data for forecasting models
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Tuple
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StockDataCollector:
    """
    Collects stock data from Yahoo Finance API
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the stock data collector
        
        Args:
            data_dir: Directory to save collected data
        """
        self.data_dir = data_dir
        self.ensure_data_directory()
    
    def ensure_data_directory(self):
        """Ensure data directory exists"""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
    
    def get_stock_data(
        self, 
        ticker: str, 
        period: str = "1y", 
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch stock data for a given ticker
        
        Args:
            ticker: Stock symbol (e.g., 'AAPL', 'TSLA')
            period: Data period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            interval: Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')
        
        Returns:
            DataFrame with OHLCV data
        """
        try:
            logger.info(f"Fetching data for {ticker} with period {period}")
            
            # Create ticker object
            stock = yf.Ticker(ticker)
            
            # Fetch historical data
            data = stock.history(period=period, interval=interval)
            
            if data.empty:
                raise ValueError(f"No data found for ticker {ticker}")
            
            # Clean and format data
            data = self._clean_data(data)
            
            # Add technical indicators
            data = self._add_technical_indicators(data)
            
            logger.info(f"Successfully fetched {len(data)} records for {ticker}")
            return data
            
        except Exception as e:
            logger.error(f"Error fetching data for {ticker}: {str(e)}")
            raise
    
    def _clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and format the stock data
        
        Args:
            data: Raw stock data
            
        Returns:
            Cleaned DataFrame
        """
        # Remove timezone information
        data.index = data.index.tz_localize(None)
        
        # Ensure all required columns exist
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_columns:
            if col not in data.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Remove rows with NaN values
        data = data.dropna()
        
        # Sort by date
        data = data.sort_index()
        
        return data
    
    def _add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to the data
        
        Args:
            data: Stock data DataFrame
            
        Returns:
            DataFrame with technical indicators
        """
        # Simple Moving Averages
        data['SMA_5'] = data['Close'].rolling(window=5).mean()
        data['SMA_20'] = data['Close'].rolling(window=20).mean()
        data['SMA_50'] = data['Close'].rolling(window=50).mean()
        
        # Exponential Moving Averages
        data['EMA_12'] = data['Close'].ewm(span=12).mean()
        data['EMA_26'] = data['Close'].ewm(span=26).mean()
        
        # MACD
        data['MACD'] = data['EMA_12'] - data['EMA_26']
        data['MACD_Signal'] = data['MACD'].ewm(span=9).mean()
        data['MACD_Histogram'] = data['MACD'] - data['MACD_Signal']
        
        # RSI (Relative Strength Index)
        data['RSI'] = self._calculate_rsi(data['Close'])
        
        # Bollinger Bands
        data['BB_Middle'] = data['Close'].rolling(window=20).mean()
        bb_std = data['Close'].rolling(window=20).std()
        data['BB_Upper'] = data['BB_Middle'] + (bb_std * 2)
        data['BB_Lower'] = data['BB_Middle'] - (bb_std * 2)
        data['BB_Width'] = data['BB_Upper'] - data['BB_Lower']
        data['BB_Position'] = (data['Close'] - data['BB_Lower']) / (data['BB_Upper'] - data['BB_Lower'])
        
        # Price changes
        data['Price_Change'] = data['Close'].pct_change()
        data['Price_Change_5d'] = data['Close'].pct_change(periods=5)
        data['Price_Change_20d'] = data['Close'].pct_change(periods=20)
        
        # Volume indicators
        data['Volume_SMA'] = data['Volume'].rolling(window=20).mean()
        data['Volume_Ratio'] = data['Volume'] / data['Volume_SMA']
        
        return data
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """
        Calculate RSI (Relative Strength Index)
        
        Args:
            prices: Price series
            window: RSI calculation window
            
        Returns:
            RSI series
        """
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def save_data(self, data: pd.DataFrame, ticker: str, filename: Optional[str] = None):
        """
        Save stock data to CSV file
        
        Args:
            data: Stock data DataFrame
            ticker: Stock ticker symbol
            filename: Optional custom filename
        """
        if filename is None:
            filename = f"{ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        filepath = os.path.join(self.data_dir, filename)
        data.to_csv(filepath)
        logger.info(f"Data saved to {filepath}")
    
    def load_data(self, filename: str) -> pd.DataFrame:
        """
        Load stock data from CSV file
        
        Args:
            filename: CSV filename
            
        Returns:
            Stock data DataFrame
        """
        filepath = os.path.join(self.data_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Data file not found: {filepath}")
        
        data = pd.read_csv(filepath, index_col=0, parse_dates=True)
        logger.info(f"Data loaded from {filepath}")
        
        return data
    
    def get_multiple_stocks(
        self, 
        tickers: List[str], 
        period: str = "1y"
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple stocks
        
        Args:
            tickers: List of stock symbols
            period: Data period
            
        Returns:
            Dictionary with ticker as key and DataFrame as value
        """
        stock_data = {}
        
        for ticker in tickers:
            try:
                data = self.get_stock_data(ticker, period)
                stock_data[ticker] = data
                logger.info(f"Successfully collected data for {ticker}")
            except Exception as e:
                logger.error(f"Failed to collect data for {ticker}: {str(e)}")
                continue
        
        return stock_data
    
    def get_market_data(self) -> pd.DataFrame:
        """
        Fetch market indices data (S&P 500, NASDAQ, DOW)
        
        Returns:
            DataFrame with market indices data
        """
        market_indices = ['^GSPC', '^IXIC', '^DJI']  # S&P 500, NASDAQ, DOW
        market_names = ['SP500', 'NASDAQ', 'DOW']
        
        market_data = {}
        
        for idx, name in zip(market_indices, market_names):
            try:
                data = self.get_stock_data(idx, period="1y")
                # Use only Close prices for market data
                market_data[name] = data['Close']
            except Exception as e:
                logger.error(f"Failed to collect market data for {name}: {str(e)}")
                continue
        
        if market_data:
            return pd.DataFrame(market_data)
        else:
            raise ValueError("No market data could be collected")
    
    def validate_ticker(self, ticker: str) -> bool:
        """
        Validate if a ticker symbol exists
        
        Args:
            ticker: Stock symbol to validate
            
        Returns:
            True if ticker exists, False otherwise
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            return info is not None and len(info) > 0
        except:
            return False

# Example usage
if __name__ == "__main__":
    collector = StockDataCollector()
    
    # Test with a popular stock
    try:
        data = collector.get_stock_data("AAPL", period="6mo")
        print(f"Collected {len(data)} records for AAPL")
        print(data.head())
        print(data.columns.tolist())
        
        # Save the data
        collector.save_data(data, "AAPL")
        
    except Exception as e:
        print(f"Error: {e}")
