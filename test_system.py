"""
Test script for the Stock Price Forecasting with CBR system
Demonstrates the complete workflow
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Add src to path
sys.path.append('src')

from data.collectors.stock_data_collector import StockDataCollector
from data.preprocessors.data_preprocessor import DataPreprocessor
from models.hybrid_model import HybridModel
from cbr.case_database import CaseDatabase, StockCase
from cbr.similarity_engine import SimilarityEngine, SimilarityMethod
from cbr.query_processor import QueryProcessor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_data_collection():
    """Test data collection functionality"""
    logger.info("=== Testing Data Collection ===")
    
    try:
        collector = StockDataCollector()
        
        # Test with Apple stock
        data = collector.get_stock_data("AAPL", period="6mo")
        
        logger.info(f"Collected {len(data)} records for AAPL")
        logger.info(f"Date range: {data.index[0]} to {data.index[-1]}")
        logger.info(f"Columns: {list(data.columns)}")
        
        # Save sample data
        collector.save_data(data, "AAPL", "test_aapl_data.csv")
        
        return data
        
    except Exception as e:
        logger.error(f"Data collection test failed: {e}")
        return None

def test_data_preprocessing(data):
    """Test data preprocessing functionality"""
    logger.info("=== Testing Data Preprocessing ===")
    
    if data is None:
        logger.error("No data available for preprocessing test")
        return None, None, None
    
    try:
        preprocessor = DataPreprocessor()
        
        # Prepare data for models
        arima_data = preprocessor.prepare_arima_data(data)
        lstm_X, lstm_y, scaler_info = preprocessor.prepare_lstm_data(data)
        
        logger.info(f"ARIMA data: {len(arima_data)} observations")
        logger.info(f"LSTM data: {lstm_X.shape} features, {lstm_y.shape} targets")
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
            lstm_X, lstm_y, test_size=0.2, validation_size=0.1
        )
        
        logger.info(f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return (X_train, X_val, X_test, y_train, y_val, y_test), arima_data, scaler_info
        
    except Exception as e:
        logger.error(f"Data preprocessing test failed: {e}")
        return None, None, None

def test_hybrid_model(data_split, arima_data, scaler_info):
    """Test hybrid model functionality"""
    logger.info("=== Testing Hybrid Model ===")
    
    if data_split is None or arima_data is None:
        logger.error("No data available for model test")
        return None
    
    try:
        X_train, X_val, X_test, y_train, y_val, y_test = data_split
        
        # Initialize and train model
        model = HybridModel()
        model.fit(arima_data, X_train, y_train, X_val, y_val, epochs=10, batch_size=32)
        
        logger.info("Hybrid model trained successfully")
        
        # Make predictions
        predictions = model.predict(steps=5, arima_data=arima_data, lstm_last_sequence=X_test[-1])
        
        logger.info(f"Predictions made: {len(predictions['hybrid_predictions'])} steps")
        logger.info(f"Hybrid prediction: {predictions['hybrid_predictions'][0]:.2f}")
        logger.info(f"ARIMA prediction: {predictions['arima_predictions'][0]:.2f}")
        logger.info(f"LSTM prediction: {predictions['lstm_predictions'][0]:.2f}")
        
        return predictions
        
    except Exception as e:
        logger.error(f"Hybrid model test failed: {e}")
        return None

def test_cbr_system(data, predictions):
    """Test Case-Based Reasoning system"""
    logger.info("=== Testing CBR System ===")
    
    try:
        # Initialize CBR components
        case_db = CaseDatabase("test_cbr.db")
        similarity_engine = SimilarityEngine(SimilarityMethod.COMBINED)
        query_processor = QueryProcessor()
        
        # Test query processing
        test_query = "What's the forecast for Apple stock? Should I buy now?"
        query_features = query_processor.process_query(test_query)
        
        logger.info(f"Query processed - Intent: {query_features.intent}")
        logger.info(f"Time horizon: {query_features.time_horizon}")
        logger.info(f"Sentiment: {query_features.sentiment:.2f}")
        
        # Create case features
        case_query_features = query_processor.create_case_query_features(query_features)
        
        # Create a sample case
        sample_case = StockCase(
            case_id=case_db.generate_case_id("AAPL", test_query, datetime.now().strftime('%Y-%m-%d')),
            ticker="AAPL",
            date=datetime.now().strftime('%Y-%m-%d'),
            query=test_query,
            query_features=case_query_features,
            market_conditions={
                'trend': 'bullish',
                'volatility': 'medium',
                'volume_trend': 'increasing'
            },
            technical_indicators={
                'RSI': 65.5,
                'MACD': 1.2,
                'SMA_20': 150.0
            },
            arima_prediction=predictions['arima_predictions'][0] if predictions else 150.0,
            lstm_prediction=predictions['lstm_predictions'][0] if predictions else 152.0,
            hybrid_prediction=predictions['hybrid_predictions'][0] if predictions else 151.0,
            confidence_score=0.85,
            recommendation="BUY",
            reasoning="Strong upward trend with positive technical indicators and good model agreement"
        )
        
        # Add case to database
        case_id = case_db.add_case(sample_case)
        logger.info(f"Case added to database: {case_id}")
        
        # Test similarity search
        similar_cases = case_db.find_similar_cases(case_query_features, limit=5, min_similarity=0.5)
        logger.info(f"Found {len(similar_cases)} similar cases")
        
        # Get database statistics
        stats = case_db.get_database_stats()
        logger.info(f"Database stats: {stats}")
        
        return case_db, similarity_engine, query_processor
        
    except Exception as e:
        logger.error(f"CBR system test failed: {e}")
        return None, None, None

def test_complete_workflow():
    """Test the complete workflow"""
    logger.info("=== Testing Complete Workflow ===")
    
    try:
        # Step 1: Data Collection
        data = test_data_collection()
        if data is None:
            return False
        
        # Step 2: Data Preprocessing
        data_split, arima_data, scaler_info = test_data_preprocessing(data)
        if data_split is None:
            return False
        
        # Step 3: Model Training and Prediction
        predictions = test_hybrid_model(data_split, arima_data, scaler_info)
        if predictions is None:
            return False
        
        # Step 4: CBR System
        case_db, similarity_engine, query_processor = test_cbr_system(data, predictions)
        if case_db is None:
            return False
        
        logger.info("=== All Tests Completed Successfully ===")
        return True
        
    except Exception as e:
        logger.error(f"Complete workflow test failed: {e}")
        return False

def demo_system():
    """Demonstrate the system with sample queries"""
    logger.info("=== System Demo ===")
    
    # Sample queries for demonstration
    demo_queries = [
        "What's the forecast for Apple stock in the next week?",
        "Should I buy Tesla stock now?",
        "How is Microsoft performing compared to historical trends?",
        "What's the technical analysis for Google stock?"
    ]
    
    try:
        query_processor = QueryProcessor()
        
        for query in demo_queries:
            logger.info(f"\nProcessing query: '{query}'")
            
            # Process query
            features = query_processor.process_query(query)
            
            logger.info(f"  Intent: {features.intent}")
            logger.info(f"  Time horizon: {features.time_horizon}")
            logger.info(f"  Sentiment: {features.sentiment:.2f}")
            logger.info(f"  Keywords: {features.keywords}")
            logger.info(f"  Technical terms: {features.technical_terms}")
            
    except Exception as e:
        logger.error(f"Demo failed: {e}")

def main():
    """Main test function"""
    logger.info("Starting Stock Price Forecasting with CBR System Tests")
    logger.info("=" * 60)
    
    # Run tests
    success = test_complete_workflow()
    
    if success:
        logger.info("✅ All tests passed successfully!")
        
        # Run demo
        demo_system()
        
        logger.info("\n" + "=" * 60)
        logger.info("System is ready to use!")
        logger.info("To start the web interface, run: python src/api/main.py")
        
    else:
        logger.error("❌ Some tests failed. Please check the errors above.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
