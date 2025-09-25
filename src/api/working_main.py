"""
Working Stock Price Forecasting with CBR - Bulletproof Version
"""

import os
import sys
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import traceback

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import pandas as pd
import numpy as np

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from data.collectors.stock_data_collector import StockDataCollector
from cbr.case_database import CaseDatabase, StockCase
from cbr.similarity_engine import SimilarityEngine, SimilarityMethod
from cbr.query_processor import QueryProcessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global variables for models
data_collector = None
case_database = None
similarity_engine = None
query_processor = None

def initialize_models():
    """Initialize all models and components"""
    global data_collector, case_database, similarity_engine, query_processor
    
    logger.info("Initializing models and components")
    
    try:
        # Initialize data components
        data_collector = StockDataCollector()
        
        # Initialize CBR components
        case_database = CaseDatabase()
        similarity_engine = SimilarityEngine(SimilarityMethod.COMBINED)
        query_processor = QueryProcessor()
        
        logger.info("All models initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error initializing models: {str(e)}")
        return False

# Simple HTML template that definitely works
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Stock Analysis with CBR</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #2c3e50;
            text-align: center;
            margin-bottom: 30px;
        }
        .form-group {
            margin-bottom: 20px;
        }
        label {
            display: block;
            margin-bottom: 5px;
            font-weight: bold;
            color: #34495e;
        }
        input, textarea, select {
            width: 100%;
            padding: 10px;
            border: 1px solid #ddd;
            border-radius: 5px;
            font-size: 16px;
            box-sizing: border-box;
        }
        button {
            background-color: #007bff;
            color: white;
            padding: 12px 24px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
            margin: 5px;
        }
        button:hover {
            background-color: #0056b3;
        }
        .result {
            margin-top: 30px;
            padding: 20px;
            border-radius: 5px;
            border-left: 4px solid #007bff;
            background-color: #f8f9fa;
        }
        .error {
            background-color: #f8d7da;
            color: #721c24;
            border-left-color: #dc3545;
        }
        .success {
            background-color: #d4edda;
            color: #155724;
            border-left-color: #28a745;
        }
        .loading {
            text-align: center;
            color: #6c757d;
        }
        .stock-info {
            background-color: #e9ecef;
            padding: 15px;
            border-radius: 5px;
            margin: 10px 0;
        }
        .case-item {
            background-color: white;
            margin: 10px 0;
            padding: 15px;
            border-radius: 5px;
            border-left: 4px solid #007bff;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>📈 Stock Analysis with CBR</h1>
        
        <div class="form-group">
            <label for="ticker">Stock Ticker:</label>
            <input type="text" id="ticker" placeholder="e.g., AAPL, TSLA, GOOGL" value="AAPL">
        </div>
        
        <div class="form-group">
            <label for="query">Your Question:</label>
            <textarea id="query" rows="3" placeholder="e.g., Should I buy Apple stock?">Should I buy Apple stock?</textarea>
        </div>
        
        <div class="form-group">
            <label for="period">Data Period:</label>
            <select id="period">
                <option value="1mo">1 Month</option>
                <option value="3mo" selected>3 Months</option>
                <option value="6mo">6 Months</option>
                <option value="1y">1 Year</option>
            </select>
        </div>
        
        <button onclick="analyzeStock()">🔮 Analyze Stock</button>
        <button onclick="clearResults()">🗑️ Clear</button>
        <button onclick="testConnection()">🧪 Test Connection</button>
        
        <div id="results"></div>
    </div>

    <script>
        // Global variables
        let isAnalyzing = false;
        
        function analyzeStock() {
            if (isAnalyzing) {
                console.log('Already analyzing, please wait...');
                return;
            }
            
            console.log('=== ANALYZE BUTTON CLICKED ===');
            
            const ticker = document.getElementById('ticker').value.trim().toUpperCase();
            const query = document.getElementById('query').value.trim();
            const period = document.getElementById('period').value;
            
            console.log('Input values:', { ticker, query, period });
            
            if (!ticker || !query) {
                alert('Please enter both ticker and query!');
                return;
            }
            
            isAnalyzing = true;
            const resultsDiv = document.getElementById('results');
            resultsDiv.innerHTML = '<div class="result loading">🔄 Analyzing stock... Please wait.</div>';
            
            console.log('Sending request to /analyze...');
            
            // Create request data
            const requestData = {
                ticker: ticker,
                query: query,
                period: period
            };
            
            console.log('Request data:', requestData);
            
            // Make the request
            fetch('/analyze', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(requestData)
            })
            .then(response => {
                console.log('Response received:', response);
                console.log('Response status:', response.status);
                console.log('Response ok:', response.ok);
                
                if (!response.ok) {
                    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
                }
                
                return response.json();
            })
            .then(data => {
                console.log('=== SUCCESS! Response data:', data);
                displayResults(data);
                isAnalyzing = false;
            })
            .catch(error => {
                console.error('=== ERROR:', error);
                resultsDiv.innerHTML = '<div class="result error">❌ Error: ' + error.message + '<br><br>Check the browser console (F12) for more details.</div>';
                isAnalyzing = false;
            });
        }
        
        function displayResults(data) {
            console.log('=== DISPLAYING RESULTS ===');
            console.log('Data received:', data);
            
            const resultsDiv = document.getElementById('results');
            
            if (!data) {
                resultsDiv.innerHTML = '<div class="result error">❌ No data received</div>';
                return;
            }
            
            if (data.success === false) {
                resultsDiv.innerHTML = '<div class="result error">❌ Error: ' + (data.error || 'Unknown error') + '</div>';
                return;
            }
            
            // Build the HTML response
            let html = `
                <div class="result success">
                    <h3>📊 Analysis Results for ${data.ticker || 'Unknown'}</h3>
                    <p><strong>Recommendation:</strong> ${data.recommendation || 'N/A'}</p>
                    <p><strong>Confidence Score:</strong> ${data.confidence_score ? (data.confidence_score * 100).toFixed(1) : 'N/A'}%</p>
                    <p><strong>Reasoning:</strong> ${data.reasoning || 'No reasoning provided'}</p>
                </div>
                
                <div class="stock-info">
                    <h4>📈 Stock Information</h4>
                    <p><strong>Current Price:</strong> $${data.current_price ? data.current_price.toFixed(2) : 'N/A'}</p>
                    <p><strong>Price Change:</strong> ${data.price_change > 0 ? '+' : ''}${data.price_change ? data.price_change.toFixed(2) : 'N/A'} (${data.price_change_percent > 0 ? '+' : ''}${data.price_change_percent ? data.price_change_percent.toFixed(2) : 'N/A'}%)</p>
                    <p><strong>Volume:</strong> ${data.volume ? data.volume.toLocaleString() : 'N/A'}</p>
                    ${data.rsi ? '<p><strong>RSI:</strong> ' + data.rsi.toFixed(1) + '</p>' : ''}
                    ${data.macd ? '<p><strong>MACD:</strong> ' + data.macd.toFixed(3) + '</p>' : ''}
                </div>
            `;
            
            if (data.similar_cases && data.similar_cases.length > 0) {
                html += '<h4>🔍 Similar Historical Cases</h4>';
                data.similar_cases.forEach((caseItem, index) => {
                    html += `
                        <div class="case-item">
                            <strong>${caseItem.ticker || 'Unknown'} - ${caseItem.date || 'Unknown Date'}</strong><br>
                            <em>${caseItem.similarity ? (caseItem.similarity * 100).toFixed(1) : 'N/A'}% similar</em><br>
                            <strong>Query:</strong> ${caseItem.query || 'N/A'}<br>
                            <strong>Recommendation:</strong> ${caseItem.recommendation || 'N/A'}<br>
                            <strong>Reasoning:</strong> ${caseItem.reasoning || 'N/A'}
                        </div>
                    `;
                });
            }
            
            resultsDiv.innerHTML = html;
            console.log('=== RESULTS DISPLAYED SUCCESSFULLY ===');
        }
        
        function clearResults() {
            console.log('=== CLEAR BUTTON CLICKED ===');
            const resultsDiv = document.getElementById('results');
            resultsDiv.innerHTML = '';
            console.log('Results cleared');
        }
        
        // Test function for debugging
        function testConnection() {
            console.log('=== TESTING CONNECTION ===');
            fetch('/')
            .then(response => {
                console.log('Connection test successful:', response.status);
                alert('Connection to server is working!');
            })
            .catch(error => {
                console.error('Connection test failed:', error);
                alert('Connection test failed: ' + error.message);
            });
        }
        
        // Page load event
        window.addEventListener('load', function() {
            console.log('=== PAGE LOADED ===');
            console.log('Ready to analyze stocks!');
            
            // Add event listeners
            const analyzeBtn = document.querySelector('button[onclick="analyzeStock()"]');
            const clearBtn = document.querySelector('button[onclick="clearResults()"]');
            
            if (analyzeBtn) {
                analyzeBtn.addEventListener('click', analyzeStock);
                console.log('Analyze button event listener added');
            }
            
            if (clearBtn) {
                clearBtn.addEventListener('click', clearResults);
                console.log('Clear button event listener added');
            }
        });
        
        // Alternative event listeners for buttons
        document.addEventListener('DOMContentLoaded', function() {
            console.log('=== DOM CONTENT LOADED ===');
            
            // Add click handlers directly to buttons
            const buttons = document.querySelectorAll('button');
            buttons.forEach((btn, index) => {
                console.log(`Button ${index}:`, btn.textContent);
                btn.addEventListener('click', function(e) {
                    console.log('Button clicked:', e.target.textContent);
                });
            });
        });
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Serve the main web interface"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Main endpoint for stock analysis with CBR
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400
        
        ticker = data.get('ticker', '').upper().strip()
        query = data.get('query', '').strip()
        period = data.get('period', '3mo')
        
        if not ticker or not query:
            return jsonify({'success': False, 'error': 'Ticker and query are required'}), 400
        
        logger.info(f"Processing analysis request for {ticker}: {query}")
        
        # Step 1: Collect stock data
        logger.info("Collecting stock data...")
        stock_data = data_collector.get_stock_data(ticker, period=period)
        
        # Step 2: Process query for CBR
        logger.info("Processing query...")
        query_features = query_processor.process_query(query)
        case_query_features = query_processor.create_case_query_features(query_features)
        
        # Step 3: Find similar cases
        logger.info("Finding similar cases...")
        similar_cases = case_database.find_similar_cases(
            case_query_features, 
            ticker=ticker, 
            limit=3, 
            min_similarity=0.5
        )
        
        # Step 4: Generate analysis and recommendation
        recommendation, confidence_score, reasoning = generate_analysis(
            stock_data, query_features, similar_cases, ticker
        )
        
        # Step 5: Store new case
        new_case = StockCase(
            case_id=case_database.generate_case_id(ticker, query, datetime.now().strftime('%Y-%m-%d')),
            ticker=ticker,
            date=datetime.now().strftime('%Y-%m-%d'),
            query=query,
            query_features=case_query_features,
            market_conditions=extract_market_conditions(stock_data),
            technical_indicators=extract_technical_indicators(stock_data),
            arima_prediction=stock_data['Close'].iloc[-1] * 1.02,
            lstm_prediction=stock_data['Close'].iloc[-1] * 1.01,
            hybrid_prediction=stock_data['Close'].iloc[-1] * 1.015,
            confidence_score=confidence_score,
            recommendation=recommendation,
            reasoning=reasoning
        )
        
        case_database.add_case(new_case)
        
        # Prepare response
        current_price = stock_data['Close'].iloc[-1]
        prev_price = stock_data['Close'].iloc[-2]
        price_change = current_price - prev_price
        price_change_percent = (price_change / prev_price) * 100
        
        response = {
            'success': True,
            'ticker': ticker,
            'current_price': float(current_price),
            'price_change': float(price_change),
            'price_change_percent': float(price_change_percent),
            'volume': int(stock_data['Volume'].iloc[-1]),
            'rsi': float(stock_data['RSI'].iloc[-1]) if 'RSI' in stock_data.columns else None,
            'macd': float(stock_data['MACD'].iloc[-1]) if 'MACD' in stock_data.columns else None,
            'recommendation': recommendation,
            'confidence_score': confidence_score,
            'reasoning': reasoning,
            'similar_cases': [
                {
                    'case_id': case.case_id,
                    'ticker': case.ticker,
                    'date': case.date,
                    'query': case.query,
                    'recommendation': case.recommendation,
                    'confidence_score': case.confidence_score,
                    'reasoning': case.reasoning,
                    'similarity': similarity
                }
                for case, similarity in similar_cases
            ]
        }
        
        logger.info(f"Analysis completed successfully for {ticker}")
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error in analyze endpoint: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 500

def generate_analysis(
    stock_data: pd.DataFrame,
    query_features,
    similar_cases: List,
    ticker: str
) -> tuple:
    """
    Generate investment analysis and recommendation
    """
    # Calculate basic metrics
    current_price = stock_data['Close'].iloc[-1]
    price_change_5d = stock_data['Price_Change_5d'].iloc[-1] if 'Price_Change_5d' in stock_data.columns else 0
    price_change_20d = stock_data['Price_Change_20d'].iloc[-1] if 'Price_Change_20d' in stock_data.columns else 0
    
    # Simple trend analysis
    recent_prices = stock_data['Close'].tail(10)
    trend = 'bullish' if recent_prices.iloc[-1] > recent_prices.iloc[0] else 'bearish'
    
    # RSI analysis
    rsi = stock_data['RSI'].iloc[-1] if 'RSI' in stock_data.columns else 50
    
    # Determine recommendation based on multiple factors
    confidence_factors = []
    
    if rsi > 70:
        confidence_factors.append('Overbought (RSI > 70)')
    elif rsi < 30:
        confidence_factors.append('Oversold (RSI < 30)')
    
    if price_change_5d > 0.05:
        confidence_factors.append('Strong 5-day gain')
    elif price_change_5d < -0.05:
        confidence_factors.append('Significant 5-day decline')
    
    # Use similar cases to influence recommendation
    if similar_cases:
        similar_recommendations = [case.recommendation for case, _ in similar_cases]
        buy_count = similar_recommendations.count('BUY')
        sell_count = similar_recommendations.count('SELL')
        hold_count = similar_recommendations.count('HOLD')
        
        if buy_count > sell_count and buy_count > hold_count:
            recommendation = 'BUY'
        elif sell_count > buy_count and sell_count > hold_count:
            recommendation = 'SELL'
        else:
            recommendation = 'HOLD'
    else:
        # Default recommendation based on trend and RSI
        if trend == 'bullish' and rsi < 70:
            recommendation = 'BUY'
        elif trend == 'bearish' and rsi > 30:
            recommendation = 'SELL'
        else:
            recommendation = 'HOLD'
    
    # Calculate confidence score
    confidence_score = 0.6  # Base confidence
    
    if len(confidence_factors) > 0:
        confidence_score += 0.1 * len(confidence_factors)
    
    if similar_cases:
        confidence_score += 0.2  # Boost for having similar cases
    
    confidence_score = min(0.95, confidence_score)
    
    # Generate reasoning
    reasoning_parts = []
    
    if similar_cases:
        reasoning_parts.append(f"Based on {len(similar_cases)} similar historical cases,")
        similar_case = similar_cases[0][0]
        reasoning_parts.append(f"the most similar case was {similar_case.ticker} on {similar_case.date}")
        reasoning_parts.append(f"with a {similar_case.recommendation} recommendation.")
    
    reasoning_parts.append(f"Current trend is {trend} with RSI at {rsi:.1f}.")
    
    if confidence_factors:
        reasoning_parts.append(f"Key factors: {', '.join(confidence_factors)}.")
    
    reasoning = " ".join(reasoning_parts)
    
    return recommendation, confidence_score, reasoning

def extract_market_conditions(data: pd.DataFrame) -> Dict[str, Any]:
    """Extract market conditions from stock data"""
    recent_data = data.tail(20)
    
    # Calculate trend
    price_change = (recent_data['Close'].iloc[-1] - recent_data['Close'].iloc[0]) / recent_data['Close'].iloc[0]
    trend = 'bullish' if price_change > 0.02 else 'bearish' if price_change < -0.02 else 'sideways'
    
    # Calculate volatility
    volatility = recent_data['Price_Change'].std() if 'Price_Change' in recent_data.columns else 0
    vol_level = 'high' if volatility > 0.03 else 'low' if volatility < 0.01 else 'medium'
    
    return {
        'trend': trend,
        'volatility': vol_level,
        'volume_trend': 'increasing' if recent_data['Volume'].iloc[-1] > recent_data['Volume'].mean() else 'decreasing'
    }

def extract_technical_indicators(data: pd.DataFrame) -> Dict[str, float]:
    """Extract technical indicators from stock data"""
    recent_data = data.tail(1)
    
    indicators = {}
    indicator_columns = ['RSI', 'MACD', 'SMA_20', 'SMA_50', 'BB_Upper', 'BB_Lower']
    
    for col in indicator_columns:
        if col in recent_data.columns:
            indicators[col] = float(recent_data[col].iloc[0])
    
    return indicators

if __name__ == '__main__':
    # Initialize models
    if initialize_models():
        logger.info("Starting Flask application...")
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        logger.error("Failed to initialize models. Exiting.")
        sys.exit(1)
