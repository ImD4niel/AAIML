# 📈 Stock Price Forecasting with ARIMA and LSTMs using Case-Based Reasoning (CBR)

A sophisticated hybrid financial assistant that combines **ARIMA** and **LSTM** models for stock price forecasting, enhanced with **Case-Based Reasoning (CBR)** to provide context-aware insights and explanations for investment decisions.

## 🚀 Features

- **🔮 Hybrid Forecasting**: Combines ARIMA (linear trends) and LSTM (non-linear patterns) for robust predictions
- **🧠 Case-Based Reasoning**: Provides explanations by comparing current predictions with similar historical cases
- **💬 Natural Language Processing**: Intelligent chatbot that understands complex financial queries
- **🌐 Web Interface**: Beautiful, interactive dashboard for forecasts and insights
- **📊 Technical Analysis**: Comprehensive technical indicators and market condition analysis
- **🎯 Investment Recommendations**: BUY/SELL/HOLD recommendations with confidence scores
- **📈 Real-time Data**: Live stock data from Yahoo Finance API

## 🏗️ Architecture

### Core Components

1. **Data Collection Layer**
   - Yahoo Finance API integration
   - Technical indicator calculation
   - Data preprocessing and normalization

2. **Forecasting Engine**
   - ARIMA model for linear trend analysis
   - LSTM neural network for non-linear pattern recognition
   - Hybrid ensemble for optimal predictions

3. **Case-Based Reasoning System**
   - Historical case database
   - Similarity search engine
   - Query processing and feature extraction

4. **Web API Interface**
   - RESTful API endpoints
   - Interactive web dashboard
   - Real-time predictions and analysis

## 📁 Project Structure

```
├── src/
│   ├── data/
│   │   ├── collectors/
│   │   │   └── stock_data_collector.py    # Yahoo Finance data collection
│   │   └── preprocessors/
│   │       └── data_preprocessor.py       # Data cleaning and feature engineering
│   ├── models/
│   │   ├── arima_model.py                 # ARIMA forecasting model
│   │   ├── lstm_model.py                  # LSTM neural network model
│   │   └── hybrid_model.py                # Ensemble hybrid model
│   ├── cbr/
│   │   ├── case_database.py               # Case storage and retrieval
│   │   ├── similarity_engine.py           # Similarity calculation algorithms
│   │   └── query_processor.py             # NLP query processing
│   ├── api/
│   │   └── working_main.py                # Flask web API (entrypoint)
│   └── utils/
│       └── helpers.py                     # Utility functions
├── data/                                  # Data storage directory
├── models/                                # Trained model storage
├── config.json                           # Configuration file
├── requirements.txt                      # Python dependencies
├── test_system.py                        # System test script
├── setup.py                              # Package setup
├── INSTALL.md                            # Installation guide
└── README.md                             # This file
```

## 🛠️ Installation

### Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download NLP Models**
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
   ```

3. **Test the System**
   ```bash
   python test_system.py
   ```

4. **Start the Web Interface**
   ```bash
   python src/api/working_main.py
   ```

5. **Open Browser**
   Navigate to: `http://localhost:5000`

### Detailed Installation

See [INSTALL.md](INSTALL.md) for comprehensive installation instructions.

## 🎯 Usage

### Web Interface

1. Open `http://localhost:5000` in your browser
2. Enter a stock ticker (e.g., AAPL, TSLA, GOOGL)
3. Ask a question (e.g., "What's the forecast for Tesla next week?")
4. Get predictions, recommendations, and similar historical cases

### API Endpoint

#### Analyze Stock with CBR
```bash
curl -X POST http://localhost:5000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "ticker": "AAPL",
    "query": "Should I buy Apple stock?",
    "period": "3mo"
  }'
```

## 💡 Example Queries

The system can handle various types of financial queries:

### Forecasting Queries
- "What's the forecast for Tesla in the next week?"
- "How will Apple stock perform in the next month?"
- "What's the price prediction for Microsoft?"

### Investment Advice
- "Should I buy Amazon stock now?"
- "Is it a good time to sell my Tesla shares?"
- "What's your recommendation for Google stock?"

### Technical Analysis
- "What's the technical analysis for Apple?"
- "How are the RSI and MACD indicators looking?"
- "Is this a bullish or bearish trend?"

### Comparative Analysis
- "How does Apple compare to Microsoft?"
- "Which tech stock should I invest in?"
- "What's the trend similarity to past market conditions?"

## 🧠 How It Works

### 1. Data Collection
- Fetches historical stock data from Yahoo Finance
- Calculates technical indicators (RSI, MACD, Bollinger Bands, etc.)
- Preprocesses data for machine learning models

### 2. Hybrid Forecasting
- **ARIMA Model**: Captures linear trends and seasonality
- **LSTM Model**: Learns complex non-linear patterns
- **Ensemble**: Combines both models using weighted averaging or linear regression

### 3. Case-Based Reasoning
- **Query Processing**: Converts natural language to feature vectors
- **Similarity Search**: Finds similar historical cases using cosine similarity
- **Case Adaptation**: Adapts past solutions to current context
- **Explanation Generation**: Provides reasoning based on similar cases

### 4. Recommendation Engine
- Analyzes model predictions and confidence scores
- Considers similar historical cases and their outcomes
- Generates BUY/SELL/HOLD recommendations with explanations

## ⚙️ Configuration

Customize the system by editing `config.json`:

```json
{
  "models": {
    "lstm": {
      "sequence_length": 60,
      "hidden_units": [50, 50],
      "epochs": 100
    },
    "arima": {
      "auto_order": true,
      "max_p": 5,
      "max_d": 2,
      "max_q": 5
    }
  },
  "cbr": {
    "min_similarity_threshold": 0.6,
    "max_similar_cases": 10,
    "weights": {
      "query_features": 0.4,
      "technical_indicators": 0.3,
      "market_conditions": 0.2,
      "temporal_proximity": 0.1
    }
  }
}
```

## 📊 Model Performance

The hybrid approach typically achieves:
- **Higher Accuracy**: Combines strengths of linear and non-linear models
- **Better Explanations**: CBR provides context-aware reasoning
- **Robust Predictions**: Less susceptible to model-specific biases
- **Confidence Scoring**: Quantifies prediction uncertainty

## 🔧 Technical Details

### Models Used
- **ARIMA**: AutoRegressive Integrated Moving Average for time series
- **LSTM**: Long Short-Term Memory neural networks for sequence modeling
- **Sentence Transformers**: For natural language understanding
- **Cosine Similarity**: For case similarity calculation

### Technologies
- **Python 3.8+**: Core programming language
- **TensorFlow/Keras**: Deep learning framework
- **Pandas/NumPy**: Data manipulation and analysis
- **Flask**: Web framework for API
- **SQLite**: Case database storage
- **Yahoo Finance API**: Stock data source

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This system is for educational and research purposes only. **Not financial advice**. Always consult with qualified financial advisors before making investment decisions. Past performance does not guarantee future results.

## 🆘 Support

- Check [INSTALL.md](INSTALL.md) for installation issues
- Run `python test_system.py` to verify system functionality
- Review logs for error messages
- Ensure all dependencies are properly installed

## 🎯 Future Enhancements

- [ ] Real-time streaming data integration
- [ ] Additional technical indicators
- [ ] Sentiment analysis from news/social media
- [ ] Portfolio optimization features
- [ ] Mobile app interface
- [ ] Advanced visualization tools
- [ ] Multi-asset class support (crypto, forex, commodities)
