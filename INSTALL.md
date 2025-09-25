# Installation Guide

## Quick Start

1. **Clone or Download the Project**
   ```bash
   # If you have git
   git clone <repository-url>
   cd aiml_project
   
   # Or simply download and extract the project files
   ```

2. **Install Python Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download Required NLP Models**
   ```bash
   # Download NLTK data
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
   
   # Download spaCy model (optional, for better NLP)
   python -m spacy download en_core_web_sm
   ```

4. **Test the System**
   ```bash
   python test_system.py
   ```

5. **Start the Web Interface**
   ```bash
   python src/api/working_main.py
   ```

6. **Open Your Browser**
   Navigate to: `http://localhost:5000`

## Detailed Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Internet connection (for downloading stock data and NLP models)

### Step-by-Step Installation

#### 1. Python Environment (Recommended)

Create a virtual environment to avoid conflicts:

```bash
# Create virtual environment
python -m venv stock_cbr_env

# Activate virtual environment
# On Windows:
stock_cbr_env\Scripts\activate
# On macOS/Linux:
source stock_cbr_env/bin/activate
```

#### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### 3. Download NLP Models

The system uses several NLP libraries. Download the required models:

```bash
# NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# spaCy model (optional but recommended)
python -m spacy download en_core_web_sm

# Sentence transformers will download automatically on first use
```

#### 4. Verify Installation

Run the test script to verify everything is working:

```bash
python test_system.py
```

You should see output like:
```
=== Testing Data Collection ===
Collected 126 records for AAPL
=== Testing Data Preprocessing ===
Data split - Train: 76, Val: 9, Test: 21
=== Testing Hybrid Model ===
Hybrid model trained successfully
=== Testing CBR System ===
Case added to database: abc123def456
=== All Tests Completed Successfully ===
```

#### 5. Start the Application

```bash
python src/api/working_main.py
```

The web interface will be available at `http://localhost:5000`

## Troubleshooting

### Common Issues

#### 1. Import Errors
If you get import errors, make sure all dependencies are installed:
```bash
pip install -r requirements.txt
```

#### 2. NLTK Data Not Found
If NLTK data is missing:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

#### 3. spaCy Model Not Found
If you get spaCy errors:
```bash
python -m spacy download en_core_web_sm
```

#### 4. TensorFlow Issues
If TensorFlow has issues, try:
```bash
pip install tensorflow-cpu  # For CPU-only installation
# or
pip install tensorflow-gpu  # For GPU support (requires CUDA)
```

#### 5. Memory Issues
If you run out of memory during training:
- Reduce the sequence length in `config.json`
- Use smaller batch sizes
- Reduce the number of LSTM units

#### 6. Stock Data Issues
If stock data collection fails:
- Check your internet connection
- Verify the ticker symbol is correct
- Try a different time period (e.g., "6mo" instead of "2y")

### Performance Optimization

#### For Better Performance:

1. **Use GPU for LSTM training** (if available):
   ```bash
   pip install tensorflow-gpu
   ```

2. **Increase system memory** for large datasets

3. **Use SSD storage** for faster data loading

4. **Adjust model parameters** in `config.json`:
   - Reduce `sequence_length` for faster training
   - Reduce `hidden_units` for smaller models
   - Increase `batch_size` if you have more memory

## Configuration

Edit `config.json` to customize the system:

```json
{
  "models": {
    "lstm": {
      "sequence_length": 60,
      "hidden_units": [50, 50],
      "epochs": 100
    }
  },
  "cbr": {
    "min_similarity_threshold": 0.6,
    "max_similar_cases": 10
  }
}
```

## API Usage

Once the system is running, you can use the API:

### Web Interface
- Open `http://localhost:5000` in your browser
- Enter a stock ticker and your question
- Get forecasts and recommendations

### REST API
```bash
# Analyze stock with CBR
curl -X POST http://localhost:5000/analyze \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "query": "Should I buy Apple stock?", "period": "3mo"}'
```

## Support

If you encounter issues:

1. Check the logs in the console output
2. Verify all dependencies are installed correctly
3. Try running `test_system.py` to isolate the problem
4. Check the configuration in `config.json`

## Next Steps

After successful installation:

1. **Try different stocks**: Test with various ticker symbols
2. **Experiment with queries**: Try different types of questions
3. **Customize the system**: Modify parameters in `config.json`
4. **Add more data**: The system learns from more historical cases
5. **Monitor performance**: Check the accuracy of predictions over time
