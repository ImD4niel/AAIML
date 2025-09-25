"""
Case Database for Case-Based Reasoning (CBR)
Manages storage and retrieval of historical cases for stock analysis
"""

import pandas as pd
import numpy as np
import sqlite3
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import pickle
import os
from dataclasses import dataclass, asdict
import hashlib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class StockCase:
    """
    Data class representing a stock analysis case
    """
    case_id: str
    ticker: str
    date: str
    query: str
    query_features: List[float]
    market_conditions: Dict[str, Any]
    technical_indicators: Dict[str, float]
    arima_prediction: float
    lstm_prediction: float
    hybrid_prediction: float
    confidence_score: float
    recommendation: str  # 'BUY', 'SELL', 'HOLD'
    reasoning: str
    actual_outcome: Optional[float] = None
    outcome_date: Optional[str] = None
    accuracy_score: Optional[float] = None

class CaseDatabase:
    """
    Database for storing and managing stock analysis cases
    """
    
    def __init__(self, db_path: str = "data/cbr_cases.db"):
        """
        Initialize case database
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.ensure_database_directory()
        self.init_database()
    
    def ensure_database_directory(self):
        """Ensure database directory exists"""
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir)
    
    def init_database(self):
        """Initialize database schema"""
        logger.info("Initializing case database")
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Create cases table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    query TEXT NOT NULL,
                    query_features BLOB NOT NULL,
                    market_conditions BLOB NOT NULL,
                    technical_indicators BLOB NOT NULL,
                    arima_prediction REAL NOT NULL,
                    lstm_prediction REAL NOT NULL,
                    hybrid_prediction REAL NOT NULL,
                    confidence_score REAL NOT NULL,
                    recommendation TEXT NOT NULL,
                    reasoning TEXT NOT NULL,
                    actual_outcome REAL,
                    outcome_date TEXT,
                    accuracy_score REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create indexes for faster queries
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_ticker ON cases(ticker)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_date ON cases(date)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_recommendation ON cases(recommendation)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_confidence ON cases(confidence_score)')
            
            conn.commit()
        
        logger.info("Case database initialized successfully")
    
    def generate_case_id(self, ticker: str, query: str, date: str) -> str:
        """
        Generate unique case ID
        
        Args:
            ticker: Stock ticker
            query: User query
            date: Analysis date
            
        Returns:
            Unique case ID
        """
        content = f"{ticker}_{query}_{date}_{datetime.now().strftime('%H%M%S')}"
        return hashlib.md5(content.encode()).hexdigest()[:12]
    
    def add_case(self, case: StockCase) -> str:
        """
        Add a new case to the database
        
        Args:
            case: StockCase object to add
            
        Returns:
            Case ID
        """
        logger.info(f"Adding case for {case.ticker}")
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Serialize complex data types
            query_features_blob = pickle.dumps(case.query_features)
            market_conditions_blob = pickle.dumps(case.market_conditions)
            technical_indicators_blob = pickle.dumps(case.technical_indicators)
            
            cursor.execute('''
                INSERT OR REPLACE INTO cases (
                    case_id, ticker, date, query, query_features,
                    market_conditions, technical_indicators,
                    arima_prediction, lstm_prediction, hybrid_prediction,
                    confidence_score, recommendation, reasoning,
                    actual_outcome, outcome_date, accuracy_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                case.case_id, case.ticker, case.date, case.query,
                query_features_blob, market_conditions_blob, technical_indicators_blob,
                case.arima_prediction, case.lstm_prediction, case.hybrid_prediction,
                case.confidence_score, case.recommendation, case.reasoning,
                case.actual_outcome, case.outcome_date, case.accuracy_score
            ))
            
            conn.commit()
        
        logger.info(f"Case {case.case_id} added successfully")
        return case.case_id
    
    def get_case(self, case_id: str) -> Optional[StockCase]:
        """
        Retrieve a case by ID
        
        Args:
            case_id: Case ID to retrieve
            
        Returns:
            StockCase object or None if not found
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM cases WHERE case_id = ?', (case_id,))
            row = cursor.fetchone()
            
            if row is None:
                return None
            
            # Deserialize complex data types
            query_features = pickle.loads(row[4])
            market_conditions = pickle.loads(row[5])
            technical_indicators = pickle.loads(row[6])
            
            return StockCase(
                case_id=row[0],
                ticker=row[1],
                date=row[2],
                query=row[3],
                query_features=query_features,
                market_conditions=market_conditions,
                technical_indicators=technical_indicators,
                arima_prediction=row[7],
                lstm_prediction=row[8],
                hybrid_prediction=row[9],
                confidence_score=row[10],
                recommendation=row[11],
                reasoning=row[12],
                actual_outcome=row[13],
                outcome_date=row[14],
                accuracy_score=row[15]
            )
    
    def find_similar_cases(
        self,
        query_features: List[float],
        ticker: Optional[str] = None,
        limit: int = 10,
        min_similarity: float = 0.7
    ) -> List[Tuple[StockCase, float]]:
        """
        Find similar cases based on query features
        
        Args:
            query_features: Query feature vector
            ticker: Optional ticker filter
            limit: Maximum number of cases to return
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of tuples (case, similarity_score)
        """
        logger.info("Searching for similar cases")
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Build query
            if ticker:
                cursor.execute('SELECT * FROM cases WHERE ticker = ?', (ticker,))
            else:
                cursor.execute('SELECT * FROM cases')
            
            rows = cursor.fetchall()
            
            similar_cases = []
            
            for row in rows:
                # Deserialize query features
                case_query_features = pickle.loads(row[4])
                
                # Calculate cosine similarity
                similarity = self._calculate_cosine_similarity(query_features, case_query_features)
                
                if similarity >= min_similarity:
                    # Reconstruct case object
                    case = self._row_to_case(row)
                    similar_cases.append((case, similarity))
            
            # Sort by similarity score (descending)
            similar_cases.sort(key=lambda x: x[1], reverse=True)
            
            logger.info(f"Found {len(similar_cases)} similar cases")
            
            return similar_cases[:limit]
    
    def _calculate_cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity score
        """
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        # Handle zero vectors
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return np.dot(vec1, vec2) / (norm1 * norm2)
    
    def _row_to_case(self, row: Tuple) -> StockCase:
        """
        Convert database row to StockCase object
        
        Args:
            row: Database row tuple
            
        Returns:
            StockCase object
        """
        query_features = pickle.loads(row[4])
        market_conditions = pickle.loads(row[5])
        technical_indicators = pickle.loads(row[6])
        
        return StockCase(
            case_id=row[0],
            ticker=row[1],
            date=row[2],
            query=row[3],
            query_features=query_features,
            market_conditions=market_conditions,
            technical_indicators=technical_indicators,
            arima_prediction=row[7],
            lstm_prediction=row[8],
            hybrid_prediction=row[9],
            confidence_score=row[10],
            recommendation=row[11],
            reasoning=row[12],
            actual_outcome=row[13],
            outcome_date=row[14],
            accuracy_score=row[15]
        )
    
    def get_cases_by_ticker(self, ticker: str, limit: int = 50) -> List[StockCase]:
        """
        Get all cases for a specific ticker
        
        Args:
            ticker: Stock ticker
            limit: Maximum number of cases to return
            
        Returns:
            List of StockCase objects
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM cases 
                WHERE ticker = ? 
                ORDER BY date DESC 
                LIMIT ?
            ''', (ticker, limit))
            
            rows = cursor.fetchall()
            
            cases = [self._row_to_case(row) for row in rows]
            
            logger.info(f"Retrieved {len(cases)} cases for {ticker}")
            
            return cases
    
    def get_cases_by_recommendation(self, recommendation: str, limit: int = 50) -> List[StockCase]:
        """
        Get cases by recommendation type
        
        Args:
            recommendation: Recommendation type ('BUY', 'SELL', 'HOLD')
            limit: Maximum number of cases to return
            
        Returns:
            List of StockCase objects
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT * FROM cases 
                WHERE recommendation = ? 
                ORDER BY confidence_score DESC, date DESC 
                LIMIT ?
            ''', (recommendation, limit))
            
            rows = cursor.fetchall()
            
            cases = [self._row_to_case(row) for row in rows]
            
            logger.info(f"Retrieved {len(cases)} cases with {recommendation} recommendation")
            
            return cases
    
    def update_case_outcome(self, case_id: str, actual_outcome: float, outcome_date: str) -> bool:
        """
        Update case with actual outcome
        
        Args:
            case_id: Case ID to update
            actual_outcome: Actual stock price outcome
            outcome_date: Date of outcome
            
        Returns:
            True if update successful, False otherwise
        """
        logger.info(f"Updating outcome for case {case_id}")
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Get original case to calculate accuracy
            cursor.execute('SELECT hybrid_prediction FROM cases WHERE case_id = ?', (case_id,))
            row = cursor.fetchone()
            
            if row is None:
                logger.error(f"Case {case_id} not found")
                return False
            
            original_prediction = row[0]
            
            # Calculate accuracy score
            accuracy_score = 1 - abs(actual_outcome - original_prediction) / original_prediction
            accuracy_score = max(0, min(1, accuracy_score))  # Clamp between 0 and 1
            
            # Update case
            cursor.execute('''
                UPDATE cases 
                SET actual_outcome = ?, outcome_date = ?, accuracy_score = ?
                WHERE case_id = ?
            ''', (actual_outcome, outcome_date, accuracy_score, case_id))
            
            conn.commit()
        
        logger.info(f"Case {case_id} outcome updated successfully")
        return True
    
    def get_database_stats(self) -> Dict[str, Any]:
        """
        Get database statistics
        
        Returns:
            Dictionary with database statistics
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Total cases
            cursor.execute('SELECT COUNT(*) FROM cases')
            total_cases = cursor.fetchone()[0]
            
            # Cases by recommendation
            cursor.execute('''
                SELECT recommendation, COUNT(*) 
                FROM cases 
                GROUP BY recommendation
            ''')
            recommendation_counts = dict(cursor.fetchall())
            
            # Cases by ticker (top 10)
            cursor.execute('''
                SELECT ticker, COUNT(*) 
                FROM cases 
                GROUP BY ticker 
                ORDER BY COUNT(*) DESC 
                LIMIT 10
            ''')
            ticker_counts = dict(cursor.fetchall())
            
            # Average accuracy score
            cursor.execute('SELECT AVG(accuracy_score) FROM cases WHERE accuracy_score IS NOT NULL')
            avg_accuracy = cursor.fetchone()[0] or 0
            
            # Average confidence score
            cursor.execute('SELECT AVG(confidence_score) FROM cases')
            avg_confidence = cursor.fetchone()[0] or 0
        
        return {
            'total_cases': total_cases,
            'recommendation_counts': recommendation_counts,
            'top_tickers': ticker_counts,
            'average_accuracy': round(avg_accuracy, 3),
            'average_confidence': round(avg_confidence, 3)
        }
    
    def export_cases(self, filepath: str, ticker: Optional[str] = None) -> bool:
        """
        Export cases to CSV file
        
        Args:
            filepath: Path to export file
            ticker: Optional ticker filter
            
        Returns:
            True if export successful, False otherwise
        """
        logger.info(f"Exporting cases to {filepath}")
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                if ticker:
                    df = pd.read_sql_query('SELECT * FROM cases WHERE ticker = ?', conn, params=(ticker,))
                else:
                    df = pd.read_sql_query('SELECT * FROM cases', conn)
                
                # Convert blob columns to readable format
                df['query_features'] = df['query_features'].apply(lambda x: str(pickle.loads(x)))
                df['market_conditions'] = df['market_conditions'].apply(lambda x: str(pickle.loads(x)))
                df['technical_indicators'] = df['technical_indicators'].apply(lambda x: str(pickle.loads(x)))
                
                df.to_csv(filepath, index=False)
            
            logger.info("Cases exported successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to export cases: {str(e)}")
            return False

# Example usage
if __name__ == "__main__":
    # Initialize database
    db = CaseDatabase()
    
    # Create a sample case
    sample_case = StockCase(
        case_id=db.generate_case_id("AAPL", "What's the forecast for Apple?", "2024-01-01"),
        ticker="AAPL",
        date="2024-01-01",
        query="What's the forecast for Apple?",
        query_features=[0.1, 0.2, 0.3, 0.4, 0.5],
        market_conditions={"trend": "bullish", "volatility": "medium"},
        technical_indicators={"RSI": 65.5, "MACD": 1.2, "SMA_20": 150.0},
        arima_prediction=155.0,
        lstm_prediction=157.5,
        hybrid_prediction=156.25,
        confidence_score=0.85,
        recommendation="BUY",
        reasoning="Strong upward trend with positive technical indicators"
    )
    
    # Add case to database
    case_id = db.add_case(sample_case)
    print(f"Added case with ID: {case_id}")
    
    # Get database statistics
    stats = db.get_database_stats()
    print(f"Database stats: {stats}")
