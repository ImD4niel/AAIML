"""
Query Processor for Case-Based Reasoning (CBR)
Handles natural language processing and feature extraction from user queries
"""

import re
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import spacy

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class QueryFeatures:
    """
    Extracted features from user query
    """
    query_vector: List[float]
    intent: str  # 'forecast', 'recommendation', 'analysis', 'comparison'
    time_horizon: str  # 'short', 'medium', 'long'
    urgency: float  # 0-1 scale
    sentiment: float  # -1 to 1 (negative to positive)
    keywords: List[str]
    entities: List[str]
    technical_terms: List[str]
    market_context: Dict[str, Any]

class QueryProcessor:
    """
    Processes natural language queries for stock analysis
    """
    
    def __init__(self):
        """
        Initialize query processor
        """
        self.sentence_model = None
        self.nlp = None
        self.stemmer = PorterStemmer()
        
        # Initialize models
        self._initialize_models()
        
        # Define patterns and keywords
        self._define_patterns()
    
    def _initialize_models(self):
        """Initialize NLP models"""
        try:
            # Initialize sentence transformer
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Sentence transformer model loaded")
        except Exception as e:
            logger.warning(f"Could not load sentence transformer: {e}")
        
        try:
            # Initialize spaCy model
            self.nlp = spacy.load('en_core_web_sm')
            logger.info("spaCy model loaded")
        except Exception as e:
            logger.warning(f"Could not load spaCy model: {e}")
        
        # Initialize NLTK stopwords
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
    
    def _define_patterns(self):
        """Define regex patterns and keyword dictionaries"""
        
        # Intent patterns
        self.intent_patterns = {
            'forecast': [
                r'forecast', r'predict', r'future', r'next', r'coming',
                r'what will', r'how will', r'price in', r'going to'
            ],
            'recommendation': [
                r'should i', r'recommend', r'advice', r'buy', r'sell',
                r'invest', r'hold', r'position', r'strategy'
            ],
            'analysis': [
                r'analyze', r'analysis', r'trend', r'pattern', r'technical',
                r'fundamental', r'chart', r'indicator'
            ],
            'comparison': [
                r'compare', r'vs', r'versus', r'difference', r'better',
                r'worse', r'outperform', r'underperform'
            ]
        }
        
        # Time horizon patterns
        self.time_patterns = {
            'short': [r'short term', r'next week', r'next few days', r'immediate', r'soon'],
            'medium': [r'medium term', r'next month', r'next quarter', r'few months'],
            'long': [r'long term', r'next year', r'years', r'long run', r'future']
        }
        
        # Sentiment indicators
        self.sentiment_indicators = {
            'positive': ['bullish', 'up', 'rise', 'gain', 'profit', 'good', 'strong', 'positive'],
            'negative': ['bearish', 'down', 'fall', 'drop', 'loss', 'bad', 'weak', 'negative'],
            'neutral': ['stable', 'sideways', 'range', 'consolidate', 'neutral']
        }
        
        # Technical terms
        self.technical_terms = [
            'rsi', 'macd', 'sma', 'ema', 'bollinger', 'support', 'resistance',
            'trend', 'volume', 'momentum', 'volatility', 'moving average',
            'candlestick', 'chart', 'pattern', 'breakout', 'breakdown'
        ]
        
        # Market context terms
        self.market_context_terms = {
            'sector': ['technology', 'healthcare', 'finance', 'energy', 'consumer'],
            'market_condition': ['bull market', 'bear market', 'volatile', 'stable'],
            'event': ['earnings', 'dividend', 'split', 'merger', 'acquisition']
        }
    
    def process_query(self, query: str) -> QueryFeatures:
        """
        Process user query and extract features
        
        Args:
            query: User query string
            
        Returns:
            QueryFeatures object with extracted information
        """
        logger.info(f"Processing query: {query}")
        
        # Clean and preprocess query
        cleaned_query = self._clean_query(query)
        
        # Extract features
        query_vector = self._extract_query_vector(cleaned_query)
        intent = self._extract_intent(cleaned_query)
        time_horizon = self._extract_time_horizon(cleaned_query)
        urgency = self._extract_urgency(cleaned_query)
        sentiment = self._extract_sentiment(cleaned_query)
        keywords = self._extract_keywords(cleaned_query)
        entities = self._extract_entities(cleaned_query)
        technical_terms = self._extract_technical_terms(cleaned_query)
        market_context = self._extract_market_context(cleaned_query)
        
        features = QueryFeatures(
            query_vector=query_vector,
            intent=intent,
            time_horizon=time_horizon,
            urgency=urgency,
            sentiment=sentiment,
            keywords=keywords,
            entities=entities,
            technical_terms=technical_terms,
            market_context=market_context
        )
        
        logger.info(f"Query processed - Intent: {intent}, Time: {time_horizon}, Sentiment: {sentiment:.2f}")
        
        return features
    
    def _clean_query(self, query: str) -> str:
        """
        Clean and normalize query
        
        Args:
            query: Raw query string
            
        Returns:
            Cleaned query string
        """
        # Convert to lowercase
        query = query.lower()
        
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query).strip()
        
        # Remove special characters but keep important ones
        query = re.sub(r'[^\w\s\?\!\.]', ' ', query)
        
        return query
    
    def _extract_query_vector(self, query: str) -> List[float]:
        """
        Extract vector representation of query
        
        Args:
            query: Cleaned query string
            
        Returns:
            Query vector
        """
        if self.sentence_model:
            try:
                vector = self.sentence_model.encode([query])[0]
                return vector.tolist()
            except Exception as e:
                logger.warning(f"Error encoding query: {e}")
        
        # Fallback: simple bag-of-words representation
        return self._simple_bow_vector(query)
    
    def _simple_bow_vector(self, query: str) -> List[float]:
        """
        Simple bag-of-words vector as fallback
        
        Args:
            query: Cleaned query string
            
        Returns:
            Simple vector representation
        """
        # Tokenize and remove stopwords
        tokens = word_tokenize(query)
        tokens = [token for token in tokens if token not in self.stop_words]
        
        # Create simple feature vector (length 50)
        vector = [0.0] * 50
        
        # Fill vector based on tokens
        for i, token in enumerate(tokens[:50]):
            if i < len(vector):
                vector[i] = 1.0
        
        return vector
    
    def _extract_intent(self, query: str) -> str:
        """
        Extract query intent
        
        Args:
            query: Cleaned query string
            
        Returns:
            Intent classification
        """
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query):
                    return intent
        
        # Default to analysis if no clear intent
        return 'analysis'
    
    def _extract_time_horizon(self, query: str) -> str:
        """
        Extract time horizon from query
        
        Args:
            query: Cleaned query string
            
        Returns:
            Time horizon classification
        """
        for horizon, patterns in self.time_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query):
                    return horizon
        
        # Default to medium term
        return 'medium'
    
    def _extract_urgency(self, query: str) -> float:
        """
        Extract urgency level from query
        
        Args:
            query: Cleaned query string
            
        Returns:
            Urgency score (0-1)
        """
        urgency_indicators = {
            'urgent': ['urgent', 'asap', 'immediately', 'quickly', 'fast'],
            'high': ['soon', 'quick', 'hurry', 'important'],
            'medium': ['when', 'time', 'schedule'],
            'low': ['eventually', 'someday', 'future']
        }
        
        urgency_scores = {
            'urgent': 1.0,
            'high': 0.8,
            'medium': 0.5,
            'low': 0.2
        }
        
        for level, indicators in urgency_indicators.items():
            for indicator in indicators:
                if indicator in query:
                    return urgency_scores[level]
        
        # Default urgency
        return 0.5
    
    def _extract_sentiment(self, query: str) -> float:
        """
        Extract sentiment from query
        
        Args:
            query: Cleaned query string
            
        Returns:
            Sentiment score (-1 to 1)
        """
        positive_count = 0
        negative_count = 0
        
        for word in self.sentiment_indicators['positive']:
            positive_count += query.count(word)
        
        for word in self.sentiment_indicators['negative']:
            negative_count += query.count(word)
        
        total_sentiment_words = positive_count + negative_count
        
        if total_sentiment_words == 0:
            return 0.0  # Neutral
        
        sentiment_score = (positive_count - negative_count) / total_sentiment_words
        return max(-1.0, min(1.0, sentiment_score))  # Clamp to [-1, 1]
    
    def _extract_keywords(self, query: str) -> List[str]:
        """
        Extract important keywords from query
        
        Args:
            query: Cleaned query string
            
        Returns:
            List of keywords
        """
        tokens = word_tokenize(query)
        
        # Filter out stopwords and short words
        keywords = [
            token for token in tokens 
            if token not in self.stop_words and len(token) > 2
        ]
        
        # Remove duplicates while preserving order
        seen = set()
        unique_keywords = []
        for keyword in keywords:
            if keyword not in seen:
                seen.add(keyword)
                unique_keywords.append(keyword)
        
        return unique_keywords
    
    def _extract_entities(self, query: str) -> List[str]:
        """
        Extract named entities from query
        
        Args:
            query: Cleaned query string
            
        Returns:
            List of entities
        """
        entities = []
        
        if self.nlp:
            try:
                doc = self.nlp(query)
                for ent in doc.ents:
                    entities.append(ent.text.lower())
            except Exception as e:
                logger.warning(f"Error extracting entities: {e}")
        
        # Fallback: extract potential tickers and company names
        ticker_pattern = r'\b[A-Z]{1,5}\b'
        potential_tickers = re.findall(ticker_pattern, query.upper())
        entities.extend(potential_tickers)
        
        return entities
    
    def _extract_technical_terms(self, query: str) -> List[str]:
        """
        Extract technical analysis terms from query
        
        Args:
            query: Cleaned query string
            
        Returns:
            List of technical terms found
        """
        found_terms = []
        
        for term in self.technical_terms:
            if term in query:
                found_terms.append(term)
        
        return found_terms
    
    def _extract_market_context(self, query: str) -> Dict[str, Any]:
        """
        Extract market context from query
        
        Args:
            query: Cleaned query string
            
        Returns:
            Dictionary with market context information
        """
        context = {
            'sector': None,
            'market_condition': None,
            'event_type': None,
            'time_sensitivity': False
        }
        
        # Check for sector mentions
        for sector in self.market_context_terms['sector']:
            if sector in query:
                context['sector'] = sector
                break
        
        # Check for market condition mentions
        for condition in self.market_context_terms['market_condition']:
            if condition in query:
                context['market_condition'] = condition
                break
        
        # Check for event mentions
        for event in self.market_context_terms['event']:
            if event in query:
                context['event_type'] = event
                break
        
        # Check for time sensitivity
        time_sensitive_words = ['earnings', 'announcement', 'release', 'report']
        context['time_sensitivity'] = any(word in query for word in time_sensitive_words)
        
        return context
    
    def create_case_query_features(self, query_features: QueryFeatures) -> List[float]:
        """
        Create feature vector for case database storage
        
        Args:
            query_features: Extracted query features
            
        Returns:
            Feature vector for similarity comparison
        """
        # Combine different types of features into a single vector
        
        # Start with query vector
        feature_vector = query_features.query_vector.copy()
        
        # Add intent encoding
        intent_encoding = self._encode_intent(query_features.intent)
        feature_vector.extend(intent_encoding)
        
        # Add time horizon encoding
        time_encoding = self._encode_time_horizon(query_features.time_horizon)
        feature_vector.extend(time_encoding)
        
        # Add urgency and sentiment
        feature_vector.extend([query_features.urgency, query_features.sentiment])
        
        # Add technical terms presence
        tech_encoding = self._encode_technical_terms(query_features.technical_terms)
        feature_vector.extend(tech_encoding)
        
        # Add market context encoding
        context_encoding = self._encode_market_context(query_features.market_context)
        feature_vector.extend(context_encoding)
        
        return feature_vector
    
    def _encode_intent(self, intent: str) -> List[float]:
        """Encode intent as one-hot vector"""
        intents = ['forecast', 'recommendation', 'analysis', 'comparison']
        encoding = [0.0] * len(intents)
        if intent in intents:
            encoding[intents.index(intent)] = 1.0
        return encoding
    
    def _encode_time_horizon(self, time_horizon: str) -> List[float]:
        """Encode time horizon as one-hot vector"""
        horizons = ['short', 'medium', 'long']
        encoding = [0.0] * len(horizons)
        if time_horizon in horizons:
            encoding[horizons.index(time_horizon)] = 1.0
        return encoding
    
    def _encode_technical_terms(self, technical_terms: List[str]) -> List[float]:
        """Encode presence of technical terms"""
        encoding = [0.0] * len(self.technical_terms)
        for term in technical_terms:
            if term in self.technical_terms:
                encoding[self.technical_terms.index(term)] = 1.0
        return encoding
    
    def _encode_market_context(self, market_context: Dict[str, Any]) -> List[float]:
        """Encode market context information"""
        encoding = []
        
        # Sector encoding
        sectors = self.market_context_terms['sector']
        sector_encoding = [0.0] * len(sectors)
        if market_context['sector'] and market_context['sector'] in sectors:
            sector_encoding[sectors.index(market_context['sector'])] = 1.0
        encoding.extend(sector_encoding)
        
        # Market condition encoding
        conditions = self.market_context_terms['market_condition']
        condition_encoding = [0.0] * len(conditions)
        if market_context['market_condition'] and market_context['market_condition'] in conditions:
            condition_encoding[conditions.index(market_context['market_condition'])] = 1.0
        encoding.extend(condition_encoding)
        
        # Event type encoding
        events = self.market_context_terms['event']
        event_encoding = [0.0] * len(events)
        if market_context['event_type'] and market_context['event_type'] in events:
            event_encoding[events.index(market_context['event_type'])] = 1.0
        encoding.extend(event_encoding)
        
        # Time sensitivity
        encoding.append(1.0 if market_context['time_sensitivity'] else 0.0)
        
        return encoding

# Example usage
if __name__ == "__main__":
    # Initialize query processor
    processor = QueryProcessor()
    
    # Test query processing
    test_query = "What's the forecast for Tesla stock in the next week? Should I buy now?"
    features = processor.process_query(test_query)
    
    print(f"Intent: {features.intent}")
    print(f"Time horizon: {features.time_horizon}")
    print(f"Sentiment: {features.sentiment}")
    print(f"Keywords: {features.keywords}")
    print(f"Technical terms: {features.technical_terms}")
    print(f"Market context: {features.market_context}")
    
    # Create case features
    case_features = processor.create_case_query_features(features)
    print(f"Case feature vector length: {len(case_features)}")
