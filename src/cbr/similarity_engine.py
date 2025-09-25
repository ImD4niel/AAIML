"""
Similarity Engine for Case-Based Reasoning (CBR)
Implements various similarity measures for finding relevant cases
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import List, Tuple, Dict, Any, Optional
import logging
from dataclasses import dataclass
from enum import Enum

from .case_database import StockCase

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimilarityMethod(Enum):
    """Enumeration of similarity methods"""
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    MANHATTAN = "manhattan"
    WEIGHTED_EUCLIDEAN = "weighted_euclidean"
    COMBINED = "combined"

@dataclass
class SimilarityWeights:
    """
    Weights for different similarity components
    """
    query_features: float = 0.4
    technical_indicators: float = 0.3
    market_conditions: float = 0.2
    temporal_proximity: float = 0.1

class SimilarityEngine:
    """
    Engine for calculating similarity between cases and queries
    """
    
    def __init__(self, similarity_method: SimilarityMethod = SimilarityMethod.COMBINED):
        """
        Initialize similarity engine
        
        Args:
            similarity_method: Method to use for similarity calculation
        """
        self.similarity_method = similarity_method
        self.weights = SimilarityWeights()
        self.scaler = StandardScaler()
        self.feature_importance = None
        
    def set_weights(self, weights: SimilarityWeights):
        """
        Set similarity weights
        
        Args:
            weights: SimilarityWeights object
        """
        self.weights = weights
        logger.info(f"Similarity weights updated: {weights}")
    
    def calculate_similarity(
        self,
        query_features: List[float],
        query_technical_indicators: Dict[str, float],
        query_market_conditions: Dict[str, Any],
        query_date: str,
        case: StockCase
    ) -> float:
        """
        Calculate similarity between query and case
        
        Args:
            query_features: Query feature vector
            query_technical_indicators: Query technical indicators
            query_market_conditions: Query market conditions
            query_date: Query date
            case: StockCase to compare against
            
        Returns:
            Similarity score (0-1, higher is more similar)
        """
        similarities = {}
        
        # Query features similarity
        similarities['query_features'] = self._calculate_feature_similarity(
            query_features, case.query_features
        )
        
        # Technical indicators similarity
        similarities['technical_indicators'] = self._calculate_technical_similarity(
            query_technical_indicators, case.technical_indicators
        )
        
        # Market conditions similarity
        similarities['market_conditions'] = self._calculate_market_similarity(
            query_market_conditions, case.market_conditions
        )
        
        # Temporal proximity similarity
        similarities['temporal_proximity'] = self._calculate_temporal_similarity(
            query_date, case.date
        )
        
        # Combine similarities based on method
        if self.similarity_method == SimilarityMethod.COMBINED:
            return self._weighted_combination(similarities)
        else:
            return similarities['query_features']  # Default to query features
    
    def _calculate_feature_similarity(
        self, 
        features1: List[float], 
        features2: List[float]
    ) -> float:
        """
        Calculate similarity between feature vectors
        
        Args:
            features1: First feature vector
            features2: Second feature vector
            
        Returns:
            Similarity score
        """
        if not features1 or not features2:
            return 0.0
        
        # Ensure same length
        min_len = min(len(features1), len(features2))
        features1 = features1[:min_len]
        features2 = features2[:min_len]
        
        features1 = np.array(features1).reshape(1, -1)
        features2 = np.array(features2).reshape(1, -1)
        
        if self.similarity_method == SimilarityMethod.COSINE:
            return cosine_similarity(features1, features2)[0, 0]
        elif self.similarity_method == SimilarityMethod.EUCLIDEAN:
            distance = euclidean_distances(features1, features2)[0, 0]
            return 1 / (1 + distance)  # Convert distance to similarity
        elif self.similarity_method == SimilarityMethod.MANHATTAN:
            distance = np.sum(np.abs(features1 - features2))
            return 1 / (1 + distance)
        else:
            # Default to cosine similarity
            return cosine_similarity(features1, features2)[0, 0]
    
    def _calculate_technical_similarity(
        self,
        indicators1: Dict[str, float],
        indicators2: Dict[str, float]
    ) -> float:
        """
        Calculate similarity between technical indicators
        
        Args:
            indicators1: First set of technical indicators
            indicators2: Second set of technical indicators
            
        Returns:
            Similarity score
        """
        if not indicators1 or not indicators2:
            return 0.0
        
        # Find common indicators
        common_keys = set(indicators1.keys()) & set(indicators2.keys())
        
        if not common_keys:
            return 0.0
        
        # Calculate similarity for each common indicator
        similarities = []
        
        for key in common_keys:
            val1 = indicators1[key]
            val2 = indicators2[key]
            
            # Normalize based on indicator type
            if key in ['RSI']:  # RSI is 0-100
                similarity = 1 - abs(val1 - val2) / 100
            elif key in ['MACD', 'MACD_Signal', 'MACD_Histogram']:  # MACD can vary widely
                similarity = 1 - abs(val1 - val2) / (abs(val1) + abs(val2) + 1e-8)
            else:  # Price-based indicators
                similarity = 1 - abs(val1 - val2) / (val1 + val2 + 1e-8)
            
            similarities.append(max(0, similarity))
        
        return np.mean(similarities) if similarities else 0.0
    
    def _calculate_market_similarity(
        self,
        conditions1: Dict[str, Any],
        conditions2: Dict[str, Any]
    ) -> float:
        """
        Calculate similarity between market conditions
        
        Args:
            conditions1: First market conditions
            conditions2: Second market conditions
            
        Returns:
            Similarity score
        """
        if not conditions1 or not conditions2:
            return 0.0
        
        # Find common conditions
        common_keys = set(conditions1.keys()) & set(conditions2.keys())
        
        if not common_keys:
            return 0.0
        
        similarities = []
        
        for key in common_keys:
            val1 = conditions1[key]
            val2 = conditions2[key]
            
            if isinstance(val1, str) and isinstance(val2, str):
                # String comparison (e.g., trend: "bullish", "bearish")
                similarity = 1.0 if val1.lower() == val2.lower() else 0.0
            elif isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                # Numeric comparison (e.g., volatility: 0.2, 0.3)
                similarity = 1 - abs(val1 - val2) / (abs(val1) + abs(val2) + 1e-8)
            else:
                # Mixed types or other - default similarity
                similarity = 0.5
            
            similarities.append(max(0, similarity))
        
        return np.mean(similarities) if similarities else 0.0
    
    def _calculate_temporal_similarity(self, date1: str, date2: str) -> float:
        """
        Calculate temporal similarity between dates
        
        Args:
            date1: First date (YYYY-MM-DD)
            date2: Second date (YYYY-MM-DD)
            
        Returns:
            Similarity score
        """
        try:
            from datetime import datetime
            
            date1_obj = datetime.strptime(date1, '%Y-%m-%d')
            date2_obj = datetime.strptime(date2, '%Y-%m-%d')
            
            # Calculate days difference
            days_diff = abs((date1_obj - date2_obj).days)
            
            # Convert to similarity (exponential decay)
            # Similarity decreases exponentially with time difference
            similarity = np.exp(-days_diff / 365)  # 1 year half-life
            
            return similarity
            
        except Exception as e:
            logger.warning(f"Error calculating temporal similarity: {e}")
            return 0.5  # Default similarity
    
    def _weighted_combination(self, similarities: Dict[str, float]) -> float:
        """
        Combine similarities using weighted average
        
        Args:
            similarities: Dictionary of similarity scores
            
        Returns:
            Combined similarity score
        """
        total_weight = 0
        weighted_sum = 0
        
        for component, similarity in similarities.items():
            if component == 'query_features':
                weight = self.weights.query_features
            elif component == 'technical_indicators':
                weight = self.weights.technical_indicators
            elif component == 'market_conditions':
                weight = self.weights.market_conditions
            elif component == 'temporal_proximity':
                weight = self.weights.temporal_proximity
            else:
                weight = 0
            
            weighted_sum += weight * similarity
            total_weight += weight
        
        if total_weight == 0:
            return 0.0
        
        return weighted_sum / total_weight
    
    def find_k_most_similar(
        self,
        query_features: List[float],
        query_technical_indicators: Dict[str, float],
        query_market_conditions: Dict[str, Any],
        query_date: str,
        cases: List[StockCase],
        k: int = 5,
        min_similarity: float = 0.5
    ) -> List[Tuple[StockCase, float]]:
        """
        Find k most similar cases
        
        Args:
            query_features: Query feature vector
            query_technical_indicators: Query technical indicators
            query_market_conditions: Query market conditions
            query_date: Query date
            cases: List of cases to search through
            k: Number of similar cases to return
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of tuples (case, similarity_score) sorted by similarity
        """
        logger.info(f"Finding {k} most similar cases from {len(cases)} cases")
        
        similarities = []
        
        for case in cases:
            similarity = self.calculate_similarity(
                query_features,
                query_technical_indicators,
                query_market_conditions,
                query_date,
                case
            )
            
            if similarity >= min_similarity:
                similarities.append((case, similarity))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        result = similarities[:k]
        
        logger.info(f"Found {len(result)} similar cases above threshold {min_similarity}")
        
        return result
    
    def calculate_feature_importance(
        self,
        cases: List[StockCase],
        target_column: str = 'accuracy_score'
    ) -> Dict[str, float]:
        """
        Calculate feature importance based on case outcomes
        
        Args:
            cases: List of cases with outcomes
            target_column: Column to use as target (accuracy_score, confidence_score, etc.)
            
        Returns:
            Dictionary mapping features to importance scores
        """
        logger.info("Calculating feature importance")
        
        # Extract features and targets
        features_data = []
        targets = []
        
        for case in cases:
            if hasattr(case, target_column) and getattr(case, target_column) is not None:
                features_data.append(case.query_features)
                targets.append(getattr(case, target_column))
        
        if len(features_data) < 10:  # Need minimum samples
            logger.warning("Insufficient cases for feature importance calculation")
            return {}
        
        features_matrix = np.array(features_data)
        targets_array = np.array(targets)
        
        # Calculate correlation between each feature and target
        feature_importance = {}
        
        for i in range(features_matrix.shape[1]):
            if i < len(case.query_features):
                feature_name = f"feature_{i}"
                correlation = np.corrcoef(features_matrix[:, i], targets_array)[0, 1]
                feature_importance[feature_name] = abs(correlation) if not np.isnan(correlation) else 0.0
        
        self.feature_importance = feature_importance
        
        logger.info("Feature importance calculated")
        
        return feature_importance
    
    def adaptive_similarity(
        self,
        query_features: List[float],
        query_technical_indicators: Dict[str, float],
        query_market_conditions: Dict[str, Any],
        query_date: str,
        case: StockCase,
        historical_performance: Optional[Dict[str, float]] = None
    ) -> float:
        """
        Calculate adaptive similarity that considers historical performance
        
        Args:
            query_features: Query feature vector
            query_technical_indicators: Query technical indicators
            query_market_conditions: Query market conditions
            query_date: Query date
            case: StockCase to compare against
            historical_performance: Historical performance metrics
            
        Returns:
            Adaptive similarity score
        """
        # Calculate base similarity
        base_similarity = self.calculate_similarity(
            query_features,
            query_technical_indicators,
            query_market_conditions,
            query_date,
            case
        )
        
        # Apply performance-based adjustment
        if historical_performance and case.accuracy_score is not None:
            # Boost similarity for cases with good historical performance
            performance_boost = case.accuracy_score * 0.1  # Up to 10% boost
            adjusted_similarity = min(1.0, base_similarity + performance_boost)
        else:
            adjusted_similarity = base_similarity
        
        return adjusted_similarity
    
    def get_similarity_explanation(
        self,
        query_features: List[float],
        query_technical_indicators: Dict[str, float],
        query_market_conditions: Dict[str, Any],
        query_date: str,
        case: StockCase
    ) -> Dict[str, Any]:
        """
        Get detailed explanation of similarity calculation
        
        Args:
            query_features: Query feature vector
            query_technical_indicators: Query technical indicators
            query_market_conditions: Query market conditions
            query_date: Query date
            case: StockCase to compare against
            
        Returns:
            Dictionary with similarity breakdown and explanation
        """
        similarities = {}
        
        # Calculate individual similarities
        similarities['query_features'] = self._calculate_feature_similarity(
            query_features, case.query_features
        )
        similarities['technical_indicators'] = self._calculate_technical_similarity(
            query_technical_indicators, case.technical_indicators
        )
        similarities['market_conditions'] = self._calculate_market_similarity(
            query_market_conditions, case.market_conditions
        )
        similarities['temporal_proximity'] = self._calculate_temporal_similarity(
            query_date, case.date
        )
        
        # Calculate weighted combination
        overall_similarity = self._weighted_combination(similarities)
        
        # Find strongest and weakest components
        strongest_component = max(similarities.items(), key=lambda x: x[1])
        weakest_component = min(similarities.items(), key=lambda x: x[1])
        
        explanation = {
            'overall_similarity': overall_similarity,
            'component_similarities': similarities,
            'weights': {
                'query_features': self.weights.query_features,
                'technical_indicators': self.weights.technical_indicators,
                'market_conditions': self.weights.market_conditions,
                'temporal_proximity': self.weights.temporal_proximity
            },
            'strongest_component': strongest_component,
            'weakest_component': weakest_component,
            'case_info': {
                'case_id': case.case_id,
                'ticker': case.ticker,
                'date': case.date,
                'recommendation': case.recommendation,
                'confidence_score': case.confidence_score
            }
        }
        
        return explanation

# Example usage
if __name__ == "__main__":
    # Initialize similarity engine
    engine = SimilarityEngine(SimilarityMethod.COMBINED)
    
    # Set custom weights
    weights = SimilarityWeights(
        query_features=0.5,
        technical_indicators=0.3,
        market_conditions=0.15,
        temporal_proximity=0.05
    )
    engine.set_weights(weights)
    
    print("Similarity engine initialized successfully")
