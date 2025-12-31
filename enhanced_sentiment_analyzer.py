"""
Enhanced Sentiment Analysis Engine
Advanced financial sentiment analysis with multiple algorithms
"""

import pandas as pd
import numpy as np
from textblob import TextBlob
import re
from datetime import datetime
from typing import List, Dict
import logging
from collections import Counter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedSentimentAnalyzer:
    """Enhanced sentiment analysis for financial news with multiple algorithms"""
    
    def __init__(self):
        # Financial sentiment lexicons with weights
        self.bullish_words = {
            'strong': 2.0, 'growth': 1.8, 'profit': 2.2, 'gain': 1.5, 'rally': 2.0,
            'surge': 2.5, 'bullish': 2.8, 'optimistic': 1.8, 'positive': 1.5, 'buy': 2.0,
            'upgrade': 2.2, 'outperform': 2.0, 'beat': 2.5, 'exceed': 2.0, 'boom': 2.8,
            'breakthrough': 2.5, 'momentum': 1.8, 'accelerate': 2.0, 'soar': 2.8,
            'expansion': 1.8, 'recovery': 2.0, 'uptrend': 2.2, 'breakout': 2.5,
            'bullish': 2.8, 'confident': 1.9, 'improve': 1.7, 'success': 1.8
        }
        
        self.bearish_words = {
            'weak': -1.8, 'decline': -2.0, 'loss': -2.2, 'fall': -1.5, 'crash': -2.8,
            'bearish': -2.8, 'pessimistic': -1.8, 'negative': -1.5, 'sell': -2.0,
            'downgrade': -2.2, 'underperform': -2.0, 'miss': -2.0, 'concern': -1.5,
            'risk': -1.2, 'volatility': -1.0, 'uncertainty': -1.3, 'warning': -2.0,
            'disappointing': -2.2, 'plunge': -2.8, 'slump': -2.5, 'tumble': -2.2,
            'worrying': -1.7, 'trouble': -1.9, 'struggle': -1.8, 'challenge': -1.3
        }
        
        # Intensifiers and modifiers
        self.intensifiers = {
            'very': 1.5, 'extremely': 2.0, 'highly': 1.8, 'significantly': 1.8,
            'substantially': 2.0, 'dramatically': 2.2, 'considerably': 1.7,
            'remarkably': 1.9, 'exceptionally': 2.1, 'tremendously': 2.0
        }
        
        self.negations = {
            'not', 'no', 'never', 'none', 'nobody', 'nothing', 'neither',
            'nowhere', 'hardly', 'scarcely', 'barely', 'doesn\'t', 'isn\'t',
            'wasn\'t', 'shouldn\'t', 'wouldn\'t', 'couldn\'t', 'won\'t', 'can\'t'
        }
        
        # Market context modifiers
        self.market_contexts = {
            'earnings': 1.5, 'revenue': 1.3, 'guidance': 1.8, 'forecast': 1.2,
            'analyst': 1.4, 'target': 1.3, 'estimate': 1.2, 'consensus': 1.1,
            'dividend': 1.2, 'buyback': 1.3, 'merger': 1.4, 'acquisition': 1.3
        }
    
    def analyze_sentiment(self, text):
        """
        Comprehensive sentiment analysis using multiple methods
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with sentiment scores and metrics
        """
        
        if not text or not text.strip():
            return self._empty_sentiment_result()
        
        # Clean and preprocess text
        cleaned_text = self._preprocess_text(text)
        
        # Multiple sentiment analysis methods
        textblob_score = self._textblob_sentiment(cleaned_text)
        lexicon_score = self._lexicon_sentiment(cleaned_text)
        pattern_score = self._pattern_sentiment(cleaned_text)
        context_score = self._context_sentiment(cleaned_text)
        
        # Weighted combination of methods
        final_score = (
            0.25 * textblob_score +
            0.35 * lexicon_score +
            0.25 * pattern_score +
            0.15 * context_score
        )
        
        # Normalize to [-1, 1] range
        final_score = max(-1.0, min(1.0, final_score))
        
        # Calculate confidence based on method agreement
        scores = [textblob_score, lexicon_score, pattern_score, context_score]
        confidence = self._calculate_confidence(scores)
        
        # Determine sentiment label
        sentiment_label = self._get_sentiment_label(final_score)
        
        return {
            'sentiment_score': final_score,
            'sentiment_label': sentiment_label,
            'confidence': confidence,
            'textblob_score': textblob_score,
            'lexicon_score': lexicon_score,
            'pattern_score': pattern_score,
            'context_score': context_score,
            'word_count': len(cleaned_text.split()),
            'analysis_timestamp': datetime.now().isoformat()
        }
    
    def _preprocess_text(self, text):
        """Preprocess text for sentiment analysis"""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove excessive punctuation but keep sentence structure
        text = re.sub(r'[^\w\s\.\!\?]', ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def _textblob_sentiment(self, text):
        """TextBlob-based sentiment analysis"""
        try:
            blob = TextBlob(text)
            return blob.sentiment.polarity
        except:
            return 0.0
    
    def _lexicon_sentiment(self, text):
        """Lexicon-based sentiment analysis with financial terms"""
        
        words = text.split()
        if not words:
            return 0.0
        
        sentiment_score = 0.0
        processed_words = 0
        
        i = 0
        while i < len(words):
            word = words[i]
            
            # Check for negation in previous 2 words
            negation_found = False
            if i > 0 and words[i-1] in self.negations:
                negation_found = True
            elif i > 1 and words[i-2] in self.negations:
                negation_found = True
            
            # Check for intensifier in previous word
            intensifier = 1.0
            if i > 0 and words[i-1] in self.intensifiers:
                intensifier = self.intensifiers[words[i-1]]
            
            # Calculate word sentiment
            word_sentiment = 0.0
            
            if word in self.bullish_words:
                word_sentiment = self.bullish_words[word] * intensifier
            elif word in self.bearish_words:
                word_sentiment = self.bearish_words[word] * intensifier
            
            # Apply negation
            if negation_found and word_sentiment != 0:
                word_sentiment *= -0.8
            
            sentiment_score += word_sentiment
            if word_sentiment != 0:
                processed_words += 1
            
            i += 1
        
        # Normalize by number of sentiment words found
        if processed_words > 0:
            return sentiment_score / processed_words / 3.0  # Normalize to roughly [-1, 1]
        else:
            return 0.0
    
    def _pattern_sentiment(self, text):
        """Pattern-based sentiment analysis for financial context"""
        
        # Financial patterns with sentiment implications
        positive_patterns = [
            r'beat\s+estimates?', r'exceeded?\s+expectations?', r'strong\s+earnings?',
            r'revenue\s+growth', r'profit\s+margin\s+expanded?', r'raised?\s+guidance',
            r'analyst\s+upgrade', r'price\s+target\s+(?:raised?|increased?)',
            r'outperform\s+(?:market|sector)', r'above\s+consensus',
            r'strong\s+demand', r'market\s+share\s+(?:gain|increase)',
            r'cash\s+flow\s+positive', r'dividend\s+(?:increase|raise)'
        ]
        
        negative_patterns = [
            r'missed?\s+estimates?', r'below\s+expectations?', r'weak\s+earnings?',
            r'revenue\s+decline', r'profit\s+warning', r'lowered?\s+guidance',
            r'analyst\s+downgrade', r'price\s+target\s+(?:cut|reduced?|lowered?)',
            r'underperform\s+(?:market|sector)', r'below\s+consensus',
            r'weak\s+demand', r'market\s+share\s+(?:loss|decline)',
            r'cash\s+flow\s+negative', r'dividend\s+(?:cut|suspend)'
        ]
        
        positive_score = 0
        negative_score = 0
        
        for pattern in positive_patterns:
            matches = len(re.findall(pattern, text))
            positive_score += matches * 0.5
        
        for pattern in negative_patterns:
            matches = len(re.findall(pattern, text))
            negative_score += matches * 0.5
        
        if positive_score + negative_score == 0:
            return 0.0
        
        return (positive_score - negative_score) / (positive_score + negative_score)
    
    def _context_sentiment(self, text):
        """Context-aware sentiment analysis using market context"""
        
        words = text.split()
        context_score = 0.0
        context_weight = 0.0
        
        for i, word in enumerate(words):
            if word in self.market_contexts:
                # Look for sentiment words near market context words
                window_start = max(0, i - 3)
                window_end = min(len(words), i + 4)
                
                window_text = ' '.join(words[window_start:window_end])
                window_sentiment = self._lexicon_sentiment(window_text)
                
                if window_sentiment != 0:
                    weight = self.market_contexts[word]
                    context_score += window_sentiment * weight
                    context_weight += weight
        
        if context_weight > 0:
            return context_score / context_weight
        else:
            return 0.0
    
    def _calculate_confidence(self, scores):
        """Calculate confidence based on agreement between methods"""
        
        if not scores:
            return 0.0
        
        # Remove zero scores (neutral)
        non_zero_scores = [s for s in scores if abs(s) > 0.05]
        
        if len(non_zero_scores) < 2:
            return 0.5  # Low confidence if few methods agree
        
        # Calculate standard deviation
        std_dev = np.std(non_zero_scores)
        
        # Convert to confidence (lower std_dev = higher confidence)
        confidence = 1.0 / (1.0 + std_dev * 2)
        
        return min(1.0, max(0.0, confidence))
    
    def _get_sentiment_label(self, score):
        """Convert sentiment score to human-readable label"""
        
        if score > 0.3:
            return "Very Positive"
        elif score > 0.1:
            return "Positive"
        elif score > -0.1:
            return "Neutral"
        elif score > -0.3:
            return "Negative"
        else:
            return "Very Negative"
    
    def _empty_sentiment_result(self):
        """Return empty sentiment result"""
        return {
            'sentiment_score': 0.0,
            'sentiment_label': 'Neutral',
            'confidence': 0.0,
            'textblob_score': 0.0,
            'lexicon_score': 0.0,
            'pattern_score': 0.0,
            'context_score': 0.0,
            'word_count': 0,
            'analysis_timestamp': datetime.now().isoformat()
        }
    
    def analyze_batch(self, articles):
        """Analyze sentiment for a batch of articles"""
        
        analyzed_articles = []
        
        for article in articles:
            # Combine title and content for analysis
            text_to_analyze = f"{article.get('title', '')} {article.get('content', '')} {article.get('summary', '')}"
            
            # Analyze sentiment
            sentiment_result = self.analyze_sentiment(text_to_analyze)
            
            # Add sentiment data to article
            enhanced_article = article.copy()
            enhanced_article.update(sentiment_result)
            
            analyzed_articles.append(enhanced_article)
        
        return analyzed_articles
    
    def get_aggregate_sentiment(self, articles):
        """Calculate aggregate sentiment metrics for a list of articles"""
        
        if not articles:
            return {
                'avg_sentiment': 0.0,
                'sentiment_distribution': {},
                'total_articles': 0,
                'confidence_weighted_sentiment': 0.0
            }
        
        # Extract sentiment scores and confidences
        sentiment_scores = [a.get('sentiment_score', 0.0) for a in articles]
        confidences = [a.get('confidence', 0.0) for a in articles]
        sentiment_labels = [a.get('sentiment_label', 'Neutral') for a in articles]
        
        # Calculate metrics
        avg_sentiment = np.mean(sentiment_scores)
        
        # Confidence-weighted average
        if sum(confidences) > 0:
            confidence_weighted_sentiment = sum(s * c for s, c in zip(sentiment_scores, confidences)) / sum(confidences)
        else:
            confidence_weighted_sentiment = avg_sentiment
        
        # Distribution of sentiment labels
        sentiment_distribution = dict(Counter(sentiment_labels))
        
        return {
            'avg_sentiment': avg_sentiment,
            'confidence_weighted_sentiment': confidence_weighted_sentiment,
            'sentiment_distribution': sentiment_distribution,
            'total_articles': len(articles),
            'sentiment_std': np.std(sentiment_scores),
            'positive_ratio': len([s for s in sentiment_scores if s > 0.1]) / len(sentiment_scores),
            'negative_ratio': len([s for s in sentiment_scores if s < -0.1]) / len(sentiment_scores)
        }
    
    def extract_key_phrases(self, articles, top_n=10):
        """Extract key phrases from analyzed articles"""
        
        all_text = ' '.join([
            f"{article.get('title', '')} {article.get('content', '')}" 
            for article in articles
        ])
        
        # Clean text
        clean_text = self._preprocess_text(all_text)
        words = clean_text.split()
        
        # Remove common stop words
        stop_words = {
            'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
            'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had',
            'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
            'must', 'can', 'that', 'this', 'these', 'those'
        }
        
        # Filter words
        filtered_words = [word for word in words if word not in stop_words and len(word) > 3]
        
        # Count word frequencies
        word_counts = Counter(filtered_words)
        
        # Get sentiment-bearing words
        sentiment_words = []
        for word, count in word_counts.most_common(top_n * 2):
            if word in self.bullish_words or word in self.bearish_words:
                sentiment_type = 'Bullish' if word in self.bullish_words else 'Bearish'
                sentiment_words.append({
                    'word': word,
                    'count': count,
                    'type': sentiment_type,
                    'weight': self.bullish_words.get(word, self.bearish_words.get(word, 0))
                })
        
        return {
            'top_words': word_counts.most_common(top_n),
            'sentiment_words': sentiment_words[:top_n],
            'total_words': len(filtered_words)
        }
