"""
Advanced Financial Feature Engineering
Creates 50+ technical indicators and features for ML models
"""

import pandas as pd
import numpy as np
try:
    import talib
except ImportError:
    talib = None
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedFinancialFeatures:
    """Advanced feature engineering for financial time series"""
    
    def __init__(self):
        self.feature_names = []
        
    def create_comprehensive_features(self, stock_data, recommendation_data=None):
        """Create comprehensive feature set from stock data"""
        
        if stock_data.empty:
            logger.warning("Empty stock data provided")
            return pd.DataFrame()
        
        try:
            # Start with base data
            df = stock_data.copy()
            
            # Ensure we have required columns
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            if not all(col in df.columns for col in required_cols):
                logger.error("❌ Missing required columns in stock data")
                return pd.DataFrame()
            
            # Sort by date to ensure proper time series order
            if 'date' in df.columns:
                df = df.sort_values('date').reset_index(drop=True)
            
            # Basic price features
            df = self._add_basic_price_features(df)
            
            # Technical indicators
            df = self._add_technical_indicators(df)
            
            # Volume features
            df = self._add_volume_features(df)
            
            # Volatility features
            df = self._add_volatility_features(df)
            
            # Momentum features
            df = self._add_momentum_features(df)
            
            # Statistical features
            df = self._add_statistical_features(df)
            
            # Time-based features
            df = self._add_time_features(df)
            
            # Recommendation features if available
            if recommendation_data is not None and not recommendation_data.empty:
                df = self._add_recommendation_features(df, recommendation_data)
            
            # Create target variables
            df = self._create_target_variables(df)
            
            # Remove rows with insufficient data (first 50 rows typically)
            df = df.iloc[50:].reset_index(drop=True)
            
            logger.info(f"✅ Created {len(df.columns)} features for {len(df)} samples")
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Feature creation failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return pd.DataFrame()
    
    def _add_basic_price_features(self, df):
        """Add basic price-based features"""
        
        # Price changes
        df['price_change'] = df['close'] - df['close'].shift(1)
        df['price_change_pct'] = df['close'].pct_change()
        
        # High-Low spread
        df['hl_spread'] = (df['high'] - df['low']) / df['close']
        df['oc_spread'] = (df['close'] - df['open']) / df['open']
        
        # Gap analysis
        df['gap_up'] = (df['open'] > df['close'].shift(1)).astype(int)
        df['gap_down'] = (df['open'] < df['close'].shift(1)).astype(int)
        df['gap_size'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)
        
        # Price position within day's range
        df['price_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        df['price_position'] = df['price_position'].fillna(0.5)
        
        return df
    
    def _add_technical_indicators(self, df):
        """Add comprehensive technical indicators"""
        
        high = df['high'].values
        low = df['low'].values
        close = df['close'].values
        volume = df['volume'].values
        open_price = df['open'].values
        
        if talib is not None:
            # Moving Averages with TA-Lib
            for period in [5, 10, 20, 50, 100]:
                df[f'sma_{period}'] = talib.SMA(close, timeperiod=period)
                df[f'ema_{period}'] = talib.EMA(close, timeperiod=period)
                
                # MA relationships
                df[f'price_vs_sma_{period}'] = close / df[f'sma_{period}'] - 1
                
                if period <= 50:
                    df[f'sma_{period}_slope'] = df[f'sma_{period}'].diff(5)
            
            # MACD
            macd, macdsignal, macdhist = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
            df['macd'] = macd
            df['macd_signal'] = macdsignal
            df['macd_histogram'] = macdhist
            
            # RSI
            for period in [14, 21]:
                df[f'rsi_{period}'] = talib.RSI(close, timeperiod=period)
            
            # Bollinger Bands
            bb_upper, bb_middle, bb_lower = talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2)
            df['bb_upper_20'] = bb_upper
            df['bb_middle_20'] = bb_middle
            df['bb_lower_20'] = bb_lower
            df['bb_width_20'] = (bb_upper - bb_lower) / bb_middle
            df['bb_position_20'] = (close - bb_lower) / (bb_upper - bb_lower)
            
            # Stochastic
            slowk, slowd = talib.STOCH(high, low, close)
            df['stoch_k'] = slowk
            df['stoch_d'] = slowd
            
            # ADX
            df['adx'] = talib.ADX(high, low, close, timeperiod=14)
            
            # CCI
            df['cci'] = talib.CCI(high, low, close, timeperiod=14)
            
            # Williams %R
            df['williams_r'] = talib.WILLR(high, low, close, timeperiod=14)
            
        else:
            # Fallback implementations without TA-Lib
            logger.warning("TA-Lib not available, using simplified indicators")
            
            # Simple Moving Averages
            for period in [5, 10, 20, 50]:
                df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
                df[f'price_vs_sma_{period}'] = df['close'] / df[f'sma_{period}'] - 1
            
            # Simple RSI
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['rsi_14'] = 100 - (100 / (1 + rs))
            
            # Simple Bollinger Bands
            df['bb_middle_20'] = df['close'].rolling(window=20).mean()
            bb_std = df['close'].rolling(window=20).std()
            df['bb_upper_20'] = df['bb_middle_20'] + (bb_std * 2)
            df['bb_lower_20'] = df['bb_middle_20'] - (bb_std * 2)
            df['bb_position_20'] = (df['close'] - df['bb_lower_20']) / (df['bb_upper_20'] - df['bb_lower_20'])
        
        return df
    
    def _add_volume_features(self, df):
        """Add volume-based features"""
        
        volume = df['volume'].values
        close = df['close'].values
        
        # Volume moving averages
        for period in [10, 20, 50]:
            df[f'volume_sma_{period}'] = df['volume'].rolling(window=period).mean()
            df[f'volume_ratio_{period}'] = df['volume'] / df[f'volume_sma_{period}']
        
        # Volume indicators
        if talib is not None:
            df['obv'] = talib.OBV(close, volume)
            df['ad'] = talib.AD(df['high'].values, df['low'].values, close, volume)
        else:
            # Simple OBV
            obv = [0]
            for i in range(1, len(close)):
                if close[i] > close[i-1]:
                    obv.append(obv[-1] + volume[i])
                elif close[i] < close[i-1]:
                    obv.append(obv[-1] - volume[i])
                else:
                    obv.append(obv[-1])
            df['obv'] = obv
        
        # VWAP approximation
        df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum()
        df['price_vs_vwap'] = df['close'] / df['vwap'] - 1
        
        # Volume spikes
        df['volume_spike'] = (df['volume'] > df['volume_sma_20'] * 2).astype(int)
        
        return df
    
    def _add_volatility_features(self, df):
        """Add volatility-based features"""
        
        # True Range
        df['tr1'] = df['high'] - df['low']
        df['tr2'] = abs(df['high'] - df['close'].shift(1))
        df['tr3'] = abs(df['low'] - df['close'].shift(1))
        df['true_range'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
        
        # ATR
        for period in [14, 20]:
            df[f'atr_{period}'] = df['true_range'].rolling(window=period).mean()
            df[f'atr_ratio_{period}'] = df[f'atr_{period}'] / df['close']
        
        # Historical volatility
        for period in [10, 20, 30]:
            returns = df['close'].pct_change()
            df[f'volatility_{period}'] = returns.rolling(period).std() * np.sqrt(252)
        
        # Clean up temporary columns
        df.drop(['tr1', 'tr2', 'tr3'], axis=1, inplace=True, errors='ignore')
        
        return df
    
    def _add_momentum_features(self, df):
        """Add momentum-based features"""
        
        # Price momentum
        for period in [5, 10, 20]:
            df[f'momentum_{period}'] = df['close'] / df['close'].shift(period) - 1
        
        # Rate of change
        for period in [5, 10]:
            df[f'roc_{period}'] = df['close'].pct_change(periods=period)
        
        # Acceleration
        df['price_acceleration'] = df['price_change'].diff()
        
        return df
    
    def _add_statistical_features(self, df):
        """Add statistical features"""
        
        # Rolling statistics
        for window in [10, 20]:
            df[f'close_std_{window}'] = df['close'].rolling(window).std()
            df[f'close_skew_{window}'] = df['close'].rolling(window).skew()
            
            # Z-score
            rolling_mean = df['close'].rolling(window).mean()
            rolling_std = df['close'].rolling(window).std()
            df[f'close_zscore_{window}'] = (df['close'] - rolling_mean) / rolling_std
        
        # Percentile ranks
        for window in [20, 50]:
            df[f'close_pctrank_{window}'] = df['close'].rolling(window).rank(pct=True)
        
        return df
    
    def _add_time_features(self, df):
        """Add time-based features"""
        
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            
            # Day of week
            df['day_of_week'] = df['date'].dt.dayofweek
            df['is_monday'] = (df['day_of_week'] == 0).astype(int)
            df['is_friday'] = (df['day_of_week'] == 4).astype(int)
            
            # Month effects
            df['month'] = df['date'].dt.month
            df['quarter'] = df['date'].dt.quarter
            
            # Trading day of month
            df['day_of_month'] = df['date'].dt.day
        
        return df
    
    def _add_recommendation_features(self, df, rec_data):
        """Add analyst recommendation features if available"""
        
        if rec_data.empty:
            return df
        
        try:
            # Merge recommendation data
            rec_data['date'] = pd.to_datetime(rec_data['date'])
            df_with_rec = df.merge(rec_data, on='date', how='left', suffixes=('', '_rec'))
            
            # Forward fill recommendation data
            rec_columns = ['strong_buy', 'buy', 'hold', 'sell', 'strong_sell']
            for col in rec_columns:
                if col in df_with_rec.columns:
                    df_with_rec[col] = df_with_rec[col].fillna(method='ffill')
            
            # Calculate recommendation score
            total_recs = df_with_rec[rec_columns].sum(axis=1)
            
            weights = {'strong_buy': 2, 'buy': 1, 'hold': 0, 'sell': -1, 'strong_sell': -2}
            weighted_score = 0
            for col, weight in weights.items():
                if col in df_with_rec.columns:
                    weighted_score += df_with_rec[col].fillna(0) * weight
            
            df_with_rec['analyst_score'] = weighted_score / (total_recs + 1e-6)
            
            return df_with_rec
            
        except Exception as e:
            logger.warning(f"⚠️ Could not add recommendation features: {e}")
            return df
    
    def _create_target_variables(self, df):
        """Create target variables for ML models"""
        
        # Future return targets
        df['target_return_1d'] = df['close'].shift(-1) / df['close'] - 1
        df['target_return_5d'] = df['close'].shift(-5) / df['close'] - 1
        
        # Direction target
        df['target_direction'] = (df['target_return_1d'] > 0).astype(int)
        
        # Multi-class recommendation target based on 5-day returns
        def create_recommendation_target(ret):
            if pd.isna(ret):
                return np.nan
            elif ret > 0.05:  # > 5% gain
                return 4  # Strong Buy
            elif ret > 0.02:  # 2-5% gain
                return 3  # Buy
            elif ret > -0.02:  # -2% to 2%
                return 2  # Hold
            elif ret > -0.05:  # -5% to -2%
                return 1  # Sell
            else:  # < -5%
                return 0  # Strong Sell
        
        df['target_recommendation'] = df['target_return_5d'].apply(create_recommendation_target)
        
        return df
    
    def prepare_ml_features(self, df):
        """Prepare features for ML models"""
        
        if df.empty:
            return pd.DataFrame(), []
        
        # Remove non-feature columns
        exclude_columns = [
            'symbol', 'date', 'exchange_symbol',
            'target_return_1d', 'target_return_5d', 'target_direction', 'target_recommendation'
        ]
        
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        # Create feature matrix
        X = df[feature_columns].copy()
        
        # Handle infinite values
        X = X.replace([np.inf, -np.inf], np.nan)
        
        # Fill remaining NaN values with column means
        for col in X.columns:
            if X[col].isna().any():
                X[col] = X[col].fillna(X[col].mean())
        
        self.feature_names = feature_columns
        
        return X, feature_columns
