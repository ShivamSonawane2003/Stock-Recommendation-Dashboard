"""
Real Database Handler for lambda_stock_candles table
Handles direct connection to your MySQL database with fallback to yfinance
"""

import mysql.connector
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import yfinance as yf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealDatabaseHandler:
    """Handles real MySQL database connections and data retrieval"""
    
    def __init__(self):
        self.connection = None
        self.config = None
        
    def set_config(self, config):
        """Set database configuration"""
        self.config = config
        
    def connect(self):
        """Establish database connection"""
        if not self.config:
            return False
            
        try:
            if self.connection and self.connection.is_connected():
                return True
                
            self.connection = mysql.connector.connect(**self.config)
            logger.info("✅ Database connection established")
            return True
        except mysql.connector.Error as e:
            logger.error(f"❌ Database connection failed: {e}")
            return False
    
    def get_all_symbols(self):
        """Get all available symbols from lambda_stock_candles table"""
        
        if not self.connection or not self.connection.is_connected():
            if not self.connect():
                return []
        
        try:
            query = """
            SELECT DISTINCT company_symbol 
            FROM nova_prod.lambda_stock_candles WHERE exchange_symbol = 'XNAS' 
            AND company_symbol IS NOT NULL
            ORDER BY company_symbol;
            """
            
            cursor = self.connection.cursor()
            cursor.execute(query)
            results = cursor.fetchall()
            cursor.close()
            
            symbols = [row[0] for row in results if row[0]]
            logger.info(f"📊 Found {len(symbols)} symbols in database")
            
            return symbols
            
        except Exception as e:
            logger.error(f"❌ Error fetching symbols: {e}")
            return []
    
    def get_stock_candles_data(self, symbol, limit=1000):
        """Retrieve stock candle data from your database"""
        if not self.connection or not self.connection.is_connected():
            if not self.connect():
                return self._fallback_to_yfinance(symbol, limit)
        try:
            query = """
            SELECT company_symbol, datetime, o AS open, h AS high, l AS low, c AS close, v AS volume, exchange_symbol
            FROM nova_prod.lambda_stock_candles 
            WHERE company_symbol = %s AND exchange_symbol = 'XNAS'
            AND datetime IS NOT NULL
            ORDER BY datetime DESC 
            LIMIT %s
            """
            df = pd.read_sql(query, self.connection, params=(symbol, limit))
            if df.empty:
                logger.warning(f"⚠️ No data found for {symbol} in database")
                return self._fallback_to_yfinance(symbol, limit)
                # Rename and convert datetime
                df['date'] = pd.to_datetime(df['datetime'])
                # Ensure numeric columns are of proper type
                numeric_columns = ['open', 'high', 'low', 'close', 'volume']
                for col in numeric_columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    # Sort by new 'date' column ascending
                    df = df.sort_values('date').reset_index(drop=True)
                    # Drop rows with missing price data
                    df = df.dropna(subset=['open', 'high', 'low', 'close'])
                    # Rename and reorder columns
                    df.rename(columns={'company_symbol': 'symbol'}, inplace=True)
                    df = df[['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'exchange_symbol']]
            logger.info(f"📊 Retrieved {len(df)} records for {symbol}")
            return df
        except Exception as e:
            logger.error(f"❌ Database error for {symbol}: {e}")
            return self._fallback_to_yfinance(symbol, limit)

    
    def get_recommendation_trends_data(self, symbol, limit=100):
        """Retrieve recommendation trends data if available"""
        
        if not self.connection or not self.connection.is_connected():
            if not self.connect():
                return pd.DataFrame()
        
        try:
            query = """
            SELECT company_symbol, datetime, strong_buy, buy, hold, sell, strong_sell
            FROM nova_prod.recommendation_trends 
            WHERE company_symbol = %s AND exchange_symbol = 'XNAS'
            ORDER BY datetime DESC 
            LIMIT %s
            """
            
            df = pd.read_sql(query, self.connection, params=(symbol, limit))
            
            if not df.empty:
                df['datetime'] = pd.to_datetime(df['date'])
                df = df.sort_values('date').reset_index(drop=True)
                
            return df
            
        except Exception as e:
            logger.warning(f"⚠️ No recommendation data for {symbol}: {e}")
            return pd.DataFrame()
    
    def _fallback_to_yfinance(self, symbol, limit):
        """Fallback to yfinance when database is unavailable"""
        
        try:
            logger.info(f"📡 Falling back to yfinance for {symbol}")
            
            # Calculate period based on limit
            if limit <= 100:
                period = "3mo"
            elif limit <= 500:
                period = "1y"
            elif limit <= 1000:
                period = "2y"
            else:
                period = "5y"
            
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval="1d")
            
            if df.empty:
                logger.warning(f"⚠️ No yfinance data for {symbol}")
                return pd.DataFrame()
            
            # Standardize column names to match database schema
            df = df.rename(columns={
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume'
            })
            
            # Add required columns
            df['symbol'] = symbol
            df['exchange_symbol'] = 'XNAS'
            df.reset_index(inplace=True)
            df['date'] = pd.to_datetime(df['Date'])
            
            # Clean up columns
            if 'Date' in df.columns:
                df.drop('Date', axis=1, inplace=True)
            
            # Keep only required columns in proper order
            required_cols = ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'exchange_symbol']
            available_cols = [col for col in required_cols if col in df.columns]
            df = df[available_cols]
            
            # Limit to requested number of records
            df = df.tail(limit)
            
            logger.info(f"📡 Retrieved {len(df)} records from yfinance for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"❌ yfinance fallback failed for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_latest_price(self, symbol):
        """Get the latest price for a symbol"""
        
        stock_data = self.get_stock_candles_data(symbol, limit=1)
        
        if stock_data.empty:
            return None
        
        return {
            'symbol': symbol,
            'price': stock_data['close'].iloc[-1],
            'date': stock_data['date'].iloc[-1],
            'volume': stock_data['volume'].iloc[-1]
        }
    
    def get_multiple_stocks_data(self, symbols, limit=1000):
        """Get data for multiple stocks efficiently"""
        
        all_data = []
        
        for symbol in symbols:
            stock_data = self.get_stock_candles_data(symbol, limit)
            if not stock_data.empty:
                all_data.append(stock_data)
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            
            return combined_df
        
        return pd.DataFrame()
    
    def close(self):
        """Close database connection"""
        if self.connection and self.connection.is_connected():
            self.connection.close()
            logger.info("🔌 Database connection closed")
