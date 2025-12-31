"""
Advanced Data Visualization Module
Creates interactive charts and visualizations for the stock prediction application
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedChartGenerator:
    """Advanced chart generator for stock market data visualization"""
    
    def __init__(self):
        self.color_palette = {
            'bullish': '#26A69A',
            'bearish': '#EF5350',
            'neutral': '#FFA726',
            'background': '#1E1E1E',
            'text': '#FFFFFF',
            'grid': '#404040'
        }
    
    def create_candlestick_chart(self, df, symbol, show_volume=True):
        """Create interactive candlestick chart with volume"""
        
        if df.empty:
            return go.Figure().add_annotation(text="No data available", 
                                            xref="paper", yref="paper",
                                            x=0.5, y=0.5, showarrow=False)
        
        if show_volume:
            fig = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                row_heights=[0.7, 0.3],
                subplot_titles=(f'{symbol} Stock Price', 'Volume')
            )
        else:
            fig = go.Figure()
        
        # Candlestick chart
        candlestick = go.Candlestick(
            x=df['date'],
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='Price',
            increasing_line_color=self.color_palette['bullish'],
            decreasing_line_color=self.color_palette['bearish']
        )
        
        if show_volume:
            fig.add_trace(candlestick, row=1, col=1)
            
            # Volume bars
            colors = ['green' if close >= open else 'red' 
                     for close, open in zip(df['close'], df['open'])]
            
            fig.add_trace(
                go.Bar(x=df['date'], y=df['volume'], name='Volume', 
                      marker_color=colors, opacity=0.7),
                row=2, col=1
            )
        else:
            fig.add_trace(candlestick)
        
        # Add moving averages if available
        if 'sma_20' in df.columns:
            fig.add_trace(
                go.Scatter(x=df['date'], y=df['sma_20'], 
                          name='SMA 20', line=dict(color='orange', width=1)),
                row=1, col=1
            )
        
        if 'sma_50' in df.columns:
            fig.add_trace(
                go.Scatter(x=df['date'], y=df['sma_50'], 
                          name='SMA 50', line=dict(color='blue', width=1)),
                row=1, col=1
            )
        
        # Update layout
        fig.update_layout(
            title=f'{symbol} Stock Analysis',
            xaxis_rangeslider_visible=False,
            height=600,
            template='plotly_white'
        )
        
        return fig
    
    def create_line_chart(self, df, symbol, chart_type='Line Chart'):
        """Create line or area chart"""
        
        if df.empty:
            return go.Figure().add_annotation(text="No data available", 
                                            xref="paper", yref="paper",
                                            x=0.5, y=0.5, showarrow=False)
        
        if chart_type == 'Area Chart':
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['date'], y=df['close'],
                fill='tonexty', fillcolor='rgba(38, 166, 154, 0.3)',
                line=dict(color=self.color_palette['bullish'], width=2),
                name='Close Price'
            ))
        else:
            fig = px.line(df, x='date', y='close', title=f'{symbol} Stock Price Trend')
            fig.update_traces(line_color=self.color_palette['bullish'])
        
        fig.update_layout(
            title=f'{symbol} {chart_type}',
            xaxis_title='Date',
            yaxis_title='Price ($)',
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def create_rsi_chart(self, df):
        """Create RSI (Relative Strength Index) chart"""
        
        fig = go.Figure()
        
        if 'rsi_14' in df.columns and not df['rsi_14'].isna().all():
            # RSI line
            fig.add_trace(go.Scatter(
                x=df['date'], y=df['rsi_14'],
                name='RSI',
                line=dict(color='purple', width=2)
            ))
            
            # Overbought/Oversold levels
            fig.add_hline(y=70, line_dash="dash", line_color="red", 
                         annotation_text="Overbought (70)")
            fig.add_hline(y=30, line_dash="dash", line_color="green", 
                         annotation_text="Oversold (30)")
            fig.add_hline(y=50, line_dash="dot", line_color="gray", 
                         annotation_text="Neutral (50)")
        else:
            # Generate sample RSI data for demonstration
            if not df.empty:
                rsi_data = 50 + 20 * np.sin(np.arange(len(df)) * 0.1) + np.random.normal(0, 5, len(df))
                rsi_data = np.clip(rsi_data, 0, 100)
                
                fig.add_trace(go.Scatter(
                    x=df['date'], y=rsi_data,
                    name='RSI (Simulated)',
                    line=dict(color='purple', width=2)
                ))
        
        fig.update_layout(
            title='Relative Strength Index (RSI)',
            xaxis_title='Date',
            yaxis_title='RSI',
            yaxis=dict(range=[0, 100]),
            template='plotly_white',
            height=300
        )
        
        return fig
    
    def create_volume_chart(self, df):
        """Create volume analysis chart"""
        
        if df.empty:
            return go.Figure().add_annotation(text="No volume data available", 
                                            xref="paper", yref="paper",
                                            x=0.5, y=0.5, showarrow=False)
        
        fig = go.Figure()
        
        # Volume bars with color coding
        colors = []
        for i in range(len(df)):
            if i > 0:
                if df.iloc[i]['close'] >= df.iloc[i-1]['close']:
                    colors.append('green')
                else:
                    colors.append('red')
            else:
                colors.append('blue')
        
        fig.add_trace(go.Bar(
            x=df['date'], y=df['volume'],
            name='Volume',
            marker_color=colors,
            opacity=0.7
        ))
        
        # Add volume moving average if available
        if 'volume_sma_20' in df.columns:
            fig.add_trace(go.Scatter(
                x=df['date'], y=df['volume_sma_20'],
                name='Volume SMA 20',
                line=dict(color='orange', width=2)
            ))
        
        fig.update_layout(
            title='Trading Volume Analysis',
            xaxis_title='Date',
            yaxis_title='Volume',
            template='plotly_white',
            height=300
        )
        
        return fig
    
    def create_model_comparison_chart(self, results_df):
        """Create model performance comparison chart"""
        
        if results_df.empty:
            return go.Figure().add_annotation(text="No model results available", 
                                            xref="paper", yref="paper",
                                            x=0.5)
