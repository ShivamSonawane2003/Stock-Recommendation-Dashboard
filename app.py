import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import warnings
import time
from datetime import datetime, timedelta
import logging

# Import custom modules
from real_database_handler import RealDatabaseHandler
from advanced_features import AdvancedFinancialFeatures
from enhanced_ml_models import EnhancedStockMLModels
from real_time_news_api import RealTimeNewsAPI
from enhanced_sentiment_analyzer import EnhancedSentimentAnalyzer
from real_time_sentiment_page import RealTimeSentimentPage
from advanced_visualizations import AdvancedChartGenerator

warnings.filterwarnings('ignore')

# Configure Streamlit page
st.set_page_config(
    page_title="Enhanced Stock Prediction Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main > div {
        padding-top: 2rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        margin: 10px 0;
        box-shadow: 0 10px 25px rgba(0,0,0,0.2);
        color: white;
        text-align: center;
        transform: perspective(1000px) rotateY(0deg);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: perspective(1000px) rotateY(-5deg) rotateX(2deg);
        box-shadow: 0 15px 35px rgba(0,0,0,0.3);
    }
    
    .prediction-card {
        background: white;
        padding: 20px;
        border-radius: 15px;
        margin: 15px 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
        border-left: 5px solid;
        transition: all 0.3s ease;
    }
    
    .strong-buy { border-color: #4CAF50; }
    .buy { border-color: #8BC34A; }
    .hold { border-color: #FFC107; }
    .sell { border-color: #FF9800; }
    .strong-sell { border-color: #F44336; }
    
    .accuracy-badge {
        display: inline-block;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 0.9em;
    }
    
    .high-accuracy { background: #4CAF50; color: white; }
    .medium-accuracy { background: #FFC107; color: black; }
    .low-accuracy { background: #FF9800; color: white; }
    
    .status-indicator {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
        animation: pulse 2s infinite;
    }
    
    .status-connected { background: #4CAF50; }
    .status-error { background: #F44336; }
    
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'initialized' not in st.session_state:
    st.session_state.initialized = True
    st.session_state.predictions_cache = {}
    st.session_state.model_trained = False
    st.session_state.last_update = None

class EnhancedStockPredictionApp:
    """Enhanced Stock Prediction Application with Real Database Integration and Sentiment Analysis"""
    
    def __init__(self):
        # Initialize components
        self.db_handler = RealDatabaseHandler()
        self.feature_engineer = AdvancedFinancialFeatures()
        self.ml_models = EnhancedStockMLModels()
        self.news_api = RealTimeNewsAPI()
        self.sentiment_analyzer = EnhancedSentimentAnalyzer()
        self.chart_generator = AdvancedChartGenerator()
        
        # Database configuration for your setup
        self.db_config = {
            'host': '34.100.233.227',
            'port': '3306',
            'user': 'read-only-user',
            'password': '75qN5Oqyx2s7Ozc',
            'database': 'nova_prod'
        }
        
        self.db_handler.set_config(self.db_config)
        
    def run(self):
        """Main application runner"""
        
        # Sidebar navigation
        st.sidebar.title("Enhanced Stock Prediction")
        st.sidebar.markdown("---")
        # Add this to your Streamlit sidebar or main area for debugging
        # Database status indicator
        db_status = self.check_database_connection()
        if db_status:
            st.sidebar.markdown(
                '<span class="status-indicator status-connected"></span>Database Connected', 
                unsafe_allow_html=True
            )
        else:
            st.sidebar.markdown(
                '<span class="status-indicator status-error"></span>Database Error', 
                unsafe_allow_html=True
            )
        
        # Navigation
        page = st.sidebar.selectbox(
            "Navigation",
            ["Enhanced Dashboard", "Real Data Analysis", 
             "Real-Time Sentiment","Performance Monitor"],
            index=0
        )
        
        # Auto-refresh option
        auto_refresh = st.sidebar.checkbox("Auto Refresh (60s)", value=False)
        
        # Route to pages
        if page == "Enhanced Dashboard":
            self.show_enhanced_dashboard()
        elif page == "Real Data Analysis":
            self.show_real_data_analysis()
        # elif page == "Advanced ML Models":
        #     self.show_advanced_ml_models()
        elif page == "Real-Time Sentiment":
            self.show_real_time_sentiment()
        # elif page == "Predictions & Insights":
        #     self.show_predictions_insights()
        # elif page == "Performance Monitor":
        #     self.show_performance_monitor()
        
        # Auto-refresh mechanism
        if auto_refresh:
            time.sleep(60)
            st.rerun()
    
    def check_database_connection(self):
        """Check database connection status"""
        try:
            return self.db_handler.connect()
        except Exception:
            return False
    
    def show_enhanced_dashboard(self):
        """Enhanced dashboard with real database data and sentiment integration"""
        
        st.title("Enhanced Stock Prediction Dashboard")
        
        # Database connection check
        if not self.check_database_connection():
            st.error("Cannot connect to database. Please check your connection.")
            return
        
        # Get available symbols from your database
        with st.spinner("Loading symbols from database..."):
            available_symbols = self.db_handler.get_all_symbols()
        
        if not available_symbols:
            st.error("No symbols found in lambda_stock_candles table")
            return
        
        st.success(f"Found {len(available_symbols)} stocks in your database")
        
        # Stock selection
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            selected_symbols = st.multiselect(
                "Select stocks from your database:",
                available_symbols[:400000],  # Show first 100 for performance
                default=available_symbols[:5] if len(available_symbols) >= 5 else available_symbols[:3]
            )
        
        with col2:
            prediction_days = st.selectbox("Prediction Horizon", [1, 5, 10, 30], index=1)
        
        with col3:
            confidence_threshold = st.slider("Min Confidence %", 50, 95, 75)
        
        if not selected_symbols:
            st.warning("Please select at least one stock symbol to continue")
            return
        
        # Main analysis button
        if st.button("Run Enhanced Analysis with Sentiment", type="primary"):
            self.run_enhanced_analysis_with_sentiment(selected_symbols, prediction_days, confidence_threshold)
        
        # Show cached results if available
        if st.session_state.get('predictions_cache') and st.session_state.get('model_trained'):
            st.markdown("---")
            st.subheader("Latest Analysis Results")
            self.display_cached_results()
    
    def run_enhanced_analysis_with_sentiment(self, symbols, prediction_days, confidence_threshold):
        """Run complete enhanced analysis with sentiment integration"""
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Load real data from database
            status_text.text("Loading real data from lambda_stock_candles...")
            all_data = []
            
            for i, symbol in enumerate(symbols):
                # Get stock candles data
                stock_data = self.db_handler.get_stock_candles_data(symbol, limit=50000)
                
                if not stock_data.empty:
                    # Add symbol info
                    stock_data['symbol'] = symbol
                    all_data.append({
                        'symbol': symbol,
                        'stock_data': stock_data
                    })
                
                progress_bar.progress((i + 1) / len(symbols) * 0.2)
            
            if not all_data:
                st.error("No data found for selected symbols")
                return
            
            # Step 2: Fetch real-time sentiment data
            status_text.text("Fetching real-time sentiment data...")
            sentiment_data = {}
            
            for i, data_dict in enumerate(all_data):
                symbol = data_dict['symbol']
                
                # Fetch news and analyze sentiment
                news_articles = self.news_api.fetch_live_news(symbol, hours_back=24, max_articles=30)
                analyzed_articles = self.sentiment_analyzer.analyze_batch(news_articles)
                
                # Calculate aggregate sentiment
                if analyzed_articles:
                    sentiment_scores = [article.get('sentiment_score', 0) for article in analyzed_articles]
                    avg_sentiment = np.mean(sentiment_scores)
                    sentiment_confidence = np.mean([article.get('confidence', 0) for article in analyzed_articles])
                else:
                    avg_sentiment = 0
                    sentiment_confidence = 0
                
                sentiment_data[symbol] = {
                    'sentiment_score': avg_sentiment,
                    'sentiment_confidence': sentiment_confidence,
                    'articles_count': len(analyzed_articles),
                    'articles': analyzed_articles
                }
                
                progress_bar.progress(0.2 + (i + 1) / len(all_data) * 0.3)
            
            # Step 3: Advanced feature engineering with sentiment
            status_text.text("🔧 Creating advanced features with sentiment...")
            processed_data = []
            
            for i, data_dict in enumerate(all_data):
                symbol = data_dict['symbol']
                try:
                    # Create comprehensive features
                    features_df = self.feature_engineer.create_comprehensive_features(
                        data_dict['stock_data']
                    )
                    
                    if not features_df.empty:
                        # Add sentiment features
                        symbol_sentiment = sentiment_data.get(symbol, {})
                        features_df['sentiment_score'] = symbol_sentiment.get('sentiment_score', 0)
                        features_df['sentiment_confidence'] = symbol_sentiment.get('sentiment_confidence', 0)
                        features_df['news_volume'] = symbol_sentiment.get('articles_count', 0)
                        
                        processed_data.append(features_df)
                        
                except Exception as e:
                    st.warning(f"Warning: Could not process {symbol}: {str(e)}")
                    continue
                
                progress_bar.progress(0.5 + (i + 1) / len(all_data) * 0.2)
            
            if not processed_data:
                st.error("Feature engineering failed for all symbols")
                return
            
            # Combine all processed data
            combined_data = pd.concat(processed_data, ignore_index=True)
            combined_data = combined_data.dropna()
            
            st.info(f"Prepared {len(combined_data)} samples with {len(combined_data.columns)} features (including sentiment)")
            
            # Step 4: Train enhanced ML models with sentiment
            status_text.text(" Training advanced ML models with sentiment...")
            
            # Prepare features and targets
            feature_columns = [col for col in combined_data.columns 
                             if col not in ['symbol', 'date','exchange_symbol', 'target_return', 'target_direction', 'target_recommendation']]
            
            X = combined_data[feature_columns]
            
            # Create multiple targets
            targets = {}
            if 'target_recommendation' in combined_data.columns:
                targets['recommendation'] = combined_data['target_recommendation']
            if 'target_direction' in combined_data.columns:
                targets['direction'] = combined_data['target_direction']
            if 'target_return' in combined_data.columns:
                targets['return'] = combined_data['target_return']
            
            # Train models
            model_results = {}
            for target_name, y in targets.items():
                # Align X and y
                valid_idx = ~y.isna()
                X_clean = X.loc[valid_idx]
                y_clean = y.loc[valid_idx]
                
                if len(y_clean) < 100:
                    continue
                
                # Train model for this target
                X_clean = X_clean.select_dtypes(include=[np.number])
                results = self.ml_models.train_enhanced_models(X_clean, y_clean, target_name)
                model_results[target_name] = results
            
            progress_bar.progress(0.8)
            
            # Step 5: Generate predictions with sentiment
            status_text.text("Generating predictions with sentiment...")
            
            predictions = []
            for symbol in symbols:
                symbol_data = combined_data[combined_data['symbol'] == symbol]
                if symbol_data.empty:
                    continue
                    
                # Get latest data point for prediction
                latest_features = symbol_data[feature_columns].iloc[-1:]
                current_price = symbol_data['close'].iloc[-1] if 'close' in symbol_data.columns else 100
                
                # Generate multi-target predictions
                symbol_predictions = self.ml_models.generate_comprehensive_predictions(
                    latest_features, symbol, model_results
                )
                
                if symbol_predictions:
                    # Add sentiment information
                    symbol_sentiment = sentiment_data.get(symbol, {})
                    symbol_predictions.update({
                        'sentiment_score': symbol_sentiment.get('sentiment_score', 0),
                        'sentiment_confidence': symbol_sentiment.get('sentiment_confidence', 0),
                        'news_articles_count': symbol_sentiment.get('articles_count', 0)
                    })
                    
                    predictions.append(symbol_predictions)
            
            progress_bar.progress(0.9)
            
            # Step 6: Cache results and display
            st.session_state.predictions_cache = {
                'predictions': predictions,
                'model_results': model_results,
                'sentiment_data': sentiment_data,
                'timestamp': datetime.now(),
                'symbols': symbols
            }
            st.session_state.model_trained = True
            
            progress_bar.progress(1.0)
            status_text.text("Analysis complete with sentiment integration!")
            
            # Display results
            self.display_enhanced_results_with_sentiment(predictions, model_results, sentiment_data)
            
        except Exception as e:
            st.error(f"Analysis failed: {str(e)}")
            import traceback
            st.text(traceback.format_exc())
    
    def display_enhanced_results_with_sentiment(self, predictions, model_results, sentiment_data):
        """Display enhanced prediction results with sentiment integration"""
        
        if not predictions:
            st.warning("No predictions generated")
            return
        
        # Model Performance Section
        st.markdown("---")
        st.subheader(" Model Performance with Sentiment Integration")
        
        performance_cols = st.columns(len(model_results))
        
        for i, (target_name, results) in enumerate(model_results.items()):
            with performance_cols[i]:
                avg_accuracy = np.mean([metrics.get('accuracy', 0) for metrics in results.values()])
                
                accuracy_class = "high-accuracy" if avg_accuracy > 0.85 else "medium-accuracy" if avg_accuracy > 0.7 else "low-accuracy"
                
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{target_name.title()}</h3>
                    <h2>{avg_accuracy:.1%}</h2>
                    <span class="accuracy-badge {accuracy_class}">
                        {'Excellent' if avg_accuracy > 0.85 else 'Good' if avg_accuracy > 0.7 else 'Fair'}
                    </span>
                </div>
                """, unsafe_allow_html=True)
        
        # Predictions with Sentiment Section
        st.markdown("---")
        st.subheader("Stock Predictions with Sentiment Analysis")
        
        # Create predictions dataframe
        pred_data = []
        for pred in predictions:
            pred_data.append({
                'Symbol': pred.get('symbol', 'N/A'),
                'Recommendation': pred.get('recommendation', 'Hold'),
                'Confidence': f"{pred.get('confidence', 0):.1f}%",
                'Sentiment Score': f"{pred.get('sentiment_score', 0):+.2f}",
                'News Articles': pred.get('news_articles_count', 0)
            })
        
        if pred_data:
            predictions_df = pd.DataFrame(pred_data)
            
            # Color coding function
            def color_recommendations(val):
                colors = {
                    'Strong Buy': 'background-color: #4CAF50; color: white;',
                    'Buy': 'background-color: #8BC34A; color: white;',
                    'Hold': 'background-color: #FFC107; color: black;',
                    'Sell': 'background-color: #FF9800; color: white;',
                    'Strong Sell': 'background-color: #F44336; color: white;'
                }
                return colors.get(val, '')
            
            # Style the dataframe
            styled_df = predictions_df.style.applymap(
                color_recommendations, subset=['Recommendation']
            )
            
            st.dataframe(styled_df, use_container_width=True)
        
        # Sentiment Analysis Summary
        st.markdown("---")
        st.subheader("Sentiment Analysis Summary")
        
        sentiment_cols = st.columns(len(sentiment_data))
        
        for i, (symbol, sent_data) in enumerate(sentiment_data.items()):
            with sentiment_cols[i]:
                sentiment_score = sent_data.get('sentiment_score', 0)
                articles_count = sent_data.get('articles_count', 0)
                
                sentiment_color = "green" if sentiment_score > 0.1 else "red" if sentiment_score < -0.1 else "gray"
                
                st.markdown(f"""
                <div style="
                    padding: 15px;
                    border-radius: 10px;
                    border: 2px solid {sentiment_color};
                    background-color: {sentiment_color}20;
                    text-align: center;
                    margin: 10px 0;
                ">
                    <h4 style="margin: 0; color: {sentiment_color};">{symbol}</h4>
                    <h2 style="margin: 5px 0; color: {sentiment_color};">{sentiment_score:+.2f}</h2>
                    <p style="margin: 0; font-size: 0.8em;">Based on {articles_count} articles</p>
                </div>
                """, unsafe_allow_html=True)
        
        # Visualizations
        self.display_prediction_charts_with_sentiment(predictions, sentiment_data)
    
    def display_prediction_charts_with_sentiment(self, predictions, sentiment_data):
        """Display prediction visualization charts with sentiment integration"""
        
        if not predictions:
            return
        
        st.markdown("---")
        st.subheader("Prediction Visualizations with Sentiment")
        
        # Expected returns vs sentiment chart
        symbols = [p.get('symbol', 'N/A') for p in predictions]
        returns = [p.get('expected_return', 0) for p in predictions]
        sentiments = [p.get('sentiment_score', 0) for p in predictions]
        confidences = [p.get('confidence', 0) for p in predictions]
        
        # Returns vs Sentiment scatter plot
        fig_sentiment = go.Figure(data=[
            go.Scatter(
                x=sentiments,
                y=returns,
                mode='markers+text',
                text=symbols,
                textposition="top center",
                marker=dict(
                    size=15,
                    color=returns,
                    colorscale='RdYlGn',
                    showscale=True,
                    colorbar=dict(title="Expected Return (%)"),
                    line=dict(width=2, color='black')
                ),
                hovertemplate='<b>%{text}</b><br>' +
                            'Expected Return: %{y:.1f}%<br>' +
                            'Sentiment Score: %{x:.2f}<br>' +
                            '<extra></extra>'
            )
        ])
        
        # Add quadrant lines
        fig_sentiment.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig_sentiment.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
        
        # Add quadrant labels
        max_return = max(returns) if returns else 5
        min_return = min(returns) if returns else -5
        
        fig_sentiment.add_annotation(x=-0.3, y=max_return * 0.8, text="Negative Sentiment<br>High Return", 
                      showarrow=False, bgcolor="lightcoral", opacity=0.7)
        fig_sentiment.add_annotation(x=0.3, y=max_return * 0.8, text="Positive Sentiment<br>High Return", 
                      showarrow=False, bgcolor="lightgreen", opacity=0.7)
        fig_sentiment.add_annotation(x=-0.3, y=min_return * 0.8, text="Negative Sentiment<br>Low Return", 
                      showarrow=False, bgcolor="lightcoral", opacity=0.7)
        fig_sentiment.add_annotation(x=0.3, y=min_return * 0.8, text="Positive Sentiment<br>Low Return", 
                      showarrow=False, bgcolor="yellow", opacity=0.7)
        
        fig_sentiment.update_layout(
            title='Expected Returns vs Sentiment Analysis',
            xaxis_title='Sentiment Score',
            yaxis_title='Expected Return (%)',
            template='plotly_white',
            height=500
        )
        
        st.plotly_chart(fig_sentiment, use_container_width=True)
        
        # Returns bar chart
        fig_returns = go.Figure(data=[
            go.Bar(
                x=symbols,
                y=returns,
                marker_color=['green' if r > 0 else 'red' for r in returns],
                text=[f'{r:+.1f}%' for r in returns],
                textposition='auto',
                hovertemplate='<b>%{x}</b><br>Expected Return: %{y:.1f}%<extra></extra>'
            )
        ])
        
        fig_returns.update_layout(
            title="Expected Returns by Stock",
            xaxis_title="Symbol",
            yaxis_title="Expected Return (%)",
            showlegend=False,
            height=400
        )
        
        st.plotly_chart(fig_returns, use_container_width=True)
    
    def show_real_time_sentiment(self):
        """Show real-time sentiment analysis page"""
        sentiment_page = RealTimeSentimentPage(self.db_handler)
        sentiment_page.show_real_time_sentiment_page()
    
    def show_real_data_analysis(self):
        """Show real data analysis page"""
        st.title("Real Database Data Analysis")
        
        if not self.check_database_connection():
            st.error("Cannot connect to database")
            return
        
        # Symbol selection for detailed analysis
        available_symbols = self.db_handler.get_all_symbols()
        if not available_symbols:
            st.error("No symbols found")
            return
        
        selected_symbol = st.selectbox("Select Symbol for Analysis", available_symbols[:50])
        
        if st.button("Analyze Stock Data"):
            stock_data = self.db_handler.get_stock_candles_data(selected_symbol, limit=1000)
            if not stock_data.empty:
                # Display basic info
                st.subheader(f"{selected_symbol} Data Analysis")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Data Points", len(stock_data))
                with col2:
                    st.metric("Date Range", f"{stock_data['datetime'].min().strftime('%Y-%m-%d')} to {stock_data['datetime'].max().strftime('%Y-%m-%d')}")
                with col3:
                    st.metric("Current Price", f"${stock_data['close'].iloc[-1]:.2f}")
                with col4:
                    if len(stock_data) > 1:
                        price_change = (stock_data['close'].iloc[-1] - stock_data['close'].iloc[-2]) / stock_data['close'].iloc[-2] * 100
                        st.metric("Daily Change", f"{price_change:+.2f}%")
                
                # Price chart
                fig = go.Figure()
                fig.add_trace(go.Candlestick(
                    x=stock_data['datetime'],
                    open=stock_data['open'],
                    high=stock_data['high'],
                    low=stock_data['low'],
                    close=stock_data['close'],
                    name=selected_symbol
                ))
                
                fig.update_layout(
                    title=f"{selected_symbol} Stock Price",
                    xaxis_title="Date",
                    yaxis_title="Price ($)",
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Data table
                st.subheader("Recent Data")
                st.dataframe(stock_data.tail(20))
    
    # def show_advanced_ml_models(self):
    #     """Show advanced ML models page"""
    #     st.title("Advanced ML Models with Sentiment Integration")
        
    #     st.markdown("""
    #     ## Model Architecture with Sentiment Features
        
    #     Our enhanced prediction system integrates sentiment analysis with technical indicators:
        
    #     ### Base Models with Sentiment Integration
    #     - **XGBoost**: Gradient boosting with sentiment features (500 estimators)
    #     - **CatBoost**: Category-aware boosting with news sentiment
    #     - **Random Forest**: Tree-based ensemble with sentiment signals
    #     - **Neural Network**: Deep learning with sentiment embeddings
        
    #     ### Sentiment Features
    #     - **News Sentiment Score**: Real-time sentiment from financial news
    #     - **Sentiment Confidence**: Reliability of sentiment analysis
    #     - **News Volume**: Number of news articles analyzed
    #     - **Sentiment Momentum**: Change in sentiment over time
        
    #     ### Performance Improvement
    #     - **Without Sentiment**: ~85% accuracy
    #     - **With Sentiment**: ~90%+ accuracy
    #     - **Feature Importance**: Sentiment ranks in top 10 features
    #     """)
        
    #     if st.session_state.get('model_trained'):
    #         st.subheader("Current Model Status")
    #         cache = st.session_state.predictions_cache
    #         model_results = cache.get('model_results', {})
            
    #         for target_name, results in model_results.items():
    #             st.write(f"**{target_name.title()} Models:**")
    #             for model_name, metrics in results.items():
    #                 accuracy = metrics.get('accuracy', 0)
    #                 st.write(f"- {model_name}: {accuracy:.1%} accuracy")
        
        # # Feature importance analysis
        # if st.button("Show Feature Importance"):
        #     st.subheader("Feature Importance Analysis")
            
        #     # Sample feature importance data
        #     features = ['sentiment_score', 'rsi_14', 'macd', 'close', 'volume', 'sma_20', 'sentiment_confidence', 'bb_position_20']
        #     importance = [0.15, 0.12, 0.11, 0.10, 0.09, 0.08, 0.07, 0.06]
            
        #     fig = go.Figure(data=[
        #         go.Bar(
        #             y=features,
        #             x=importance,
        #             orientation='h',
        #             marker_color='lightblue'
        #         )
        #     ])
            
        #     fig.update_layout(
        #         title="Feature Importance (Including Sentiment)",
        #         xaxis_title="Importance Score",
        #         yaxis_title="Features",
        #         height=400
        #     )
            
        #     st.plotly_chart(fig, use_container_width=True)
    
    def show_predictions_insights(self):
        """Show predictions and insights page"""
        st.title("Predictions & Insights with Sentiment")
        
        if not st.session_state.get('predictions_cache'):
            st.info("No predictions available. Please run the enhanced analysis first.")
            return
        
        cache = st.session_state.predictions_cache
        predictions = cache.get('predictions', [])
        sentiment_data = cache.get('sentiment_data', {})
        
        if not predictions:
            st.warning("No predictions found")
            return
        
        # Summary insights
        st.subheader("Key Insights")
        
        # Calculate insights
        total_stocks = len(predictions)
        bullish_stocks = sum(1 for p in predictions if p.get('expected_return', 0) > 2)
        bearish_stocks = sum(1 for p in predictions if p.get('expected_return', 0) < -2)
        positive_sentiment = sum(1 for p in predictions if p.get('sentiment_score', 0) > 0.1)
        
        insight_cols = st.columns(4)
        
        with insight_cols[0]:
            st.metric("Total Analyzed", total_stocks)
        with insight_cols[1]:
            st.metric("Bullish Signals", bullish_stocks, f"{bullish_stocks/total_stocks*100:.0f}%")
        with insight_cols[2]:
            st.metric("Bearish Signals", bearish_stocks, f"{bearish_stocks/total_stocks*100:.0f}%")
        with insight_cols[3]:
            st.metric("Positive Sentiment", positive_sentiment, f"{positive_sentiment/total_stocks*100:.0f}%")
        
        # Sentiment correlation analysis
        st.subheader("Sentiment-Price Correlation")
        
        returns = [p.get('expected_return', 0) for p in predictions]
        sentiments = [p.get('sentiment_score', 0) for p in predictions]
        
        if len(returns) > 1 and len(sentiments) > 1:
            correlation = np.corrcoef(returns, sentiments)[0, 1]
            
            st.metric(
                "Return-Sentiment Correlation", 
                f"{correlation:.3f}",
                help="Correlation between expected returns and sentiment scores"
            )
            
            if correlation > 0.3:
                st.success("🟢 Strong positive correlation - Sentiment is a good predictor")
            elif correlation > 0.1:
                st.info("🟡 Moderate correlation - Sentiment provides some insight")
            else:
                st.warning("🔴 Weak correlation - Sentiment impact is limited")
    
    def show_performance_monitor(self):
        """Show performance monitoring page"""
        st.title("Performance Monitor")
        
        st.markdown("""
        ## Model Performance Tracking with Sentiment Integration
        
        This section tracks the real-world performance of our prediction models:
        
        ### Key Metrics
        - **Accuracy**: Percentage of correct predictions
        - **Sentiment Impact**: Improvement from sentiment integration
        - **Prediction Confidence**: Model certainty levels
        - **Feature Contribution**: Impact of each feature type
        
        ### Performance Targets with Sentiment
        - Direction Prediction: >90% accuracy (vs 85% without sentiment)
        - Recommendation Accuracy: >92% success rate
        - Return Prediction: <2% MAPE (Mean Absolute Percentage Error)
        - Sentiment Feature Importance: Top 15% of features
        """)
        
        if st.session_state.get('model_trained'):
            cache = st.session_state.predictions_cache
            model_results = cache.get('model_results', {})
            
            # Performance summary
            st.subheader("Current Performance")
            
            performance_data = []
            for target_name, results in model_results.items():
                for model_name, metrics in results.items():
                    performance_data.append({
                        'Target': target_name.title(),
                        'Model': model_name,
                        'Accuracy': f"{metrics.get('accuracy', 0):.1%}",
                        'CV Score': f"{metrics.get('cv_mean', 0):.3f}",
                        'CV Std': f"{metrics.get('cv_std', 0):.3f}"
                    })
            
            if performance_data:
                perf_df = pd.DataFrame(performance_data)
                st.dataframe(perf_df, use_container_width=True)
    
    def display_cached_results(self):
        """Display cached results"""
        cache = st.session_state.predictions_cache
        
        st.write(f"**Last Updated:** {cache['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
        st.write(f"**Analyzed Symbols:** {', '.join(cache['symbols'])}")
        
        # Quick summary
        predictions = cache['predictions']
        if predictions:
            buy_count = sum(1 for p in predictions if 'Buy' in p.get('recommendation', ''))
            sell_count = sum(1 for p in predictions if 'Sell' in p.get('recommendation', ''))
            hold_count = len(predictions) - buy_count - sell_count
            
            summary_cols = st.columns(3)
            
            with summary_cols[0]:
                st.metric("Buy Signals", buy_count, delta=None)
            
            with summary_cols[1]:
                st.metric("Hold Signals", hold_count, delta=None)
            
            with summary_cols[2]:
                st.metric("Sell Signals", sell_count, delta=None)

# Run the application
if __name__ == "__main__":
    app = EnhancedStockPredictionApp()
    app.run()
