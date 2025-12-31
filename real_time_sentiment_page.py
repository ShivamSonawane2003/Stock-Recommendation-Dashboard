"""
Real-Time Sentiment Analysis Page
Integrates with Typesense API for live financial news sentiment analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from datetime import datetime, timedelta
import asyncio
import time
from collections import Counter

# Import custom modules
from real_time_news_api import RealTimeNewsAPI
from enhanced_sentiment_analyzer import EnhancedSentimentAnalyzer

class RealTimeSentimentPage:
    """Real-time sentiment analysis page with live API integration"""
    
    def __init__(self, db_handler):
        self.db_handler = db_handler
        self.news_api = RealTimeNewsAPI()
        self.sentiment_analyzer = EnhancedSentimentAnalyzer()
        
        # Initialize session state
        if 'sentiment_cache' not in st.session_state:
            st.session_state.sentiment_cache = {}
        if 'last_sentiment_update' not in st.session_state:
            st.session_state.last_sentiment_update = None
    
    def show_real_time_sentiment_page(self):
        """Main real-time sentiment analysis page"""
        
        st.title("💭 Real-Time Sentiment Analysis")
        st.markdown("Live financial news sentiment analysis using Typesense API")
        
        # API Status Check
        self._show_api_status()
        
        # Configuration Panel
        with st.expander("🔧 Configuration", expanded=False):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                hours_back = st.selectbox(
                    "Time Period",
                    [1, 3, 6, 12, 24, 48, 72],
                    index=4,
                    help="Hours of historical data to analyze"
                )
            
            with col2:
                max_articles = st.slider(
                    "Max Articles per Symbol",
                    min_value=10,
                    max_value=100,
                    value=50,
                    help="Maximum number of articles to fetch per symbol"
                )
            
            with col3:
                auto_refresh = st.checkbox(
                    "Auto Refresh (60s)",
                    value=False,
                    help="Automatically refresh sentiment data"
                )
        
        # Symbol Selection
        st.subheader("📊 Stock Selection")
        
        available_symbols = self.db_handler.get_all_symbols()
        if not available_symbols:
            st.error("❌ No symbols available from database")
            return
        
        # Multi-column symbol selection
        col1, col2 = st.columns([3, 1])
        
        with col1:
            selected_symbols = st.multiselect(
                "Select stocks for real-time sentiment analysis:",
                available_symbols[:100],
                default=available_symbols[:3] if len(available_symbols) >= 3 else available_symbols,
                help="Choose stocks to analyze sentiment for"
            )
        
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)  # Spacing
            if st.button("🚀 Analyze Sentiment", type="primary", use_container_width=True):
                if selected_symbols:
                    self._run_real_time_analysis(selected_symbols, hours_back, max_articles)
                else:
                    st.warning("Please select at least one stock symbol")
        
        if not selected_symbols:
            st.info("👆 Please select stocks above to begin sentiment analysis")
            return
        
        # Main Content Tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📰 Live News Feed", 
            "📊 Sentiment Dashboard", 
            "📈 Trend Analysis",
            "🔍 Deep Dive",
            "⚡ Real-Time Monitor"
        ])
        
        # Check if we have cached sentiment data
        has_data = bool(st.session_state.sentiment_cache.get('analyzed_articles'))
        
        with tab1:
            if has_data:
                self._show_live_news_feed()
            else:
                st.info("Click 'Analyze Sentiment' button above to load live news data")
        
        with tab2:
            if has_data:
                self._show_sentiment_dashboard()
            else:
                st.info("No sentiment data available. Run analysis first.")
        
        with tab3:
            if has_data:
                self._show_trend_analysis()
            else:
                st.info("No trend data available. Run analysis first.")
        
        with tab4:
            if has_data:
                self._show_deep_dive_analysis()
            else:
                st.info("No analysis data available. Run analysis first.")
        
        with tab5:
            self._show_real_time_monitor(selected_symbols, auto_refresh)
        
        # Auto-refresh mechanism
        if auto_refresh and selected_symbols:
            time.sleep(60)
            st.rerun()
    
    def _show_api_status(self):
        """Show API connection status"""
        
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            if st.session_state.get('last_sentiment_update'):
                last_update = st.session_state.last_sentiment_update.strftime('%Y-%m-%d %H:%M:%S')
                st.success(f"🟢 API Connected | Last Update: {last_update}")
            else:
                st.info("🟡 API Ready | No recent updates")
        
        with col2:
            if st.button("🔄 Test Connection"):
                self._test_api_connection()
        
        with col3:
            if st.button("🗑️ Clear Cache"):
                st.session_state.sentiment_cache = {}
                st.session_state.last_sentiment_update = None
                st.success("Cache cleared!")
    
    def _test_api_connection(self):
        """Test API connection with a sample request"""
        
        try:
            test_articles = self.news_api.fetch_live_news('AAPL', hours_back=1, max_articles=1)
            
            if test_articles:
                st.success(f"✅ API Connection Successful! Found {len(test_articles)} test article(s)")
            else:
                st.warning("⚠️ API Connected but no data returned (this may be normal)")
                
        except Exception as e:
            st.error(f"❌ API Connection Failed: {str(e)}")
    
    def _run_real_time_analysis(self, symbols, hours_back, max_articles):
        """Run real-time sentiment analysis"""
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            status_text.text("🔍 Fetching live news data...")
            
            # Fetch news for all symbols
            all_news = self.news_api.fetch_multiple_symbols(symbols, hours_back)
            
            progress_bar.progress(0.3)
            status_text.text("🧠 Analyzing sentiment...")
            
            # Analyze sentiment for all articles
            analyzed_data = {}
            all_analyzed_articles = []
            
            for symbol, articles in all_news.items():
                if articles:
                    # Limit articles if needed
                    limited_articles = articles[:max_articles]
                    
                    # Analyze sentiment
                    analyzed_articles = self.sentiment_analyzer.analyze_batch(limited_articles)
                    analyzed_data[symbol] = analyzed_articles
                    all_analyzed_articles.extend(analyzed_articles)
                else:
                    analyzed_data[symbol] = []
            
            progress_bar.progress(0.7)
            status_text.text("📊 Generating insights...")
            
            # Calculate aggregate metrics
            aggregate_metrics = {}
            for symbol, articles in analyzed_data.items():
                aggregate_metrics[symbol] = self.sentiment_analyzer.get_aggregate_sentiment(articles)
            
            # Cache results
            st.session_state.sentiment_cache = {
                'analyzed_articles': all_analyzed_articles,
                'analyzed_data': analyzed_data,
                'aggregate_metrics': aggregate_metrics,
                'symbols': symbols,
                'fetch_time': datetime.now(),
                'hours_back': hours_back
            }
            
            st.session_state.last_sentiment_update = datetime.now()
            
            progress_bar.progress(1.0)
            status_text.text("✅ Analysis complete!")
            
            # Show quick summary
            total_articles = len(all_analyzed_articles)
            avg_sentiment = np.mean([a.get('sentiment_score', 0) for a in all_analyzed_articles]) if all_analyzed_articles else 0
            
            st.success(f"📊 Analyzed {total_articles} articles | Average Sentiment: {avg_sentiment:.2f}")
            
        except Exception as e:
            st.error(f"❌ Analysis failed: {str(e)}")
            import traceback
            st.text(traceback.format_exc())
    
    def _show_live_news_feed(self):
        """Show live news feed with sentiment scores"""
        
        st.subheader("📰 Live Financial News Feed")
        
        cache = st.session_state.sentiment_cache
        analyzed_articles = cache.get('analyzed_articles', [])
        
        if not analyzed_articles:
            st.warning("No articles available")
            return
        
        # News feed controls
        col1, col2, col3 = st.columns(3)
        
        with col1:
            sort_by = st.selectbox(
                "Sort by:",
                ["Newest First", "Sentiment Score", "Confidence", "Relevance"]
            )
        
        with col2:
            filter_sentiment = st.selectbox(
                "Filter by Sentiment:",
                ["All", "Positive", "Negative", "Very Positive", "Very Negative", "Neutral"]
            )
        
        with col3:
            articles_to_show = st.slider("Articles to Display:", 5, 50, 20)
        
        # Sort articles
        if sort_by == "Newest First":
            sorted_articles = sorted(analyzed_articles, key=lambda x: x.get('datetime', 0), reverse=True)
        elif sort_by == "Sentiment Score":
            sorted_articles = sorted(analyzed_articles, key=lambda x: x.get('sentiment_score', 0), reverse=True)
        elif sort_by == "Confidence":
            sorted_articles = sorted(analyzed_articles, key=lambda x: x.get('confidence', 0), reverse=True)
        else:  # Relevance
            sorted_articles = sorted(analyzed_articles, key=lambda x: x.get('relevance_score', 0), reverse=True)
        
        # Filter articles
        if filter_sentiment != "All":
            sorted_articles = [a for a in sorted_articles if a.get('sentiment_label') == filter_sentiment]
        
        # Display articles
        sorted_articles = sorted_articles[:articles_to_show]
        
        for i, article in enumerate(sorted_articles):
            self._display_news_article(article, i)
    
    def _display_news_article(self, article, index):
        """Display individual news article with sentiment analysis"""
        
        sentiment_score = article.get('sentiment_score', 0)
        sentiment_label = article.get('sentiment_label', 'Neutral')
        confidence = article.get('confidence', 0)
        
        # Color based on sentiment
        if sentiment_score > 0.2:
            border_color = "#4CAF50"
            bg_color = "#E8F5E8"
        elif sentiment_score < -0.2:
            border_color = "#F44336"
            bg_color = "#FFEBEE"
        else:
            border_color = "#FFC107"
            bg_color = "#FFF8E1"
        
        with st.expander(
            f"📄 {article.get('title', 'Untitled')} ({article.get('symbol', 'N/A')}) - {sentiment_label}",
            expanded=index < 3  # Expand first 3 articles
        ):
            
            # Article info columns
            col1, col2 = st.columns([3, 1])
            
            with col1:
                # Article content
                st.markdown(f"**Source:** {article.get('source', 'Unknown')}")
                st.markdown(f"**Date:** {article.get('date', 'Unknown')}")
                
                if article.get('content'):
                    st.markdown(f"**Content:**")
                    st.write(article['content'][:500] + "..." if len(article['content']) > 500 else article['content'])
                
                if article.get('url'):
                    st.markdown(f"[🔗 Read Full Article]({article['url']})")
            
            with col2:
                # Sentiment visualization
                st.markdown(f"""
                <div style="
                    padding: 15px;
                    border-radius: 10px;
                    border: 2px solid {border_color};
                    background-color: {bg_color};
                    text-align: center;
                ">
                    <h4 style="margin: 0; color: {border_color};">Sentiment Analysis</h4>
                    <h2 style="margin: 5px 0; color: {border_color};">{sentiment_score:.2f}</h2>
                    <p style="margin: 0; font-weight: bold; color: {border_color};">{sentiment_label}</p>
                    <p style="margin: 5px 0; font-size: 0.8em;">Confidence: {confidence:.1%}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Detailed scores
                with st.expander("🔍 Analysis Details"):
                    st.write(f"TextBlob Score: {article.get('textblob_score', 0):.3f}")
                    st.write(f"Lexicon Score: {article.get('lexicon_score', 0):.3f}")
                    st.write(f"Pattern Score: {article.get('pattern_score', 0):.3f}")
                    st.write(f"Context Score: {article.get('context_score', 0):.3f}")
                    st.write(f"Word Count: {article.get('word_count', 0)}")
    
    def _show_sentiment_dashboard(self):
        """Show sentiment dashboard with aggregate metrics"""
        
        st.subheader("📊 Sentiment Dashboard")
        
        cache = st.session_state.sentiment_cache
        aggregate_metrics = cache.get('aggregate_metrics', {})
        analyzed_data = cache.get('analyzed_data', {})
        
        if not aggregate_metrics:
            st.warning("No sentiment data available")
            return
        
        # Overview metrics
        st.markdown("### 📈 Sentiment Overview")
        
        # Calculate overall metrics
        all_articles = cache.get('analyzed_articles', [])
        if all_articles:
            overall_sentiment = np.mean([a.get('sentiment_score', 0) for a in all_articles])
            total_articles = len(all_articles)
            positive_ratio = len([a for a in all_articles if a.get('sentiment_score', 0) > 0.1]) / total_articles
            negative_ratio = len([a for a in all_articles if a.get('sentiment_score', 0) < -0.1]) / total_articles
        else:
            overall_sentiment = 0
            total_articles = 0
            positive_ratio = 0
            negative_ratio = 0
        
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Overall Sentiment",
                f"{overall_sentiment:.2f}",
                delta=f"{overall_sentiment:.2f}" if overall_sentiment != 0 else None
            )
        
        with col2:
            st.metric("Total Articles", total_articles)
        
        with col3:
            st.metric(
                "Positive Sentiment",
                f"{positive_ratio:.1%}",
                delta=f"{positive_ratio:.1%}" if positive_ratio > 0 else None
            )
        
        with col4:
            st.metric(
                "Negative Sentiment", 
                f"{negative_ratio:.1%}",
                delta=f"-{negative_ratio:.1%}" if negative_ratio > 0 else None
            )
        
        # Sentiment by symbol
        st.markdown("### 📊 Sentiment by Symbol")
        
        # Create summary dataframe
        summary_data = []
        for symbol, metrics in aggregate_metrics.items():
            summary_data.append({
                'Symbol': symbol,
                'Articles': metrics.get('total_articles', 0),
                'Avg Sentiment': f"{metrics.get('avg_sentiment', 0):.2f}",
                'Weighted Sentiment': f"{metrics.get('confidence_weighted_sentiment', 0):.2f}",
                'Positive %': f"{metrics.get('positive_ratio', 0):.1%}",
                'Negative %': f"{metrics.get('negative_ratio', 0):.1%}",
                'Std Dev': f"{metrics.get('sentiment_std', 0):.2f}"
            })
        
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True)
        
        # Sentiment distribution chart
        st.markdown("### 📈 Sentiment Distribution")
        
        symbols = list(aggregate_metrics.keys())
        avg_sentiments = [aggregate_metrics[symbol].get('avg_sentiment', 0) for symbol in symbols]
        
        fig = go.Figure()
        
        # Add bars with color coding
        colors = ['green' if s > 0.1 else 'red' if s < -0.1 else 'gray' for s in avg_sentiments]
        
        fig.add_trace(go.Bar(
            x=symbols,
            y=avg_sentiments,
            marker_color=colors,
            text=[f'{s:.2f}' for s in avg_sentiments],
            textposition='auto',
            name='Average Sentiment'
        ))
        
        fig.add_hline(y=0, line_dash="dash", line_color="gray", annotation_text="Neutral")
        
        fig.update_layout(
            title="Average Sentiment by Symbol",
            xaxis_title="Symbol",
            yaxis_title="Sentiment Score",
            yaxis=dict(range=[-1, 1]),
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Sentiment heatmap
        if len(symbols) > 1:
            st.markdown("### 🔥 Sentiment Intensity Heatmap")
            
            # Create heatmap data
            sentiment_labels = ['Very Negative', 'Negative', 'Neutral', 'Positive', 'Very Positive']
            heatmap_data = []
            
            for symbol in symbols:
                symbol_data = analyzed_data.get(symbol, [])
                label_counts = Counter([a.get('sentiment_label', 'Neutral') for a in symbol_data])
                row_data = [label_counts.get(label, 0) for label in sentiment_labels]
                heatmap_data.append(row_data)
            
            fig_heatmap = go.Figure(data=go.Heatmap(
                z=heatmap_data,
                x=sentiment_labels,
                y=symbols,
                colorscale='RdYlGn',
                hoverongaps=False,
                text=heatmap_data,
                texttemplate="%{text}",
                textfont={"size": 10}
            ))
            
            fig_heatmap.update_layout(
                title="Sentiment Distribution Heatmap",
                xaxis_title="Sentiment Category",
                yaxis_title="Symbol"
            )
            
            st.plotly_chart(fig_heatmap, use_container_width=True)
    
    def _show_trend_analysis(self):
        """Show sentiment trend analysis"""
        
        st.subheader("📈 Sentiment Trend Analysis")
        
        cache = st.session_state.sentiment_cache
        analyzed_data = cache.get('analyzed_data', {})
        
        if not analyzed_data:
            st.warning("No trend data available")
            return
        
        # Time-based sentiment analysis
        st.markdown("### ⏰ Sentiment Over Time")
        
        # Prepare time series data
        time_series_data = []
        
        for symbol, articles in analyzed_data.items():
            for article in articles:
                if article.get('datetime'):
                    try:
                        timestamp = datetime.fromtimestamp(article['datetime'])
                        time_series_data.append({
                            'symbol': symbol,
                            'datetime': timestamp,
                            'sentiment_score': article.get('sentiment_score', 0),
                            'confidence': article.get('confidence', 0)
                        })
                    except:
                        continue
        
        if time_series_data:
            time_df = pd.DataFrame(time_series_data)
            time_df = time_df.sort_values('datetime')
            
            # Create time series plot
            fig_time = go.Figure()
            
            for symbol in time_df['symbol'].unique():
                symbol_data = time_df[time_df['symbol'] == symbol]
                
                fig_time.add_trace(go.Scatter(
                    x=symbol_data['datetime'],
                    y=symbol_data['sentiment_score'],
                    mode='lines+markers',
                    name=f'{symbol}',
                    line=dict(width=2),
                    marker=dict(size=6)
                ))
            
            fig_time.add_hline(y=0, line_dash="dash", line_color="gray")
            
            fig_time.update_layout(
                title="Sentiment Trends Over Time",
                xaxis_title="Time",
                yaxis_title="Sentiment Score",
                yaxis=dict(range=[-1, 1]),
                hovermode='x unified'
            )
            
            st.plotly_chart(fig_time, use_container_width=True)
        
        # Moving averages
        st.markdown("### 📊 Sentiment Moving Averages")
        
        if time_series_data and len(time_series_data) > 5:
            # Calculate hourly averages
            time_df['hour'] = time_df['datetime'].dt.floor('H')
            hourly_sentiment = time_df.groupby(['symbol', 'hour'])['sentiment_score'].mean().reset_index()
            
            fig_ma = go.Figure()
            
            for symbol in hourly_sentiment['symbol'].unique():
                symbol_data = hourly_sentiment[hourly_sentiment['symbol'] == symbol].sort_values('hour')
                
                if len(symbol_data) > 3:
                    # Calculate 3-point moving average
                    symbol_data['ma_3'] = symbol_data['sentiment_score'].rolling(window=3, center=True).mean()
                    
                    fig_ma.add_trace(go.Scatter(
                        x=symbol_data['hour'],
                        y=symbol_data['sentiment_score'],
                        mode='markers',
                        name=f'{symbol} Raw',
                        opacity=0.5,
                        marker=dict(size=4)
                    ))
                    
                    fig_ma.add_trace(go.Scatter(
                        x=symbol_data['hour'],
                        y=symbol_data['ma_3'],
                        mode='lines',
                        name=f'{symbol} MA(3)',
                        line=dict(width=2)
                    ))
            
            fig_ma.update_layout(
                title="Sentiment Moving Averages (3-Hour)",
                xaxis_title="Time (Hourly)",
                yaxis_title="Sentiment Score",
                yaxis=dict(range=[-1, 1])
            )
            
            st.plotly_chart(fig_ma, use_container_width=True)
    
    def _show_deep_dive_analysis(self):
        """Show deep dive sentiment analysis"""
        
        st.subheader("🔍 Deep Dive Analysis")
        
        cache = st.session_state.sentiment_cache
        analyzed_data = cache.get('analyzed_data', {})
        
        if not analyzed_data:
            st.warning("No analysis data available")
            return
        
        # Symbol selection for deep dive
        symbols = list(analyzed_data.keys())
        selected_symbol = st.selectbox("Select Symbol for Deep Dive:", symbols)
        
        if not selected_symbol or not analyzed_data.get(selected_symbol):
            st.warning("No data for selected symbol")
            return
        
        symbol_articles = analyzed_data[selected_symbol]
        
        # Deep dive metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Detailed Metrics")
            
            sentiments = [a.get('sentiment_score', 0) for a in symbol_articles]
            confidences = [a.get('confidence', 0) for a in symbol_articles]
            
            metrics_data = {
                'Metric': [
                    'Articles Analyzed',
                    'Average Sentiment',
                    'Median Sentiment', 
                    'Sentiment Std Dev',
                    'Average Confidence',
                    'Min Sentiment',
                    'Max Sentiment'
                ],
                'Value': [
                    len(symbol_articles),
                    f"{np.mean(sentiments):.3f}",
                    f"{np.median(sentiments):.3f}",
                    f"{np.std(sentiments):.3f}",
                    f"{np.mean(confidences):.3f}",
                    f"{np.min(sentiments):.3f}",
                    f"{np.max(sentiments):.3f}"
                ]
            }
            
            metrics_df = pd.DataFrame(metrics_data)
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("#### 🎯 Sentiment Distribution")
            
            # Sentiment histogram
            fig_hist = go.Figure(data=[
                go.Histogram(
                    x=sentiments,
                    nbinsx=20,
                    marker_color='lightblue',
                    opacity=0.7
                )
            ])
            
            fig_hist.update_layout(
                title="Sentiment Score Distribution",
                xaxis_title="Sentiment Score",
                yaxis_title="Count",
                showlegend=False
            )
            
            st.plotly_chart(fig_hist, use_container_width=True)
        
        # Word analysis
        st.markdown("#### 🔤 Word Analysis")
        
        # Extract all text
        all_text = ' '.join([
            f"{a.get('title', '')} {a.get('content', '')}" 
            for a in symbol_articles
        ])
        
        if all_text.strip():
            # Word frequency analysis
            words = all_text.lower().split()
            word_counts = Counter(words)
            
            # Remove common stop words
            stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
            filtered_words = {word: count for word, count in word_counts.items() 
                            if word not in stop_words and len(word) > 3}
            
            top_words = sorted(filtered_words.items(), key=lambda x: x[1], reverse=True)[:15]
            
            if top_words:
                words_list, counts_list = zip(*top_words)
                
                fig_words = go.Figure(data=[
                    go.Bar(
                        x=list(counts_list),
                        y=list(words_list),
                        orientation='h',
                        marker_color='lightgreen'
                    )
                ])
                
                fig_words.update_layout(
                    title=f"Top Words in {selected_symbol} News",
                    xaxis_title="Frequency",
                    yaxis_title="Words",
                    height=400
                )
                
                st.plotly_chart(fig_words, use_container_width=True)
        
        # Confidence analysis
        st.markdown("#### 🎯 Confidence Analysis")
        
        # Scatter plot of sentiment vs confidence
        fig_scatter = go.Figure(data=[
            go.Scatter(
                x=sentiments,
                y=confidences,
                mode='markers',
                marker=dict(
                    size=8,
                    color=sentiments,
                    colorscale='RdYlGn',
                    showscale=True,
                    colorbar=dict(title="Sentiment")
                ),
                text=[f"Article {i+1}" for i in range(len(sentiments))],
                hovertemplate='Sentiment: %{x:.2f}<br>Confidence: %{y:.2f}<br>%{text}<extra></extra>'
            )
        ])
        
        fig_scatter.update_layout(
            title="Sentiment vs Confidence Scatter Plot",
            xaxis_title="Sentiment Score",
            yaxis_title="Confidence Score",
            xaxis=dict(range=[-1, 1]),
            yaxis=dict(range=[0, 1])
        )
        
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    def _show_real_time_monitor(self, symbols, auto_refresh):
        """Show real-time monitoring dashboard"""
        
        st.subheader("⚡ Real-Time Sentiment Monitor")
        
        if auto_refresh:
            st.info("🔄 Auto-refresh is enabled. Data will update every 60 seconds.")
        
        # Quick refresh button
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            if st.button("🔄 Quick Refresh", use_container_width=True):
                if symbols:
                    with st.spinner("Refreshing data..."):
                        self._run_real_time_analysis(symbols, 6, 20)  # Quick 6-hour analysis
        
        with col2:
            if st.button("📊 Full Refresh", use_container_width=True):
                if symbols:
                    with st.spinner("Full refresh in progress..."):
                        self._run_real_time_analysis(symbols, 24, 50)  # Full 24-hour analysis
        
        # Real-time metrics
        cache = st.session_state.sentiment_cache
        if cache.get('analyzed_articles'):
            
            st.markdown("### 📈 Live Sentiment Metrics")
            
            # Latest sentiment scores
            latest_sentiments = {}
            for symbol in symbols:
                symbol_articles = [a for a in cache['analyzed_articles'] if a.get('symbol') == symbol]
                if symbol_articles:
                    # Get most recent article sentiment
                    latest_article = max(symbol_articles, key=lambda x: x.get('datetime', 0))
                    latest_sentiments[symbol] = latest_article.get('sentiment_score', 0)
            
            # Display as metrics
            if latest_sentiments:
                metric_cols = st.columns(len(latest_sentiments))
                
                for i, (symbol, sentiment) in enumerate(latest_sentiments.items()):
                    with metric_cols[i]:
                        # Determine color and delta
                        if sentiment > 0.2:
                            delta_color = "normal"
                        elif sentiment < -0.2:
                            delta_color = "inverse" 
                        else:
                            delta_color = "off"
                        
                        st.metric(
                            label=f"{symbol} Sentiment",
                            value=f"{sentiment:.2f}",
                            delta=f"{sentiment:.2f}",
                            delta_color=delta_color
                        )
            
            # Activity feed
            st.markdown("### 📰 Recent Activity")
            
            # Show last 5 articles
            recent_articles = sorted(
                cache['analyzed_articles'], 
                key=lambda x: x.get('datetime', 0), 
                reverse=True
            )[:5]
            
            for article in recent_articles:
                sentiment_score = article.get('sentiment_score', 0)
                sentiment_emoji = "🟢" if sentiment_score > 0.1 else "🔴" if sentiment_score < -0.1 else "🟡"
                
                st.markdown(f"""
                {sentiment_emoji} **{article.get('symbol', 'N/A')}** - {article.get('title', 'Untitled')[:60]}...
                
                *Sentiment: {sentiment_score:.2f} | Source: {article.get('source', 'Unknown')} | {article.get('date', 'Unknown')}*
                """)
        
        else:
            st.info("No real-time data available. Run sentiment analysis first.")
        
        # Auto-refresh status
        if auto_refresh:
            current_time = datetime.now().strftime('%H:%M:%S')
            st.caption(f"🕐 Last update check: {current_time}")
