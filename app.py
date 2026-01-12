import streamlit as st
import joblib
import yfinance as yf
import pandas as pd
from GoogleNews import GoogleNews
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Market Oracle | Terminal", layout="wide")

# --- CUSTOM CSS (The "Old Money" Look) ---
st.markdown("""
    <style>
    /* Global Background & Text */
    .stApp {
        background-color: #000000;
        color: #e0e0e0;
        font-family: 'Helvetica Neue', sans-serif;
    }
    
    /* Headers - Serif Font for Professional Look */
    h1, h2, h3 {
        font-family: 'Garamond', 'Times New Roman', serif;
        font-weight: 400;
        color: #d4af37; /* Metallic Gold */
    }
    
    /* Metrics Styling */
    div[data-testid="stMetricValue"] {
        font-family: 'Courier New', monospace; /* Terminal style numbers */
        font-size: 28px;
        color: #ffffff;
    }
    
    div[data-testid="stMetricLabel"] {
        font-size: 14px;
        color: #888888;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Button Styling */
    div.stButton > button {
        background-color: #333333;
        color: white;
        border: 1px solid #555555;
        border-radius: 0px; /* Sharp corners */
        font-family: 'Courier New', monospace;
    }
    div.stButton > button:hover {
        border-color: #d4af37;
        color: #d4af37;
    }
    </style>
    """, unsafe_allow_html=True)

# --- HEADER ---
c1, c2 = st.columns([3, 1])
with c1:
    st.title("MARKET ORACLE")
    st.caption(f"PREDICTIVE ANALYTICS SUITE | S&P 500 | {datetime.now().strftime('%Y-%m-%d')}")
with c2:
    if st.button("INITIALIZE ANALYSIS"):
        run_analysis = True
    else:
        run_analysis = False

st.divider()

# --- MAIN LOGIC ---
if run_analysis:
    with st.spinner('Fetching market data...'):
        try:
            # 1. TECHNICAL ANALYSIS
            # --- INDENTATION FIX START ---
            model = joblib.load("my_model.pkl")
            
            # Fetch data including today's live price
            latest_data = yf.Ticker("^GSPC").history(period="10y", interval="1d")

            # FORCE CHECK: If today is missing, check live quote
            if latest_data.index[-1].date() != datetime.now().date():
                pass
            
            # Data Prep
            latest_data.index = pd.to_datetime(latest_data.index)
            if "Dividends" in latest_data.columns: del latest_data["Dividends"]
            if "Stock Splits" in latest_data.columns: del latest_data["Stock Splits"]
            
            latest_data["Tomorrow"] = latest_data["Close"].shift(-1)
            latest_data["Target"] = (latest_data["Tomorrow"] > latest_data["Close"]).astype(int)
            
            # Calculate Moving Average for the Chart (Visual Context)
            latest_data["50-Day SMA"] = latest_data["Close"].rolling(50).mean()
            
            horizons = [2, 5, 60, 250, 1000]
            new_predictors = []
            
            for horizon in horizons:
                rolling_averages = latest_data.rolling(horizon).mean()
                ratio_col = f"Close_Ratio_{horizon}"
                latest_data[ratio_col] = latest_data["Close"] / rolling_averages["Close"]
                trend_col = f"Trend_{horizon}"
                latest_data[trend_col] = latest_data.shift(1).rolling(horizon).sum()["Target"]
                new_predictors += [ratio_col, trend_col]
            
            latest_data = latest_data.dropna()
            today_row = latest_data.iloc[-1:].copy()
            chart_prob = model.predict_proba(today_row[new_predictors])[:,1][0]
            # --- INDENTATION FIX END ---
            
        except Exception as e:
            st.error(f"Data Error: {e}")
            chart_prob = 0.50

    with st.spinner('Processing sentiment vectors...'):
        try:
            # 2. FUNDAMENTAL ANALYSIS
            googlenews = GoogleNews(period='1d')
            googlenews.search('S&P 500')
            news_data = googlenews.result()
            analyzer = SentimentIntensityAnalyzer()
            
            sent_score = 0
            count = 0
            headlines = []
            
            for article in news_data[:10]:
                title = article['title']
                if title:
                    s = analyzer.polarity_scores(title)['compound']
                    sent_score += s
                    count += 1
                    headlines.append((title, s))
            
            avg_sentiment = sent_score / count if count > 0 else 0
            
        except Exception as e:
            avg_sentiment = 0
            headlines = []

    # 3. FINAL VERDICT
    final_score = chart_prob
    if avg_sentiment > 0.05: final_score += 0.10
    elif avg_sentiment < -0.05: final_score -= 0.10

    # --- DASHBOARD DISPLAY ---
    
    # METRICS ROW
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("TECHNICAL PROBABILITY", f"{chart_prob:.2f}")
    col2.metric("SENTIMENT INDEX", f"{avg_sentiment:.2f}")
    col3.metric("ADJUSTED SCORE", f"{final_score:.2f}")
    
    with col4:
        st.markdown("##### SYSTEM DECISION")
        if final_score >= 0.60:
            st.markdown("<span style='color:#4caf50; font-weight:bold; font-size: 24px;'>EXECUTE BUY</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#ff4b4b; font-weight:bold; font-size: 24px;'>HOLD / CASH</span>", unsafe_allow_html=True)

    st.divider()

    # CHART & NEWS ROW
    c_chart, c_news = st.columns([2, 1])
    
    with c_chart:
        st.markdown("### MARKET TREND (6 MONTHS)")
        # Plotting the Close price vs the 50-Day Average
        chart_data = latest_data[["Close", "50-Day SMA"]].tail(126) # ~6 months
        
        # COLOR LOGIC: 
        # Streamlit assigns colors in order of columns.
        # Column 1: "Close" -> #ffffff (White)
        # Column 2: "50-Day SMA" -> #d4af37 (Gold)
        st.line_chart(chart_data, color=["#ffffff", "#d4af37"]) 
        st.caption(f"Last Closing Data: {latest_data.index[-1].strftime('%Y-%m-%d')} (Market data delays apply)")

    with c_news:
        st.markdown("### NEWS WIRE")
        if headlines:
            for h in headlines:
                # Minimalist text coloring
                color = "#4caf50" if h[1] > 0.05 else "#ff4b4b" if h[1] < -0.05 else "#888888"
                st.markdown(f"<span style='color:{color};'>■</span> {h[0]}", unsafe_allow_html=True)
        else:
            st.write("No data available.")

else:
    st.info("Awaiting initialization. Press the button above.")