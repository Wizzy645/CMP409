import joblib
import yfinance as yf
import pandas as pd
from GoogleNews import GoogleNews
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime

# --- SETTINGS ---
# Force pandas to display all columns (optional, helps with debugging)
pd.set_option('display.max_columns', None)

print(f"--- 🤖 AI TRADING BOT REPORT: {datetime.now().strftime('%Y-%m-%d')} ---")

# ==========================================
# PART 1: TECHNICAL ANALYSIS (The Chart)
# ==========================================
print("\n[1/3] Analyzing Market Charts...")
chart_confidence = 0.50 # Default to neutral if it fails

try:
    # 1. Load the Brain
    # Ensure 'my_model.pkl' is in the same folder as this script
    model = joblib.load("my_model.pkl")
    
    # 2. Get Data (Fetch 10 years to satisfy the 1000-day trend requirement)
    # Using Yahoo Finance API to get S&P 500 history
    latest_data = yf.Ticker("^GSPC").history(period="10y")
    
    # 3. Clean Data
    latest_data.index = pd.to_datetime(latest_data.index)
    if "Dividends" in latest_data.columns: del latest_data["Dividends"]
    if "Stock Splits" in latest_data.columns: del latest_data["Stock Splits"]
    
    # 4. Create the "Target" Column (Required for Trend calculation)
    latest_data["Tomorrow"] = latest_data["Close"].shift(-1)
    latest_data["Target"] = (latest_data["Tomorrow"] > latest_data["Close"]).astype(int)
    
    # 5. Calculate Predictors (Ratios & Trends)
    horizons = [2, 5, 60, 250, 1000]
    new_predictors = []
    
    for horizon in horizons:
        rolling_averages = latest_data.rolling(horizon).mean()
        
        ratio_column = f"Close_Ratio_{horizon}"
        latest_data[ratio_column] = latest_data["Close"] / rolling_averages["Close"]
        
        trend_column = f"Trend_{horizon}"
        latest_data[trend_column] = latest_data.shift(1).rolling(horizon).sum()["Target"]
        
        new_predictors += [ratio_column, trend_column]
    
    # 6. Predict on Today's Data
    latest_data = latest_data.dropna()
    today_row = latest_data.iloc[-1:].copy()
    
    # Get probability of "Up" (Class 1)
    chart_confidence = model.predict_proba(today_row[new_predictors])[:,1][0]
    print(f"✅ Technical Confidence: {chart_confidence:.2f}")

except Exception as e:
    print(f"❌ Chart Analysis Failed: {e}")
    print("Defaulting to 0.50 (Neutral)")

# ==========================================
# PART 2: FUNDAMENTAL ANALYSIS (The News)
# ==========================================
print("\n[2/3] Reading Today's Headlines...")
avg_sentiment = 0.00

try:
    # Use GoogleNews as it is more reliable than yfinance for news
    googlenews = GoogleNews(period='1d')
    googlenews.search('S&P 500')
    news_data = googlenews.result()
    analyzer = SentimentIntensityAnalyzer()
    
    sentiment_score = 0
    count = 0
    
    # Analyze the top 10 headlines
    for article in news_data[:10]: 
        title = article['title']
        if not title: continue
            
        score = analyzer.polarity_scores(title)['compound']
        sentiment_score += score
        count += 1
        
    if count > 0:
        avg_sentiment = sentiment_score / count
        print(f"✅ Scanned {count} articles. Sentiment Score: {avg_sentiment:.2f}")
    else:
        print("⚠️ No relevant news found. Assuming Neutral.")

except Exception as e:
    print(f"⚠️ News Scraper Failed: {e}")
    print("Assuming Neutral Sentiment.")

# ==========================================
# PART 3: THE FINAL VERDICT
# ==========================================
print("\n[3/3] Final Decision Logic")
print("-" * 30)

final_score = chart_confidence

# News Logic Adjustment
if avg_sentiment > 0.05:
    final_score += 0.10
    print("📰 News is POSITIVE (+0.10)")
elif avg_sentiment < -0.05:
    final_score -= 0.10
    print("📰 News is NEGATIVE (-0.10)")
else:
    print("📰 News is NEUTRAL (No change)")

print(f"🏆 FINAL WEIGHTED SCORE: {final_score:.2f}")
print("-" * 30)

if final_score >= 0.60:
    print("🚀 DECISION: BUY")
else:
    print("🔻 DECISION: DO NOT BUY (Cash is King)")