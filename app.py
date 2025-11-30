import re
import json
import os
import requests
from datetime import datetime
from serpapi.google_search import GoogleSearch
from tabulate import tabulate
import streamlit as st
import pandas as pd
from collections import Counter
from dotenv import load_dotenv

# Defensive import for scikit-learn TF-IDF - keep optional but prefer installed
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception:
    TfidfVectorizer = None
    print("⚠️ scikit-learn not available. TF-IDF topic extraction will be skipped if used.")

# OpenAI modern client
from openai import OpenAI

# Load environment variables (still useful even though config.py is primary)
load_dotenv()

# -----------------------------------------------
# CONFIG LOADING (expects config.py with keys)
# -----------------------------------------------
try:
    from config import SERPAPI_KEY, OPENAI_API_KEY

    if not SERPAPI_KEY or SERPAPI_KEY == "your_serpapi_key_here":
        raise ValueError("SERPAPI_KEY missing/invalid")
    if not OPENAI_API_KEY or OPENAI_API_KEY == "your_openai_key_here":
        raise ValueError("OPENAI_API_KEY missing/invalid")

    client = OpenAI(api_key=OPENAI_API_KEY)

except (ImportError, ValueError) as e:
    # Print for developer; Streamlit will surface an error in the UI
    print(f"❌ Config Error: {e}")
    SERPAPI_KEY = os.getenv("SERPAPI_KEY")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    if OPENAI_API_KEY:
        client = OpenAI(api_key=OPENAI_API_KEY)
    else:
        client = None


# ---------------------------------------------------
# EXTRACT PLACE ID (production-grade multi-pattern)
# ---------------------------------------------------
def extract_place_id_from_url(maps_url: str) -> str:
    """
    Extracts Google Maps place_id (0x........:0x........) from any Google Maps URL.
    """

    print("🔍 Extracting Place ID...")

    # Strict pattern → MUST match 0xABC...:0xDEF...
    strict_pattern = r'(0x[0-9a-fA-F]+:0x[0-9a-fA-F]+)'

    match = re.search(strict_pattern, maps_url)
    if match:
        place_id = match.group(1)
        print(f"✅ Place ID found: {place_id}")
        return place_id

    raise ValueError("❌ No valid place_id found in the URL")


# ---------------------------------------------------
# FETCH GOOGLE MAPS REVIEWS
# (with robust handling when 'user' or 'local_guide' is boolean)
# ---------------------------------------------------
def fetch_google_maps_reviews(api_key: str, place_data_id: str, max_pages: int = 5) -> list:
    """
    Fetch reviews using SerpApi's google_maps_reviews engine.
    Returns list of normalized review dicts.
    """
    params = {
        "api_key": api_key,
        "engine": "google_maps_reviews",
        "data_id": place_data_id,
        "hl": "en",
        "sort_by": "date_desc"
    }

    search = GoogleSearch(params)
    reviews = []
    page = 0

    while page < max_pages:
        page += 1
        results = search.get_dict()
        print(f"📄 Page {page}: {'✅' if 'error' not in results else '❌'}")

        if "error" in results:
            print(f"❌ SerpApi Error: {results['error']}")
            break

        page_reviews = results.get("reviews", [])
        if not page_reviews:
            print("ℹ️ No more reviews available.")
            break

        for r in page_reviews:
            # Defensive: user can be boolean False in SerpApi responses
            user = r.get("user")
            if not isinstance(user, dict):
                user = {}

            local_guide = user.get("local_guide")
            if not isinstance(local_guide, dict):
                local_guide = {}

            reviews.append({
                "reviewer_name": user.get("name", "Anonymous"),
                "rating": r.get("rating", 0),
                "date": r.get("date", ""),
                "text": r.get("snippet", ""),
                "images_count": len(r.get("images", [])) if isinstance(r.get("images", []), list) else 0,
                "local_guide": local_guide.get("title", "")
            })

        # Pagination token handling (if present)
        next_token = results.get("next_page_token")
        if next_token:
            params["next_page_token"] = next_token
            search = GoogleSearch(params)
        else:
            break

    return reviews


# ---------------------------------------------------
# CLEAN REVIEW TEXT
# ---------------------------------------------------
def clean_review_text(text: str) -> str:
    """
    Normalize review text for LLM input and optional TF-IDF.
    """
    if not text:
        return ""

    # remove urls
    text = re.sub(r'http[s]?://(?:[a-zA-Z0-9\-._~:/?#[\]@!$&\'()*+,;?=]+)', '', text)
    # remove unusual characters but keep punctuation useful for sentiment
    text = re.sub(r'[^a-zA-Z0-9\s.,!?\'"-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ---------------------------------------------------
# TF-IDF TOPICS (optional; will skip if sklearn missing)
# ---------------------------------------------------
def extract_top_topics(reviews: list, n_topics: int = 5) -> list:
    """
    Simple TF-IDF based top terms extractor.
    If scikit-learn is not available, return an empty list.
    """
    if TfidfVectorizer is None or not reviews:
        return []

    docs = [clean_review_text(r['text']).lower() for r in reviews if r.get('text')]
    if not docs:
        return []

    try:
        tf = TfidfVectorizer(stop_words='english', max_features=2000, ngram_range=(1, 2))
        X = tf.fit_transform(docs)
        feature_array = tf.get_feature_names_out()
        # Sum TF-IDF across docs
        tfidf_sum = X.sum(axis=0).A1
        top_indices = tfidf_sum.argsort()[::-1][:n_topics]
        top_terms = [feature_array[i] for i in top_indices]
        return top_terms
    except Exception as e:
        print("⚠️ TF-IDF extraction failed:", e)
        return []


# ---------------------------------------------------
# GPT-4o SENTIMENT ANALYSIS (keeps your exact logic + structured JSON)
# ---------------------------------------------------
def openai_sentiment_analysis(reviews: list, client: OpenAI) -> dict:
    """
    Use OpenAI chat completions to produce a structured JSON analysis.
    Falls back to simple rule-based averages if API call fails.
    """
    cleaned_reviews = [clean_review_text(r['text']) for r in reviews if r.get('text')]

    if not cleaned_reviews:
        return {"error": "No reviews available for analysis", "total_reviews": len(reviews)}

    # Compose system + user prompt (kept to your original spec)
    system_prompt = """
    You are an expert business intelligence analyst. Analyze Google reviews with depth and precision.

    REQUIREMENTS:
    1. Classify each review as: positive / neutral / negative (rating is primary signal).
    2. Extract top 5 topics using TF-IDF style keyword weighting.
    3. Identify strengths and weaknesses from review frequency.
    4. Compute exact metrics: sentiment counts, percentages, average rating.
    5. Detect sentiment trend (improving / declining / stable).
    6. Generate weekly/monthly summarized insights (based on review dates).
    7. Provide operational improvement suggestions based on recurring pain-points.
    8. Provide trend-based business recommendations.
    9. Provide competitor comparison highlights (based on sentiment + topics logically inferred).
    10. Output MUST be clean JSON only — no explanation or extra text.

    OUTPUT JSON STRUCTURE:
    {
      "sentiment": {"positive": 12, "neutral": 3, "negative": 2},
      "percentages": {"positive": "70%", "neutral": "18%", "negative": "12%"},
      "top_topics": ["service", "food quality", "pricing", "ambience", "staff"],
      "avg_rating": 4.3,
      "sentiment_trend": "improving",
      "weekly_insights": ["..."],
      "monthly_insights": ["..."],
      "strengths": ["exceptional service", "consistent quality"],
      "weaknesses": ["occasional delays"],
      "operational_improvements": ["..."],
      "recommendations": ["scale service training", "optimize peak hour staffing"],
      "competitor_comparison": ["..."],
      "total_reviews": 17
    }
    """

    # Prepare a compact sample for the LLM
    user_prompt = f"""Analyze these {len(cleaned_reviews)} Google reviews:
Ratings: {[r['rating'] for r in reviews]}
Reviews: {chr(10).join([f"R{r['rating']}: {cleaned[:200]}" for r, cleaned in zip(reviews[:30], cleaned_reviews[:30])])}
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=1500,
            response_format={"type": "json_object"}
        )

        analysis = json.loads(response.choices[0].message.content)
        # Add audit info
        analysis['total_reviews'] = len(reviews)
        analysis['reviews_sample'] = reviews[:5]

        # Ensure top_topics if missing, fall back to TF-IDF
        if not analysis.get('top_topics'):
            analysis['top_topics'] = extract_top_topics(reviews, n_topics=5)

        print(f"✅ GPT-4o analysis complete: {analysis.get('avg_rating', 'N/A')}⭐")
        return analysis

    except Exception as e:
        print(f"❌ OpenAI Error: {e}")
        # fallback rule-based summary
        avg_rating = sum(r.get('rating', 0) for r in reviews) / len(reviews) if reviews else 0
        pos = sum(1 for r in reviews if r.get('rating', 0) >= 4)
        neut = sum(1 for r in reviews if 3 <= r.get('rating', 0) < 4)
        neg = sum(1 for r in reviews if r.get('rating', 0) < 3)
        total = len(reviews) or 1
        percentages = {
            "positive": f"{round(pos/total*100, 1)}%",
            "neutral": f"{round(neut/total*100, 1)}%",
            "negative": f"{round(neg/total*100, 1)}%"
        }

        return {
            "error": "GPT analysis failed",
            "fallback": "rule_based",
            "sentiment": {"positive": pos, "neutral": neut, "negative": neg},
            "percentages": percentages,
            "top_topics": extract_top_topics(reviews, n_topics=5),
            "avg_rating": round(avg_rating, 2),
            "sentiment_trend": "unknown",
            "strengths": [],
            "weaknesses": [],
            "recommendations": [],
            "total_reviews": len(reviews),
            "reviews_sample": reviews[:5]
        }


# ---------------------------------------------------
# PRINT TABLE (console helper - kept for debug)
# ---------------------------------------------------
def print_reviews_table(reviews: list):
    table = [[
        r.get('reviewer_name', 'N/A'),
        f"{r.get('rating', 0)}⭐",
        r.get('date', 'N/A'),
        r.get('text', '')[:80] + '...' if len(r.get('text', '')) > 80 else r.get('text', '')
    ] for r in reviews[:10]]

    print(tabulate(table, headers=["Reviewer", "Rating", "Date", "Review"], tablefmt="grid"))


# ---------------------------------------------------
# STREAMLIT ANALYSIS PIPELINE (cached)
# ---------------------------------------------------
@st.cache_data(ttl=3600)
def analyze_place(url: str) -> tuple:
    """
    Full pipeline: extract place_id, fetch reviews via SerpApi, call OpenAI for analysis.
    """
    place_id = extract_place_id_from_url(url)
    reviews = fetch_google_maps_reviews(SERPAPI_KEY, place_id, max_pages=3)

    if client:
        analysis = openai_sentiment_analysis(reviews, client)
    else:
        # If OpenAI client unavailable, return a fallback
        analysis = {"error": "OpenAI client unavailable", "total_reviews": len(reviews), "top_topics": extract_top_topics(reviews, 5)}

    return place_id, reviews, analysis


# ---------------------------------------------------
# HELPER: Render analysis in Streamlit UI
# ---------------------------------------------------
def render_analysis(place_id: str, reviews: list, analysis: dict):
    """
    Render KPI, table, AI insights and download buttons in Streamlit.
    """
    total_reviews = analysis.get("total_reviews", len(reviews))
    st.success(f"✅ {total_reviews} reviews analyzed | ⭐ Avg Rating: {analysis.get('avg_rating', 0):.1f}")

    # KPI Dashboard
    st.subheader("📊 KPI Dashboard")
    colA, colB, colC, colD = st.columns(4)

    sentiment = analysis.get("sentiment", {})
    percentages = analysis.get("percentages", {})

    with colA:
        st.metric("😊 Positive", sentiment.get('positive', 0), percentages.get('positive', '0%'))
    with colB:
        st.metric("😐 Neutral", sentiment.get('neutral', 0), percentages.get('neutral', '0%'))
    with colC:
        st.metric("😞 Negative", sentiment.get('negative', 0), percentages.get('negative', '0%'))
    with colD:
        st.metric("⭐ Avg Rating", f"{analysis.get('avg_rating', 0):.1f}")

    # Reviews table
    st.subheader("📋 Reviews Dataset")
    df_reviews = pd.DataFrame(reviews)
    if df_reviews.empty:
        st.info("No reviews found for this place.")
    else:
        st.dataframe(df_reviews.head(50), use_container_width=True)

    # AI Insights
    if "error" not in analysis:
        st.subheader("🎯 Topic extraction")
        st.info(f"🔑 Top Topics: {', '.join(analysis.get('top_topics', []))}")

        # --------------------------
        # 🗓️ Summarized Insights (Weekly / Monthly Highlights)
        # --------------------------
        st.subheader("🗓️ Summarized Insights (Weekly / Monthly Highlights)")
        summary = analysis.get("summarized_insights", [])
        if summary:
            for highlight in summary:
                st.info(f"• {highlight}")
        else:
            st.info("No summarized insights available.")

        colX, colY = st.columns(2)
        with colX:
            st.subheader("✅ Key Strengths")
            for strength in analysis.get('strengths', []):
                st.success(f"• {strength}")

        with colY:
            st.subheader("⚠️ Areas for Improvement")
            for weakness in analysis.get('weaknesses', []):
                st.warning(f"• {weakness}")

        # --------------------------
        # 🏆 Competitor Comparison (NEW)
        # --------------------------
        st.subheader("📌 Competitor Comparison")
        competitor_data = analysis.get("competitor_comparison", [])
        if competitor_data:
            for comp in competitor_data:
                st.info(f"• {comp}")
        else:
                st.info("No competitor comparison available.")

        st.subheader("💡 C-Level Recommendations")
        for i, rec in enumerate(analysis.get('recommendations', []), 1):
            st.info(f"{i}. {rec}")

    else:
        st.error("AI analysis unavailable; showing fallback data if present.")
        st.json(analysis)


# ---------------------------------------------------
# STREAMLIT UI (main app) - matches your functional requirements
# ---------------------------------------------------
def run_streamlit_app():
    st.set_page_config(
        page_title="AI Business Intelligence Dashboard",
        layout="wide",
        page_icon="📊",
        initial_sidebar_state="expanded"
    )

    st.title("🤖 AI-Powered Google Reviews Intelligence Platform")
    st.markdown("**Enterprise-grade sentiment analysis | GPT-4o powered | Real-time insights**")

    # Config validation
    if not client or not SERPAPI_KEY:
        st.error("""
        **🚫 Configuration Error**

        Please create `config.py` in your project root with:
        ```
        SERPAPI_KEY = "your_serpapi_key"
        OPENAI_API_KEY = "your_openai_api_key"
        ```
        Or set environment variables `SERPAPI_KEY` and `OPENAI_API_KEY`.
        """)
        st.stop()

    use_demo_button = st.button("▶️ Run Demo (preloaded sample)")

    # Provide a default sample URL for user convenience
    DEFAULT_DEMO_URL = (
        "https://www.google.com/maps/place/Example+Business/"
        "data=!4m6!3m5!1s0x549041cdf279071f:0xb4634cde435eb7ec!8m2!3d12.9715987!4d77.594566"
    )

    # Main input area: use demo_place_url if provided else a sensible default
    default_input = DEFAULT_DEMO_URL
    maps_url = st.text_input(
        "📍 Google Maps Business URL",
        value=default_input,
        placeholder="Paste Google Maps place URL (or use demo)",
        help="Paste a Google Maps place URL and click Analyze. Leave default demo URL to test quickly."
    )

    # Analyze button
    analyze_clicked = st.button("🚀 ANALYZE WITH GPT-4o", type="primary", use_container_width=True)

    # If Analyze clicked, run the pipeline
    if analyze_clicked:
        if not maps_url:
            st.warning("⚠️ Enter Google Maps URL first")
        else:
            with st.spinner("🔍 Extracting Place ID → Fetching Reviews → GPT-4o Analysis..."):
                try:
                    place_id, reviews, analysis = analyze_place(maps_url)
                    render_analysis(place_id, reviews, analysis)
                except Exception as e:
                    st.error(f"❌ Analysis failed: {str(e)}")
                    st.info("Verify URL format and API key validity")

    # Demo button behavior (sidebar)
    if use_demo_button:
        # If user provided a Demo URL in sidebar, use it; else use default demo place_id
        demo_url_to_use = DEFAULT_DEMO_URL
        with st.spinner("🔍 Running Demo: Fetching Reviews → GPT-4o Analysis..."):
            try:
                place_id, reviews, analysis = analyze_place(demo_url_to_use)
                render_analysis(place_id, reviews, analysis)
            except Exception as e:
                st.error(f"❌ Demo failed: {str(e)}")
                st.info("Ensure SERPAPI_KEY is valid and network is available")


# ---------------------------------------------------
# ENTRYPOINT
# ---------------------------------------------------
if __name__ == "__main__":
    run_streamlit_app()
