import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Load cleaned Netflix data
df = pd.read_csv("cleaned_netflix_data.csv")
df['combined'] = df['title'] + ' ' + df['director'] + ' ' + df['cast'] + ' ' + df['listed_in']

# TF-IDF model
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined'])
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# Function to fetch poster from OMDb
def fetch_poster(title):
    api_key = "24c4c750"
    url = f"http://www.omdbapi.com/?t={title}&apikey={api_key}"
    try:
        res = requests.get(url)
        data = res.json()
        return data.get("Poster", "")
    except:
        return ""

# Recommendation engine
def get_recommendations(title):
    idx = df[df['title'].str.lower() == title.lower()].index
    if len(idx) == 0:
        return pd.DataFrame()
    idx = idx[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
    movie_indices = [i[0] for i in sim_scores]
    return df.iloc[movie_indices]

# Custom CSS for modern look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: white;
    }
    .stButton>button {
        background-color: #FF4B4B;
        color: white;
    }
    .css-1d391kg { color: white; }
    </style>
""", unsafe_allow_html=True)

# App title
st.title("🍿 Netflix Movie Recommendation System")

# Search input
movie_name = st.text_input("🎥 Enter a movie or show name:")

# Session state to track history
if "history" not in st.session_state:
    st.session_state.history = []

# Recommend button
if st.button("Recommend"):
    if movie_name:
        recommendations = get_recommendations(movie_name)
        if not recommendations.empty:
            st.success("✅ Top Recommendations:")
            st.session_state.history.append(movie_name)

            # Show recommended titles and posters
            for _, row in recommendations.iterrows():
                col1, col2 = st.columns([1, 4])
                with col1:
                    poster = fetch_poster(row['title'])
                    if poster:
                        st.image(poster, width=100)
                    else:
                        st.write("🖼️ No Image")
                with col2:
                    st.subheader(row['title'])
                    st.caption(f"🎬 {row['listed_in']}")
        else:
            st.error("❌ No recommendations found. Try another title.")

# Sidebar history
if st.session_state.history:
    st.sidebar.markdown("### 🔍 Search History")
    for title in reversed(st.session_state.history[-5:]):
        st.sidebar.write(f"• {title}")

# Feedback Section
st.markdown("---")
st.subheader("📢 Was this recommendation helpful?")
feedback = st.radio("Your experience:", ["👍 Yes", "👎 No", "🤔 Maybe"])
comment = st.text_area("Any suggestions?", placeholder="Type your feedback here...")

if st.button("Submit Feedback"):
    st.success("🙌 Thank you for your feedback!")
    with open("user_feedback.csv", "a", encoding="utf-8") as f:
        f.write(f"{movie_name},{feedback},{comment}\n")
