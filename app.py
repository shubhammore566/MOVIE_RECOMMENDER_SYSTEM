"""
Advanced Movie Recommendation System (MovieLens 100K) - Streamlit Dashboard
=============================================================================
Item-based Collaborative Filtering (Cosine Similarity) + EDA + Content-based
fallback + User-level recommendations, wrapped in an interactive dashboard.

Sections (sidebar):
  1. Overview
  2. Data Explorer (upload your own ratings/movies CSV or use bundled MovieLens 100K)
  3. Exploratory Data Analysis
  4. Movie-to-Movie Recommendations (item-based CF)
  5. User Recommendations (personalized picks)
  6. Similarity Explorer (heatmap)

Run:
    streamlit run app.py
"""

import os

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from utils.recommender import (
    load_default_data,
    merge_data,
    build_user_movie_matrix,
    build_similarity_matrix,
    recommend_similar_movies,
    popularity_recommendations,
    genre_based_recommendations,
    user_based_top_picks,
    genre_distribution,
    GENRE_COLS,
)

# --------------------------------------------------------------------------
# Page config & style
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header { font-size: 2.2rem; font-weight: 800; color: #E50914; margin-bottom: 0px; }
    .sub-header { color: #555; font-size: 1rem; margin-top: 0px; }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="main-header">🎬 Advanced Movie Recommendation System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">MovieLens 100K &nbsp;|&nbsp; Item-Based Collaborative Filtering '
    '(Cosine Similarity) + EDA + Content-Based Fallback</p>',
    unsafe_allow_html=True,
)
st.divider()

# --------------------------------------------------------------------------
# Sidebar - navigation & data source
# --------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

st.sidebar.title("📂 Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Overview",
        "📊 Data Explorer",
        "🔍 Exploratory Analysis",
        "🎯 Movie Recommendations",
        "👤 Recommendations For a User",
        "🔥 Similarity Heatmap",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("📁 Dataset Source")
st.sidebar.caption("Upload your own MovieLens-style CSVs, or use the bundled 100K dataset.")

uploaded_ratings = st.sidebar.file_uploader(
    "Upload ratings CSV (user_id, movie_id, rating, timestamp)", type=["csv"], key="ratings_upl"
)
uploaded_movies = st.sidebar.file_uploader(
    "Upload movies CSV (movie_id, title, ...genres)", type=["csv"], key="movies_upl"
)

if uploaded_ratings is not None and uploaded_movies is not None:
    ratings = pd.read_csv(uploaded_ratings)
    movies = pd.read_csv(uploaded_movies)
    users = None
    st.sidebar.success(f"Loaded uploaded dataset: {len(ratings)} ratings, {len(movies)} movies")
else:
    movies, ratings, users = load_default_data(DATA_DIR)
    st.sidebar.info(f"Using bundled MovieLens 100K ({len(ratings):,} ratings, {len(movies):,} movies)")

st.sidebar.divider()
min_ratings_filter = st.sidebar.slider(
    "Min. ratings per movie (for matrix / popularity)", min_value=1, max_value=50, value=5
)

# --------------------------------------------------------------------------
# Core pipeline (cached)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=True)
def run_pipeline(ratings: pd.DataFrame, movies: pd.DataFrame, min_ratings: int):
    required_r = {"user_id", "movie_id", "rating"}
    required_m = {"movie_id", "title"}
    if not required_r.issubset(ratings.columns) or not required_m.issubset(movies.columns):
        return None, "Dataset must contain ratings[user_id, movie_id, rating] and movies[movie_id, title]."

    df = merge_data(ratings, movies)

    # filter movies with too few ratings (keeps the similarity matrix manageable & meaningful)
    counts = df.groupby("title")["rating"].count()
    valid_titles = counts[counts >= min_ratings].index
    df_f = df[df["title"].isin(valid_titles)]

    movie_matrix = build_user_movie_matrix(df_f)
    similarity_df = build_similarity_matrix(movie_matrix)

    result = {
        "df": df,
        "df_filtered": df_f,
        "movie_matrix": movie_matrix,
        "similarity_df": similarity_df,
    }
    return result, None


result, error = run_pipeline(ratings, movies, min_ratings_filter)
if error:
    st.error(error)
    st.stop()

df = result["df"]
movie_matrix = result["movie_matrix"]
similarity_df = result["similarity_df"]
all_titles = sorted(similarity_df.columns.tolist())

# ==========================================================================
# PAGE 1: OVERVIEW
# ==========================================================================
if page == "🏠 Overview":
    st.subheader("Project Overview")
    st.write(
        "This dashboard builds a movie recommender on the **MovieLens 100K** dataset "
        "using **item-based collaborative filtering** — movies are compared via "
        "**cosine similarity** on how users rated them. It also includes a "
        "**content-based (genre) fallback**, **popularity ranking**, and "
        "**per-user personalized recommendations**."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Ratings", f"{len(df):,}")
    c2.metric("Unique Movies", f"{df['movie_id'].nunique():,}")
    c3.metric("Unique Users", f"{df['user_id'].nunique():,}")
    c4.metric("Avg Rating", f"{df['rating'].mean():.2f} ⭐")

    st.markdown("### Rating distribution")
    fig = px.histogram(df, x="rating", nbins=5, title="Overall Rating Distribution",
                        color_discrete_sequence=["#E50914"])
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### How it works")
    st.markdown(
        """
        1. **Data** – MovieLens 100K ratings + movie metadata (or your uploaded CSVs).
        2. **User-Movie Matrix** – pivot ratings into a users × movies matrix.
        3. **Cosine Similarity** – compute movie-movie similarity from the (filled) matrix.
        4. **Item-Based CF** – recommend movies most similar to a chosen movie.
        5. **User Recommendations** – weighted similarity across a user's rated movies to predict unseen movies they'd like.
        6. **Content-Based Fallback** – genre-overlap recommendations for movies with sparse ratings.
        """
    )

# ==========================================================================
# PAGE 2: DATA EXPLORER
# ==========================================================================
elif page == "📊 Data Explorer":
    st.subheader("Dataset Preview")

    tab1, tab2 = st.tabs(["Ratings", "Movies"])
    with tab1:
        st.write(f"Shape: **{ratings.shape[0]:,} rows × {ratings.shape[1]} columns**")
        st.dataframe(ratings.head(50), use_container_width=True)
        st.dataframe(ratings.describe().T, use_container_width=True)
        st.download_button(
            "⬇️ Download ratings CSV", data=ratings.to_csv(index=False).encode("utf-8"),
            file_name="ratings.csv", mime="text/csv",
        )
    with tab2:
        st.write(f"Shape: **{movies.shape[0]:,} rows × {movies.shape[1]} columns**")
        st.dataframe(movies.head(50), use_container_width=True)
        st.download_button(
            "⬇️ Download movies CSV", data=movies.to_csv(index=False).encode("utf-8"),
            file_name="movies.csv", mime="text/csv",
        )

# ==========================================================================
# PAGE 3: EXPLORATORY DATA ANALYSIS
# ==========================================================================
elif page == "🔍 Exploratory Analysis":
    st.subheader("Exploratory Data Analysis")

    col1, col2 = st.columns(2)
    with col1:
        top_movies = df["title"].value_counts().head(15).sort_values()
        fig = px.bar(x=top_movies.values, y=top_movies.index, orientation="h",
                     title="Top 15 Most Rated Movies", labels={"x": "Number of Ratings", "y": "Movie"},
                     color_discrete_sequence=["#E50914"])
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        top_rated = (
            df.groupby("title")["rating"].agg(["mean", "count"]).query("count >= 20")
            .sort_values("mean", ascending=False).head(15).sort_values("mean")
        )
        fig = px.bar(x=top_rated["mean"], y=top_rated.index, orientation="h",
                     title="Top 15 Highest Avg-Rated Movies (min 20 ratings)",
                     labels={"x": "Average Rating", "y": "Movie"},
                     color_discrete_sequence=["#221f1f"])
        st.plotly_chart(fig, use_container_width=True)

    if "genre_cols_available" or any(c in movies.columns for c in GENRE_COLS):
        st.markdown("### Genre Distribution")
        gdist = genre_distribution(movies)
        if not gdist.empty:
            fig = px.bar(x=gdist.index, y=gdist.values, title="Number of Movies per Genre",
                         labels={"x": "Genre", "y": "Count"}, color_discrete_sequence=["#B81D24"])
            st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        ratings_per_user = df.groupby("user_id")["rating"].count()
        fig = px.histogram(ratings_per_user, nbins=40, title="Ratings per User Distribution",
                            labels={"value": "Number of Ratings"}, color_discrete_sequence=["#0071EB"])
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        ratings_per_movie = df.groupby("title")["rating"].count()
        fig = px.histogram(ratings_per_movie, nbins=40, title="Ratings per Movie Distribution",
                            labels={"value": "Number of Ratings"}, color_discrete_sequence=["#00A86B"])
        st.plotly_chart(fig, use_container_width=True)

    if users is not None and "age" in users.columns:
        st.markdown("### User Demographics")
        colu1, colu2 = st.columns(2)
        with colu1:
            fig = px.histogram(users, x="age", nbins=30, title="User Age Distribution",
                                color_discrete_sequence=["#F5A623"])
            st.plotly_chart(fig, use_container_width=True)
        with colu2:
            if "occupation" in users.columns:
                occ = users["occupation"].value_counts()
                fig = px.bar(x=occ.values, y=occ.index, orientation="h", title="User Occupations",
                             labels={"x": "Count", "y": "Occupation"}, color_discrete_sequence=["#7C4DFF"])
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Ratings Over Time")
    if "timestamp" in df.columns:
        ts = df.copy()
        ts["date"] = pd.to_datetime(ts["timestamp"], unit="s")
        ts["year_month"] = ts["date"].dt.to_period("M").astype(str)
        monthly = ts.groupby("year_month")["rating"].count().reset_index()
        fig = px.line(monthly, x="year_month", y="rating", title="Ratings Volume Over Time",
                      labels={"rating": "Number of Ratings", "year_month": "Month"})
        st.plotly_chart(fig, use_container_width=True)

# ==========================================================================
# PAGE 4: MOVIE-TO-MOVIE RECOMMENDATIONS
# ==========================================================================
elif page == "🎯 Movie Recommendations":
    st.subheader("Find Movies Similar To...")

    default_idx = all_titles.index("Star Wars (1977)") if "Star Wars (1977)" in all_titles else 0
    movie_choice = st.selectbox("Pick a movie", all_titles, index=default_idx)
    top_n = st.slider("How many recommendations?", 5, 20, 10)

    method = st.radio("Recommendation method", ["Item-Based CF (Cosine Similarity)", "Content-Based (Genre Overlap)"], horizontal=True)

    if method.startswith("Item-Based"):
        recs = recommend_similar_movies(similarity_df, movie_choice, n=top_n)
        if recs.empty:
            st.warning("Not enough rating data for this movie to compute similarity.")
        else:
            st.markdown(f"### Top {top_n} movies similar to **{movie_choice}**")
            fig = px.bar(
                x=recs.values[::-1], y=recs.index[::-1], orientation="h",
                title=f"Recommendations for {movie_choice}", labels={"x": "Cosine Similarity", "y": "Movie"},
                color_discrete_sequence=["#E50914"],
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(recs.rename("similarity_score").reset_index().rename(columns={"index": "title"}),
                         use_container_width=True)
    else:
        recs = genre_based_recommendations(movies, ratings, movie_choice, n=top_n)
        if recs.empty:
            st.warning("Could not compute genre-based recommendations for this movie.")
        else:
            st.markdown(f"### Top {top_n} genre-similar movies to **{movie_choice}**")
            fig = px.bar(recs.sort_values("genre_overlap"), x="genre_overlap", y="title", orientation="h",
                         title=f"Genre-based recommendations for {movie_choice}",
                         color="avg_rating", color_continuous_scale="Reds")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(recs, use_container_width=True)

    st.divider()
    st.markdown("### 🔥 Most Popular Movies (fallback / cold-start)")
    pop = popularity_recommendations(df, n=10, min_ratings=min_ratings_filter * 2)
    fig = px.bar(pop.sort_values("avg_rating"), x="avg_rating", y="title", orientation="h",
                 title="Popularity-Based Recommendations", color="num_ratings", color_continuous_scale="Blues")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pop, use_container_width=True)

# ==========================================================================
# PAGE 5: USER-LEVEL RECOMMENDATIONS
# ==========================================================================
elif page == "👤 Recommendations For a User":
    st.subheader("Personalized Recommendations for a User")

    user_ids = sorted(df["user_id"].unique().tolist())
    user_choice = st.selectbox("Pick a user ID", user_ids)
    top_n_user = st.slider("How many recommendations?", 5, 20, 10, key="user_topn")

    user_history = df[df["user_id"] == user_choice].sort_values("rating", ascending=False)
    st.markdown(f"**User {user_choice}'s top-rated movies (history):**")
    st.dataframe(user_history[["title", "rating"]].head(15), use_container_width=True)

    picks = user_based_top_picks(df, movie_matrix, similarity_df, user_choice, n=top_n_user)
    if picks.empty:
        st.warning("Not enough data to generate personalized recommendations for this user.")
    else:
        st.markdown(f"### Recommended movies for User {user_choice}")
        fig = px.bar(
            picks.sort_values("predicted_score"), x="predicted_score", y="title", orientation="h",
            title=f"Top Picks for User {user_choice}", color_discrete_sequence=["#0071EB"],
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(picks, use_container_width=True)

    if users is not None and user_choice in users.get("user_id", pd.Series(dtype=int)).values:
        st.markdown("### User Profile")
        profile = users[users["user_id"] == user_choice].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Age", int(profile.get("age", 0)))
        c2.metric("Gender", profile.get("gender", "N/A"))
        c3.metric("Occupation", profile.get("occupation", "N/A"))

# ==========================================================================
# PAGE 6: SIMILARITY HEATMAP
# ==========================================================================
elif page == "🔥 Similarity Heatmap":
    st.subheader("Movie-Movie Similarity Heatmap")
    n_show = st.slider("Number of movies to show (top rated)", 10, 40, 20)

    top_titles = df["title"].value_counts().head(n_show).index.tolist()
    subset = similarity_df.loc[top_titles, top_titles]

    fig = px.imshow(
        subset, color_continuous_scale="Viridis", aspect="auto",
        title=f"Cosine Similarity Heatmap — Top {n_show} Most-Rated Movies",
    )
    fig.update_layout(height=700)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Similarity Network (top pairs)")
    sim_pairs = (
        subset.where(np.triu(np.ones(subset.shape), k=1).astype(bool))
        .stack()
        .reset_index()
    )
    sim_pairs.columns = ["movie_a", "movie_b", "similarity"]
    sim_pairs = sim_pairs.sort_values("similarity", ascending=False).head(15)
    st.dataframe(sim_pairs, use_container_width=True)

st.sidebar.divider()
st.sidebar.caption("Movie Recommendation System POC · Built with Streamlit + scikit-learn · MovieLens 100K")
