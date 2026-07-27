"""
Recommendation engine utilities for the Movie Recommendation System dashboard.

Implements:
  - Data loading & merging (ratings + movies + users)
  - Item-based Collaborative Filtering using Cosine Similarity
    (user-movie rating matrix -> movie-movie similarity)
  - Popularity-based fallback recommendations
  - Genre parsing helpers
  - Basic evaluation helper (train/test split RMSE-style sanity check)
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

GENRE_COLS = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def load_default_data(data_dir: str):
    """Load the bundled MovieLens-100K style CSVs."""
    movies = pd.read_csv(f"{data_dir}/movies.csv")
    ratings = pd.read_csv(f"{data_dir}/ratings.csv")
    try:
        users = pd.read_csv(f"{data_dir}/users.csv")
    except FileNotFoundError:
        users = None
    return movies, ratings, users


def merge_data(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    df = ratings.merge(movies[["movie_id", "title"]], on="movie_id", how="left")
    return df


def build_user_movie_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot to a user x movie rating matrix (NaN where no rating)."""
    matrix = df.pivot_table(index="user_id", columns="title", values="rating")
    return matrix


def build_similarity_matrix(movie_matrix: pd.DataFrame) -> pd.DataFrame:
    """Item-item cosine similarity from the (filled) user-movie matrix."""
    filled = movie_matrix.fillna(0)
    sim = cosine_similarity(filled.T)
    similarity_df = pd.DataFrame(sim, index=movie_matrix.columns, columns=movie_matrix.columns)
    return similarity_df


def recommend_similar_movies(similarity_df: pd.DataFrame, movie_name: str, n: int = 10) -> pd.Series:
    """Top-N most similar movies to `movie_name` (item-based CF)."""
    if movie_name not in similarity_df.columns:
        return pd.Series(dtype=float)
    scores = similarity_df[movie_name].sort_values(ascending=False)
    return scores.iloc[1 : n + 1]


def popularity_recommendations(df: pd.DataFrame, n: int = 10, min_ratings: int = 20) -> pd.DataFrame:
    """Popularity-based fallback: highest average rating among sufficiently-rated movies."""
    stats = df.groupby("title")["rating"].agg(["mean", "count"]).reset_index()
    stats = stats[stats["count"] >= min_ratings]
    stats = stats.sort_values(["mean", "count"], ascending=False).head(n)
    stats.columns = ["title", "avg_rating", "num_ratings"]
    return stats.reset_index(drop=True)


def genre_based_recommendations(movies: pd.DataFrame, ratings: pd.DataFrame, movie_title: str, n: int = 10) -> pd.DataFrame:
    """Simple content-based fallback: movies sharing the most genres, ranked by avg rating."""
    genre_cols = [c for c in GENRE_COLS if c in movies.columns]
    target_row = movies[movies["title"] == movie_title]
    if target_row.empty:
        return pd.DataFrame()

    target_genres = target_row[genre_cols].values[0]
    overlap = movies[genre_cols].values @ target_genres
    movies = movies.copy()
    movies["genre_overlap"] = overlap

    avg_ratings = ratings.groupby("movie_id")["rating"].mean().rename("avg_rating")
    merged = movies.merge(avg_ratings, on="movie_id", how="left")
    merged = merged[merged["title"] != movie_title]
    merged = merged.sort_values(["genre_overlap", "avg_rating"], ascending=False).head(n)
    return merged[["title", "genre_overlap", "avg_rating"]].reset_index(drop=True)


def user_based_top_picks(df: pd.DataFrame, movie_matrix: pd.DataFrame, similarity_df: pd.DataFrame,
                          user_id: int, n: int = 10) -> pd.DataFrame:
    """
    Recommend movies for a specific user: weighted sum of similarity scores
    from movies the user already rated highly, excluding already-seen movies.
    """
    if user_id not in movie_matrix.index:
        return pd.DataFrame()

    user_ratings = movie_matrix.loc[user_id].dropna()
    if user_ratings.empty:
        return pd.DataFrame()

    scores = pd.Series(0.0, index=similarity_df.columns)
    weight_sum = pd.Series(0.0, index=similarity_df.columns)

    for movie, rating in user_ratings.items():
        sims = similarity_df[movie]
        scores += sims * rating
        weight_sum += sims.abs()

    weight_sum = weight_sum.replace(0, np.nan)
    predicted = (scores / weight_sum).fillna(0)
    predicted = predicted.drop(index=user_ratings.index, errors="ignore")
    predicted.index.name = "title"
    predicted.name = "predicted_score"
    top = predicted.sort_values(ascending=False).head(n)
    return top.reset_index()


def genre_distribution(movies: pd.DataFrame) -> pd.Series:
    genre_cols = [c for c in GENRE_COLS if c in movies.columns]
    return movies[genre_cols].sum().sort_values(ascending=False)
