# 🎬 Advanced Movie Recommendation System (MovieLens 100K)
### Streamlit Dashboard — Item-Based Collaborative Filtering + EDA

A complete, ready-to-run project built from the original notebook's
item-based collaborative filtering approach (cosine similarity on a
user-movie rating matrix), expanded into a full interactive dashboard
with EDA, content-based fallback, popularity ranking, and per-user
personalized recommendations — using the **real MovieLens 100K dataset**
(100,000 ratings, 943 users, 1,682 movies).

---

## 📁 Project Structure

```
movie_recommender_system/
├── app.py                     # Main Streamlit dashboard (run this)
├── data/
│   ├── movies.csv              # 1,682 movies with title + 19 genre flags
│   ├── ratings.csv             # 100,000 user ratings (user_id, movie_id, rating, timestamp)
│   └── users.csv                # 943 users (age, gender, occupation, zip code)
├── utils/
│   └── recommender.py          # All recommendation-engine logic (see below)
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

1. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the dashboard**
   ```bash
   streamlit run app.py
   ```
   (If `streamlit` isn't found as a direct command, use `python -m streamlit run app.py`)

4. Open the URL Streamlit prints (usually `http://localhost:8501`).

---

## 🧭 Dashboard Sections

| Section | What it shows |
|---|---|
| 🏠 Overview | Headline stats, rating distribution, methodology summary |
| 📊 Data Explorer | Ratings & movies tables, stats, CSV upload/download |
| 🔍 Exploratory Analysis | Most-rated movies, top-rated movies, genre distribution, ratings-per-user/movie, user demographics, ratings over time |
| 🎯 Movie Recommendations | Pick any movie → **item-based CF** (cosine similarity) or **content-based (genre overlap)** recommendations, plus a popularity-based fallback list |
| 👤 Recommendations For a User | Pick a user ID → their rating history + **personalized predicted picks** (similarity-weighted from their rated movies) |
| 🔥 Similarity Heatmap | Interactive cosine-similarity heatmap across the most-rated movies + top similar movie pairs |

---

## 🔢 Recommendation Methodology

1. **Data**: MovieLens 100K (`u.data`, `u.item`, `u.user`) parsed into clean CSVs.
2. **User-Movie Matrix**: pivot ratings into a users × movies matrix (NaN where unrated).
3. **Item-Based Collaborative Filtering**: cosine similarity between movie columns
   (movies rated similarly by the same users end up "close" to each other).
4. **Content-Based Fallback**: genre-overlap scoring for movies with sparse ratings
   or cold-start scenarios.
5. **Popularity Ranking**: highest average rating among movies with enough ratings —
   useful as a fallback for brand-new users/items.
6. **Personalized User Recommendations**: for a chosen user, weight movie similarity
   scores by how highly the user rated each movie they've already seen, then rank
   the unseen movies by that weighted score.

---

## 📤 Bring Your Own Data

Upload your own CSVs via the sidebar:
- **ratings.csv**: must contain `user_id`, `movie_id`, `rating` (and ideally `timestamp`)
- **movies.csv**: must contain `movie_id`, `title` (genre columns are optional but enable
  genre charts and content-based recommendations)

---

## 🛠️ Tech Stack

- **Streamlit** – dashboard UI
- **scikit-learn** – cosine similarity
- **Plotly** – all interactive charts
- **pandas / numpy** – data wrangling

---

## 💡 Possible Extensions

- Add matrix factorization (SVD/ALS) for better accuracy on sparse data
- Add RMSE/precision@k evaluation with a held-out test split
- Add TMDb poster images via the TMDb API
- Deploy to Streamlit Community Cloud for a shareable public link

---

## 📜 Dataset Credit

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History
and Context*. ACM Transactions on Interactive Intelligent Systems.
Dataset: [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), GroupLens Research, University of Minnesota.
