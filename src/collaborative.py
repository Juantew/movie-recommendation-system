"""
src/collaborative.py

Similarity-based Collaborative Filtering (CF) for MovieLens-style ratings.

What this module provides:
- Build a user–item matrix from training ratings
- Compute cosine similarity matrices (user-user and item-item)
- Predict ratings using:
  - User-based CF (similar users)
  - Item-based CF (similar items)
- Generate Top-N recommendations for a given user

Notes (important for understanding):
- We fill NaNs with 0 ONLY when computing cosine similarity.
  0 means "no interaction / no rating", not an actual rating of 0.
- Predictions use weighted averages based on similarity.
- Fallback logic is included for sparse or missing cases:
  movie mean -> user mean -> global mean (depending on context)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ModelType = Literal["user", "item"]


# -----------------------------
# Data container (clean API)
# -----------------------------
@dataclass(frozen=True)
class CFArtifacts:
    """
    Holds everything needed to make CF predictions + recommendations.

    Attributes:
        user_item_train: pivot table (rows=user_id, cols=movie_id, values=rating, NaN if missing)
        user_sim_df: user-user cosine similarity matrix (index/cols=user_id)
        item_sim_df: item-item cosine similarity matrix (index/cols=movie_id)
        global_mean: global mean rating from training set
        movie_means: mean rating per movie from training set
        user_means: mean rating per user from training set
    """
    user_item_train: pd.DataFrame
    user_sim_df: pd.DataFrame
    item_sim_df: pd.DataFrame
    global_mean: float
    movie_means: pd.Series
    user_means: pd.Series


# -----------------------------
# Build artifacts
# -----------------------------
def prepare_cf_artifacts(train_df: pd.DataFrame) -> CFArtifacts:
    """
    Build the user-item matrix and similarity matrices using training data only.

    Args:
        train_df: DataFrame with columns ['user_id', 'movie_id', 'rating'] (timestamp optional)

    Returns:
        CFArtifacts with matrix, similarities, and fallback statistics.
    """
    required = {"user_id", "movie_id", "rating"}
    missing = required - set(train_df.columns)
    if missing:
        raise ValueError(f"train_df is missing required columns: {missing}")

    # 1) User-item matrix (NaNs represent missing ratings)
    user_item_train = train_df.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating"
    )

    # 2) Similarity matrices
    # Cosine similarity needs numeric values with no NaNs → fill with 0 for similarity only.
    filled = user_item_train.fillna(0)

    # User-user similarity: compare users by rating vectors
    user_sim = cosine_similarity(filled)
    user_sim_df = pd.DataFrame(user_sim, index=user_item_train.index, columns=user_item_train.index)

    # Item-item similarity: compare items by rating vectors across users (transpose)
    item_sim = cosine_similarity(filled.T)
    item_sim_df = pd.DataFrame(item_sim, index=user_item_train.columns, columns=user_item_train.columns)

    # 3) Fallback statistics (computed from training data)
    global_mean = float(train_df["rating"].mean())
    movie_means = train_df.groupby("movie_id")["rating"].mean()
    user_means = train_df.groupby("user_id")["rating"].mean()

    return CFArtifacts(
        user_item_train=user_item_train,
        user_sim_df=user_sim_df,
        item_sim_df=item_sim_df,
        global_mean=global_mean,
        movie_means=movie_means,
        user_means=user_means
    )


# -----------------------------
# Prediction: User-based CF
# -----------------------------
def predict_user_based(artifacts: CFArtifacts, user_id: int, movie_id: int, k: int = 20) -> float:
    """
    Predict a rating using USER-based collaborative filtering.

    Steps:
    1) Find users most similar to target user (cosine similarity)
    2) Keep only neighbors who rated the target movie
    3) Predict as similarity-weighted average of neighbor ratings

    Fallbacks:
    - Unknown user → movie mean (if available) else global mean
    - Unknown movie → user mean (if available) else global mean
    - No neighbors / zero similarity → movie mean else global mean

    Args:
        artifacts: CFArtifacts produced by prepare_cf_artifacts(train_df)
        user_id: target user_id
        movie_id: target movie_id
        k: number of nearest neighbors

    Returns:
        Predicted rating (float)
    """
    uim = artifacts.user_item_train
    user_sim_df = artifacts.user_sim_df

    # Cold-start: user not in training
    if user_id not in uim.index:
        return float(artifacts.movie_means.get(movie_id, artifacts.global_mean))

    # Movie not in training matrix
    if movie_id not in uim.columns:
        return float(artifacts.user_means.get(user_id, artifacts.global_mean))

    # Similarities between target user and all users
    sims = user_sim_df.loc[user_id].copy()

    # Ratings for this movie across users
    movie_ratings = uim[movie_id]

    # Only users who rated this movie
    valid_users = movie_ratings.dropna().index
    if len(valid_users) == 0:
        return float(artifacts.movie_means.get(movie_id, artifacts.global_mean))

    # Keep similarities only for valid users
    sims = sims.loc[valid_users]

    # Remove self similarity to avoid trivial “neighbor”
    sims = sims.drop(labels=[user_id], errors="ignore")

    # Take top-k most similar users
    top_k = sims.sort_values(ascending=False).head(k)

    # If all similarities are zero, fall back
    if top_k.sum() == 0:
        return float(artifacts.movie_means.get(movie_id, artifacts.global_mean))

    # Similarity-weighted average of neighbor ratings
    neighbor_ratings = movie_ratings.loc[top_k.index]
    pred = np.dot(top_k.values, neighbor_ratings.values) / top_k.sum()

    return float(pred)


# -----------------------------
# Prediction: Item-based CF
# -----------------------------
def predict_item_based(artifacts: CFArtifacts, user_id: int, movie_id: int, k: int = 20) -> float:
    """
    Predict a rating using ITEM-based collaborative filtering.

    Steps:
    1) Find movies the user has rated
    2) Find which of those movies are most similar to the target movie
    3) Predict as similarity-weighted average of the user's ratings on similar movies

    Fallbacks:
    - Unknown user → movie mean else global mean
    - Unknown movie → user mean else global mean
    - User has no ratings → global mean
    - All similarities 0 → user mean else global mean

    Args:
        artifacts: CFArtifacts produced by prepare_cf_artifacts(train_df)
        user_id: target user_id
        movie_id: target movie_id
        k: number of nearest neighbor items

    Returns:
        Predicted rating (float)
    """
    uim = artifacts.user_item_train
    item_sim_df = artifacts.item_sim_df

    # Cold-start: user not in training
    if user_id not in uim.index:
        return float(artifacts.movie_means.get(movie_id, artifacts.global_mean))

    # Movie not in training matrix
    if movie_id not in uim.columns:
        return float(artifacts.user_means.get(user_id, artifacts.global_mean))

    # Movies the user has rated
    user_ratings = uim.loc[user_id].dropna()
    if user_ratings.empty:
        return float(artifacts.global_mean)

    # Similarities of target movie to all movies
    sims = item_sim_df.loc[movie_id].copy()

    # Keep only movies the user rated
    sims = sims.loc[user_ratings.index]

    # Remove self similarity if present
    sims = sims.drop(labels=[movie_id], errors="ignore")

    # Take top-k most similar rated movies
    top_k = sims.sort_values(ascending=False).head(k)

    if top_k.sum() == 0:
        return float(artifacts.user_means.get(user_id, artifacts.global_mean))

    neighbor_ratings = user_ratings.loc[top_k.index]
    pred = np.dot(top_k.values, neighbor_ratings.values) / top_k.sum()

    return float(pred)


# -----------------------------
# Top-N Recommendations
# -----------------------------
def recommend_top_n(
    artifacts: CFArtifacts,
    movies_df: pd.DataFrame,
    user_id: int,
    model: ModelType = "item",
    n: int = 10,
    k: int = 20,
    exclude_rated: bool = True
) -> pd.DataFrame:
    """
    Recommend Top-N movies for a user using CF predictions.

    Args:
        artifacts: CFArtifacts from prepare_cf_artifacts(train_df)
        movies_df: DataFrame with at least ['movie_id','title']
        user_id: target user
        model: "user" or "item"
        n: number of recommendations to return (Top-N)
        k: neighbors used by predictor
        exclude_rated: if True, do not recommend movies already rated by the user in train

    Returns:
        DataFrame with columns: ['title','predicted_rating','movie_id']
    """
    required = {"movie_id", "title"}
    missing = required - set(movies_df.columns)
    if missing:
        raise ValueError(f"movies_df is missing required columns: {missing}")

    uim = artifacts.user_item_train

    if user_id not in uim.index:
        raise ValueError("User not found in training data. Pick a user_id present in train.")

    # Movies user already rated (train)
    rated = set(uim.loc[user_id].dropna().index) if exclude_rated else set()

    # Candidate movies = all movies in training matrix that user hasn't rated
    candidates = [mid for mid in uim.columns if mid not in rated]

    # Predict for each candidate movie
    if model == "user":
        preds = [(mid, predict_user_based(artifacts, user_id, mid, k=k)) for mid in candidates]
    else:
        preds = [(mid, predict_item_based(artifacts, user_id, mid, k=k)) for mid in candidates]

    # Sort predictions high → low and select top N
    preds_sorted = sorted(preds, key=lambda x: x[1], reverse=True)[:n]

    recs = pd.DataFrame(preds_sorted, columns=["movie_id", "predicted_rating"])
    recs = recs.merge(movies_df[["movie_id", "title"]], on="movie_id", how="left")
     # Clean column order for display (title first is nicer for humans/recruiters)
    recs = recs[["title", "predicted_rating", "movie_id"]]

    return recs


   
