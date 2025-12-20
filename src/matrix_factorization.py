# src/matrix_factorization.py

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd


@dataclass
class MFModel:
    """
    Stores trained Matrix Factorization parameters.

    P: user latent matrix (num_users x k)
    Q: item latent matrix (num_items x k)
    b_u: user bias vector (num_users,)
    b_i: item bias vector (num_items,)
    mu: global mean rating (float)
    history: training metrics across epochs
    """
    P: np.ndarray
    Q: np.ndarray
    b_u: np.ndarray
    b_i: np.ndarray
    mu: float
    history: Dict[str, List[float]]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute RMSE manually for compatibility across sklearn versions.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def train_mf_sgd(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    num_users: int,
    num_items: int,
    k: int = 20,
    lr: float = 0.01,
    reg: float = 0.02,
    epochs: int = 10,
    seed: int = 42,
    verbose: bool = True
) -> MFModel:
    """
    Train Matrix Factorization using Stochastic Gradient Descent (SGD).

    train_data / test_data must contain columns:
      - u_idx (int)
      - i_idx (int)
      - rating (float)
    """
    rng = np.random.default_rng(seed)

    # Initialize parameters
    P = 0.1 * rng.standard_normal((num_users, k))
    Q = 0.1 * rng.standard_normal((num_items, k))
    b_u = np.zeros(num_users, dtype=float)
    b_i = np.zeros(num_items, dtype=float)

    mu = float(train_data["rating"].mean())

    history = {"train_rmse": [], "test_rmse": []}

    u_arr = train_data["u_idx"].to_numpy(dtype=int)
    i_arr = train_data["i_idx"].to_numpy(dtype=int)
    r_arr = train_data["rating"].to_numpy(dtype=float)

    tu_arr = test_data["u_idx"].to_numpy(dtype=int)
    ti_arr = test_data["i_idx"].to_numpy(dtype=int)
    tr_arr = test_data["rating"].to_numpy(dtype=float)

    n = len(train_data)

    for epoch in range(1, epochs + 1):
        # Shuffle each epoch (important for SGD)
        idx = rng.permutation(n)
        u_shuf = u_arr[idx]
        i_shuf = i_arr[idx]
        r_shuf = r_arr[idx]

        # SGD updates (one rating at a time)
        for u, it, r in zip(u_shuf, i_shuf, r_shuf):
            pred = mu + b_u[u] + b_i[it] + np.dot(P[u], Q[it])
            err = r - pred

            # Bias updates (with L2 regularization)
            b_u[u] += lr * (err - reg * b_u[u])
            b_i[it] += lr * (err - reg * b_i[it])

            # Latent factor updates
            P_u = P[u].copy()
            P[u] += lr * (err * Q[it] - reg * P[u])
            Q[it] += lr * (err * P_u  - reg * Q[it])

        # Compute RMSE on train and test
        train_preds = mu + b_u[u_arr] + b_i[i_arr] + np.sum(P[u_arr] * Q[i_arr], axis=1)
        test_preds  = mu + b_u[tu_arr] + b_i[ti_arr] + np.sum(P[tu_arr] * Q[ti_arr], axis=1)

        train_rmse_val = rmse(r_arr, train_preds)
        test_rmse_val  = rmse(tr_arr, test_preds)

        history["train_rmse"].append(train_rmse_val)
        history["test_rmse"].append(test_rmse_val)

        if verbose:
            print(f"Epoch {epoch:02d}/{epochs} | Train RMSE: {train_rmse_val:.4f} | Test RMSE: {test_rmse_val:.4f}")

    return MFModel(P=P, Q=Q, b_u=b_u, b_i=b_i, mu=mu, history=history)


def predict_rating(
    model: MFModel,
    user_idx: int,
    item_idx: int
) -> float:
    """
    Predict rating using trained MF parameters (indexed form).
    """
    return float(model.mu + model.b_u[user_idx] + model.b_i[item_idx] + np.dot(model.P[user_idx], model.Q[item_idx]))


def recommend_top_n(
    model: MFModel,
    train_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    user_id: int,
    user_to_index: Dict[int, int],
    item_to_index: Dict[int, int],
    n: int = 10
) -> pd.DataFrame:
    """
    Recommend Top-N movies for a user.

    - Excludes movies already rated by the user in train_df
    - Uses raw user_id/movie_id + mapping dicts to connect to latent matrices
    """
    if user_id not in user_to_index:
        raise ValueError("User not found in training. Pick a user_id that exists in train_df.")

    u = user_to_index[user_id]

    rated_set = set(train_df.loc[train_df["user_id"] == user_id, "movie_id"].unique())
    candidate_movie_ids = [mid for mid in item_to_index.keys() if mid not in rated_set]

    preds = []
    for mid in candidate_movie_ids:
        i = item_to_index[mid]
        preds.append((mid, predict_rating(model, u, i)))

    preds_sorted = sorted(preds, key=lambda x: x[1], reverse=True)[:n]

    recs = pd.DataFrame(preds_sorted, columns=["movie_id", "predicted_rating"])
    recs = recs.merge(movies_df[["movie_id", "title"]], on="movie_id", how="left")
    recs = recs[["title", "predicted_rating", "movie_id"]]

    return recs
