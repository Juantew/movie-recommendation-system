# 🎬 Movie Recommendation System (MovieLens 100K)

## 📌 Project Overview
## Results

- **Baseline (Global Mean) RMSE:** ~1.05  
- **User-Based Collaborative Filtering RMSE:** ~0.99  
- **Item-Based Collaborative Filtering RMSE:** ~0.96  
- **Matrix Factorization (SGD):** learned latent user/item factors for improved personalization  
- **Top-N Recommendations:** produces ranked movie lists tailored to individual users

This project demonstrates the full lifecycle of a recommender system, including data ingestion, exploratory analysis, baseline modeling, similarity-based collaborative filtering, and matrix factorization optimized with stochastic gradient descent.

The goal of this project is to demonstrate:
- Practical recommender system design
- Clean machine learning engineering practices
- Reproducible experimentation
- Clear communication of results

The system is built using **Python, pandas, NumPy, and scikit-learn**, with an emphasis on readability, modularity, and recruiter-ready structure.

---

## 🧠 Approaches Implemented

The project is organized as a sequence of notebooks, each building on the previous one.

### 1️⃣ Exploratory Data Analysis & Baseline
**Notebook:** `01_eda_and_baseline.ipynb`

- Explores rating distributions, sparsity, and user behavior
- Establishes a global-mean baseline for comparison
- Introduces RMSE as the primary evaluation metric

---

### 2️⃣ Collaborative Filtering (Memory-Based)
**Notebook:** `02_collaborative_filtering.ipynb`

Implements two collaborative filtering approaches:

**User-Based Collaborative Filtering**
- Finds users with similar rating patterns
- Predicts ratings using similarity-weighted averages

**Item-Based Collaborative Filtering**
- Finds movies with similar rating patterns
- Predicts ratings using a user’s past ratings on similar items

All collaborative filtering logic is implemented in `src/collaborative.py`, while the notebook focuses on evaluation and interpretation.

---

### 3️⃣ Matrix Factorization (Latent Factors)
**Notebook:** `03_matrix_factorization.ipynb`

- Learns latent user and item embeddings
- Trains using Stochastic Gradient Descent (SGD)
- Incorporates bias terms and regularization
- Evaluates convergence using learning curves
- Generates personalized Top-N recommendations

---
## 📁 Project Structure

movie-recommendation-system/
├── data/
│   └── raw/
│       └── ml-100k/            # (not committed; see .gitignore)
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb
│   ├── 02_collaborative_filtering.ipynb
│   └── 03_matrix_factorization.ipynb
├── src/
│   ├── __init__.py
│   ├── collaborative.py
│   └── matrix_factorization.py
├── requirements.txt
└── README.md




---

## ⚙️ How to Run This Project

### 1️⃣ Clone the Repository
Run the following commands in your terminal:

    git clone https://github.com/Juantew/movie-recommendation-system.git
    cd movie-recommendation-system

---

### 2️⃣ Create and Activate a Virtual Environment
Create a virtual environment to keep dependencies isolated:

    python -m venv .venv

Activate the environment:

**Windows**

    .venv\Scripts\activate

**macOS / Linux**

    source .venv/bin/activate

---

### 3️⃣ Install Project Dependencies
Install all required Python libraries using the requirements file:

    pip install -r requirements.txt

---

### 4️⃣ Download and Place the Dataset
Download the **MovieLens 100K** dataset from GroupLens and extract it to:

    data/raw/ml-100k/

After extraction, the folder should contain files such as:
- `u.data`
- `u.item`
- `u.user`

---

### 5️⃣ Run the Notebooks
Open and run the notebooks **in order**, executing cells **top to bottom** after restarting the kernel:

1. `01_eda_and_baseline.ipynb`
2. `02_collaborative_filtering.ipynb`
3. `03_matrix_factorization.ipynb`

---

## 📊 Results — Collaborative Filtering (MovieLens 100K)

### Quantitative Results (RMSE)

- **User-based CF RMSE:** 0.997  
- **Item-based CF RMSE:** 0.959  

Item-based collaborative filtering achieved lower prediction error, consistent with industry observations that item similarity is more stable than user similarity in sparse datasets.

### Qualitative Results (Top-N Recommendations)

The trained item-based model generates realistic, high-quality movie recommendations.  
Example Top-N recommendations for a sample user include:

- *Little Odessa (1994)*
- *Secrets & Lies (1996)*
- *Breaking the Waves (1996)*
- *The English Patient (1996)*

Predicted ratings fall within a realistic range (≈4.5–4.7), indicating meaningful personalization beyond simple popularity-based baselines.

---

## 📊 Results — Matrix Factorization (SGD)

The Matrix Factorization (MF) model achieved the strongest performance among all
approaches explored in this project.

Using latent user and item factors trained with **stochastic gradient descent (SGD)**,
the model captures underlying preference patterns that are not visible to
neighborhood-based methods alone.

### Performance
- **Evaluation Metric:** Root Mean Squared Error (RMSE)
- **Test Set:** Held-out ratings with known users and movies only (no cold-start leakage)
- **Result:** MF achieves lower RMSE than both the global-mean baseline and
  collaborative filtering models, indicating improved rating prediction accuracy

### Qualitative Results
In addition to improved RMSE, the MF model produces high-quality **Top-N movie
recommendations**, ranking unseen movies by predicted user preference. These
recommendations demonstrate the model’s ability to generalize beyond direct
user–user or item–item similarities.

### Summary
Matrix Factorization provides a strong balance between predictive performance and
scalability, making it a common choice for real-world recommender systems. In this
project, it serves as the most accurate model evaluated and a natural foundation
for future enhancements such as hybrid or implicit-feedback recommenders.


## 👤 Author

**Juante Wilson**  
Aspiring Machine Learning Engineer / Data Scientist  
GitHub: https://github.com/Juantew



