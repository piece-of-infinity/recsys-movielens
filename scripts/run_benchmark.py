"""End-to-end RecSys benchmark on MovieLens-1M.

Run from the repo root:

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python scripts/run_benchmark.py

What it does:
    1. Downloads MovieLens-1M (~6 MB) into ./data if missing.
    2. Time-based train/test split (80/20 cutoff on timestamp).
    3. Evaluates three models on the same split:
         - Popularity baseline
         - ALS (implicit.als.AlternatingLeastSquares)
         - BPR (implicit.bpr.BayesianPersonalizedRanking)
    4. Saves metrics.csv + bar plot to ./images/metrics.png
    5. Prints a Markdown table that can be pasted into README.md.

Total wall time on a 2019+ Mac: ~3-5 minutes (no GPU).
"""

from __future__ import annotations
import os, time, zipfile, urllib.request, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
IMG_DIR = Path("images")
ML_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
TOP_K = 10


def download_data() -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    ratings_path = DATA_DIR / "ml-1m" / "ratings.dat"
    if ratings_path.exists():
        print(f"[data] using cached {ratings_path}")
        return ratings_path
    zip_path = DATA_DIR / "ml-1m.zip"
    print(f"[data] downloading {ML_1M_URL}")
    urllib.request.urlretrieve(ML_1M_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)
    print(f"[data] extracted to {DATA_DIR / 'ml-1m'}")
    return ratings_path


def load_ratings(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="::", engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    print(f"[data] {len(df):,} ratings, {df.user_id.nunique():,} users, {df.item_id.nunique():,} items")
    return df


def time_split(df: pd.DataFrame, q: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = df["timestamp"].quantile(q)
    tr = df[df.timestamp <= cutoff].copy()
    te = df[df.timestamp > cutoff].copy()
    # Keep only test interactions where user has at least one train interaction
    te = te[te.user_id.isin(tr.user_id.unique())]
    print(f"[split] train={len(tr):,} test={len(te):,} (cutoff q={q})")
    return tr, te


def to_csr(df: pd.DataFrame, n_users: int, n_items: int) -> csr_matrix:
    return csr_matrix(
        (np.ones(len(df), dtype=np.float32), (df.user_id.values, df.item_id.values)),
        shape=(n_users, n_items),
    )


def ranking_metrics(test_user_items: dict[int, set[int]], recs: dict[int, list[int]], k: int = 10) -> dict:
    """Compute Recall@k, NDCG@k, MAP@k averaged over users that had test interactions."""
    recalls, ndcgs, aps = [], [], []
    for u, gt in test_user_items.items():
        if not gt or u not in recs:
            continue
        rec = recs[u][:k]
        hit = [1 if i in gt else 0 for i in rec]
        n_hit = sum(hit)
        recalls.append(n_hit / len(gt))
        # NDCG
        dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hit))
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(gt), k)))
        ndcgs.append(dcg / idcg if idcg else 0.0)
        # MAP
        precisions = [sum(hit[: j + 1]) / (j + 1) for j, h in enumerate(hit) if h]
        aps.append(np.mean(precisions) if precisions else 0.0)
    return {f"recall@{k}": np.mean(recalls), f"ndcg@{k}": np.mean(ndcgs), f"map@{k}": np.mean(aps)}


def popularity_recs(train_df: pd.DataFrame, users: list[int], k: int) -> dict[int, list[int]]:
    top = train_df.item_id.value_counts().head(k * 4).index.tolist()
    return {u: top[:k] for u in users}


def als_or_bpr_recs(train_csr: csr_matrix, model, k: int) -> dict[int, list[int]]:
    print(f"[fit] {type(model).__name__}")
    t0 = time.time()
    model.fit(train_csr, show_progress=True)
    print(f"[fit] done in {time.time() - t0:.1f}s")
    n_users = train_csr.shape[0]
    out = {}
    ids, _ = model.recommend(np.arange(n_users), train_csr, N=k, filter_already_liked_items=True)
    for u in range(n_users):
        out[u] = ids[u].tolist()
    return out


def main():
    IMG_DIR.mkdir(exist_ok=True)

    # 1. Load data
    ratings_path = download_data()
    df = load_ratings(ratings_path)

    # Re-index user/item ids contiguously
    u_codes, u_uniques = pd.factorize(df.user_id)
    i_codes, i_uniques = pd.factorize(df.item_id)
    df = df.assign(user_id=u_codes, item_id=i_codes)
    n_users, n_items = len(u_uniques), len(i_uniques)

    # 2. Time-based split
    train_df, test_df = time_split(df, q=0.8)
    test_user_items = test_df.groupby("user_id")["item_id"].apply(set).to_dict()
    train_users = train_df.user_id.unique().tolist()

    train_csr = to_csr(train_df, n_users, n_items)
    print(f"[matrix] {train_csr.shape}, nnz={train_csr.nnz:,}")

    # 3. Run three baselines
    results = []

    # Popularity
    t0 = time.time()
    pop_recs = popularity_recs(train_df, train_users, TOP_K)
    pop_metrics = ranking_metrics(test_user_items, pop_recs, TOP_K)
    pop_metrics["model"] = "Popularity"
    pop_metrics["fit_time_s"] = round(time.time() - t0, 2)
    results.append(pop_metrics)
    print(f"[Popularity] {pop_metrics}")

    # ALS
    from implicit.als import AlternatingLeastSquares
    als = AlternatingLeastSquares(factors=64, regularization=0.1, iterations=20, use_gpu=False)
    t0 = time.time()
    als_recs = als_or_bpr_recs(train_csr, als, TOP_K)
    als_metrics = ranking_metrics(test_user_items, als_recs, TOP_K)
    als_metrics["model"] = "ALS"
    als_metrics["fit_time_s"] = round(time.time() - t0, 2)
    results.append(als_metrics)
    print(f"[ALS] {als_metrics}")

    # BPR
    from implicit.bpr import BayesianPersonalizedRanking
    bpr = BayesianPersonalizedRanking(factors=64, learning_rate=0.05, regularization=0.01, iterations=100, use_gpu=False)
    t0 = time.time()
    bpr_recs = als_or_bpr_recs(train_csr, bpr, TOP_K)
    bpr_metrics = ranking_metrics(test_user_items, bpr_recs, TOP_K)
    bpr_metrics["model"] = "BPR"
    bpr_metrics["fit_time_s"] = round(time.time() - t0, 2)
    results.append(bpr_metrics)
    print(f"[BPR] {bpr_metrics}")

    # 4. Save metrics.csv + plot
    res_df = pd.DataFrame(results)[["model", "recall@10", "ndcg@10", "map@10", "fit_time_s"]]
    res_df.to_csv("metrics.csv", index=False)
    print("\n[result] metrics.csv saved")

    fig, ax = plt.subplots(figsize=(8, 4))
    res_df.set_index("model")[["recall@10", "ndcg@10", "map@10"]].plot.bar(ax=ax, edgecolor="black")
    ax.set_ylabel("metric value")
    ax.set_title("MovieLens-1M ranking metrics @ k=10 (time-based split)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "metrics.png", dpi=150)
    print(f"[result] {IMG_DIR / 'metrics.png'} saved")

    # 5. Print markdown
    print("\n=== Paste this block into README.md ===\n")
    md = res_df.copy()
    for c in ["recall@10", "ndcg@10", "map@10"]:
        md[c] = md[c].round(4)
    md_str = md.to_markdown(index=False)
    print(md_str)


if __name__ == "__main__":
    main()
