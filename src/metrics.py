"""Метрики ранжирования: Recall@k, NDCG@k, MAP@k.

Принимает recommendations: dict[user_idx, list[item_idx]] (упорядочены по убыванию релевантности),
и ground_truth: dict[user_idx, set[item_idx]] — реальные взаимодействия в test.
"""
from __future__ import annotations

import numpy as np


def recall_at_k(recommendations: dict, ground_truth: dict, k: int = 10) -> float:
    scores = []
    for uidx, gt in ground_truth.items():
        if not gt:
            continue
        recs = recommendations.get(uidx, [])[:k]
        if not recs:
            scores.append(0.0)
            continue
        hits = len(set(recs) & gt)
        scores.append(hits / min(len(gt), k))
    return float(np.mean(scores)) if scores else 0.0


def ndcg_at_k(recommendations: dict, ground_truth: dict, k: int = 10) -> float:
    scores = []
    for uidx, gt in ground_truth.items():
        if not gt:
            continue
        recs = recommendations.get(uidx, [])[:k]
        if not recs:
            scores.append(0.0)
            continue
        dcg = 0.0
        for i, item in enumerate(recs, start=1):
            if item in gt:
                dcg += 1.0 / np.log2(i + 1)
        ideal = sum(1.0 / np.log2(i + 1) for i in range(1, min(len(gt), k) + 1))
        scores.append(dcg / ideal if ideal > 0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def map_at_k(recommendations: dict, ground_truth: dict, k: int = 10) -> float:
    scores = []
    for uidx, gt in ground_truth.items():
        if not gt:
            continue
        recs = recommendations.get(uidx, [])[:k]
        if not recs:
            scores.append(0.0)
            continue
        hits, ap = 0, 0.0
        for i, item in enumerate(recs, start=1):
            if item in gt:
                hits += 1
                ap += hits / i
        ap /= min(len(gt), k)
        scores.append(ap)
    return float(np.mean(scores)) if scores else 0.0


def evaluate_all(
    recommendations: dict, ground_truth: dict, ks: list[int] = (10, 20)
) -> dict:
    """Удобный wrapper: считает все метрики на нескольких k и возвращает плоский dict."""
    out = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(recommendations, ground_truth, k)
        out[f"ndcg@{k}"] = ndcg_at_k(recommendations, ground_truth, k)
        out[f"map@{k}"] = map_at_k(recommendations, ground_truth, k)
    return out
