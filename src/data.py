"""Загрузка и подготовка данных MovieLens.

Поддерживает варианты `100k` и `1m`. Делает time-based train/test split:
последние ~20% взаимодействий по timestamp идут в test.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

Variant = Literal["100k", "1m"]
DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


@dataclass
class Interactions:
    """Контейнер для (train, test) и словарей id<->index."""

    train: pd.DataFrame
    test: pd.DataFrame
    user2idx: dict
    item2idx: dict

    @property
    def n_users(self) -> int:
        return len(self.user2idx)

    @property
    def n_items(self) -> int:
        return len(self.item2idx)


def load_ratings(variant: Variant = "1m") -> pd.DataFrame:
    """Возвращает датафрейм со столбцами user_id, item_id, rating, timestamp.

    Ожидается, что данные уже скачаны в data/ml-{variant}/ (см. scripts/download_data.py).
    """
    if variant == "100k":
        path = DATA_ROOT / "ml-100k" / "u.data"
        df = pd.read_csv(
            path, sep="\t", header=None, names=["user_id", "item_id", "rating", "timestamp"]
        )
    elif variant == "1m":
        path = DATA_ROOT / "ml-1m" / "ratings.dat"
        df = pd.read_csv(
            path,
            sep="::",
            engine="python",
            header=None,
            names=["user_id", "item_id", "rating", "timestamp"],
        )
    else:
        raise ValueError(f"Unknown variant: {variant!r}")
    return df


def time_based_split(
    df: pd.DataFrame, test_size: float = 0.2, min_user_interactions: int = 5
) -> Interactions:
    """Время-обусловленный split.

    Сначала фильтруем юзеров с < min_user_interactions взаимодействиями,
    затем берём цельную точку отсечения по timestamp так, чтобы test_size доли
    взаимодействий оказались позже неё.
    """
    counts = df.groupby("user_id").size()
    keep_users = counts[counts >= min_user_interactions].index
    df = df[df["user_id"].isin(keep_users)].copy()

    cutoff = df["timestamp"].quantile(1 - test_size)
    train = df[df["timestamp"] <= cutoff].copy()
    test = df[df["timestamp"] > cutoff].copy()

    # Не учитываем в test пользователей/айтемы, которых не было в train
    test = test[test["user_id"].isin(train["user_id"].unique())]
    test = test[test["item_id"].isin(train["item_id"].unique())]

    user_ids = sorted(train["user_id"].unique().tolist())
    item_ids = sorted(train["item_id"].unique().tolist())
    user2idx = {u: i for i, u in enumerate(user_ids)}
    item2idx = {it: i for i, it in enumerate(item_ids)}

    train["uidx"] = train["user_id"].map(user2idx)
    train["iidx"] = train["item_id"].map(item2idx)
    test["uidx"] = test["user_id"].map(user2idx)
    test["iidx"] = test["item_id"].map(item2idx)

    return Interactions(train=train, test=test, user2idx=user2idx, item2idx=item2idx)


def to_user_item_dict(df: pd.DataFrame) -> dict[int, set[int]]:
    """Группирует df в {uidx: {iidx, ...}} — удобно для подсчёта Recall/NDCG."""
    return df.groupby("uidx")["iidx"].apply(set).to_dict()
