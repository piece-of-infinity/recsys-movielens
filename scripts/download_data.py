"""Скачивает MovieLens 100K или 1M в data/.

Запуск:
    python scripts/download_data.py --variant 100k
    python scripts/download_data.py --variant 1m
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import requests

URLS = {
    "100k": "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
    "1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
}

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


def download(variant: str) -> None:
    if variant not in URLS:
        raise ValueError(f"variant must be one of {list(URLS)}, got {variant!r}")

    target_dir = DATA_ROOT / f"ml-{variant}"
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"[ok] {target_dir} уже существует и не пуста — пропускаю.")
        return

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"[..] Скачиваю {URLS[variant]}")
    resp = requests.get(URLS[variant], timeout=120)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(DATA_ROOT)
    print(f"[ok] Распаковано в {target_dir}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=list(URLS), default="100k")
    args = p.parse_args(argv)
    download(args.variant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
