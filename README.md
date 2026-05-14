# RecSys on MovieLens — baselines, ALS, LightFM, Two-Tower (PyTorch)

End-to-end рекомендательная система на открытом датасете MovieLens (100K и 1M).
Сравниваются несколько подходов — от popularity-baseline до neural two-tower на PyTorch.

> Pet-проект под стажировку Data Scientist (e-commerce / маркетплейс).
> Автор: Алёна Фадеева ([@piece-of-infinity](https://github.com/piece-of-infinity))

## Зачем

В e-commerce и маркетплейсах рекомендации — один из главных способов оживить выручку.
Цель проекта — пройти весь путь от EDA до модели с обучением на GPU и оценкой по time-based split, а не «случайному» split, как часто делают в учебных кейсах.

## Стек

`Python 3.10` · `pandas` · `numpy` · `scikit-learn` · `implicit` (ALS + BPR) · `torch` · `matplotlib` / `seaborn` · `tqdm`

## Структура

```
recsys-movielens/
├── README.md                  # ты здесь
├── requirements.txt
├── .gitignore
├── data/                      # сырые/обработанные данные (в git не комитим)
├── notebooks/
│   ├── 01_eda.ipynb           # EDA: распределения, активность, sparsity
│   ├── 02_baseline_popularity.ipynb
│   ├── 03_als_implicit.ipynb
│   ├── 04_lightfm.ipynb
│   └── 05_two_tower_torch.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py                # загрузка MovieLens, time-based split
│   └── metrics.py             # Recall@k, NDCG@k, MAP@k
├── scripts/
│   └── download_data.py       # скачать ml-100k / ml-1m в data/
└── images/                    # графики и метрики для README
```

## Quickstart

```bash
git clone https://github.com/piece-of-infinity/recsys-movielens.git
cd recsys-movielens
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# скачиваем датасет (≈5 МБ для 100K, ≈25 МБ для 1M)
python scripts/download_data.py --variant 100k

# открываем jupyter
jupyter notebook notebooks/01_eda.ipynb
```

## Метрики (заполняется по мере)

Сравнение подходов на MovieLens-1M, time-based split (последние 20% взаимодействий — тест).

| Модель | Recall@10 | NDCG@10 | MAP@10 | Время обучения |
|---|---|---|---|---|
| Popularity baseline | _в работе_ | _в работе_ | _в работе_ | < 1 сек |
| ALS (`implicit`) | _в работе_ | _в работе_ | _в работе_ | _в работе_ |
| BPR (`implicit`) | _в работе_ | _в работе_ | _в работе_ | _в работе_ |
| Two-Tower (PyTorch) | _в работе_ | _в работе_ | _в работе_ | _в работе_ |

## Roadmap

- [ ] `01_eda.ipynb` — распределение оценок, активность пользователей, top-жанры, sparsity матрицы.
- [ ] `02_baseline_popularity.ipynb` — простой бейзлайн «top-N самых популярных», метрики Recall@10 / NDCG@10.
- [ ] `03_als_implicit.ipynb` — ALS (Alternating Least Squares) через `implicit`, подбор `factors` / `regularization`.
- [ ] `04_bpr_implicit.ipynb` — BPR (Bayesian Personalized Ranking) через `implicit`, сравнение с ALS на тех же фичах.
- [ ] `05_two_tower_torch.ipynb` — двухбашенная сетка (user-tower / item-tower), in-batch negatives, обучение на GPU (Colab / Kaggle).
- [ ] Сравнительный отчёт в README с графиками (`images/metrics.png`).
- [ ] (опционально) FastAPI-эндпоинт `/recommend?user_id=...` для демонстрации.

## Метрики и time-based split — почему это важно

Если делать split случайно, утечка из будущего в прошлое раздувает метрики.
В этом проекте я фиксирую дату-разделитель так, чтобы train содержал все взаимодействия до неё, а test — после. Так оценка ближе к реальному продакшену, где модель видит только историческое поведение.

## Что я отсюда показываю на собесе

- Чтение/обработка большого датасета взаимодействий (1M ratings).
- Подсчёт ranking-метрик руками (`Recall@k`, `NDCG@k`) — без библиотечной чёрной коробки.
- Сравнение классики (ALS) и нейросети (Two-Tower) на одних и тех же данных.
- Time-based split, in-batch negatives — то, что отличает «учебный» recsys от продакшен-style.

## Лицензия

MIT.
