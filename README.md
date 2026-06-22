# RecSys on MovieLens-1M

End-to-end рекомендательная система на открытом датасете **MovieLens-1M**: сравнение трёх классов алгоритмов (popularity baseline, ALS, BPR) в одной рамке с time-based split и кастомными ranking-метриками.

> Pet-проект под позиции Data Scientist / Data Analyst (e-commerce, маркетплейс, fintech).
> Автор: Алёна Фадеева ([@piece-of-infinity](https://github.com/piece-of-infinity))

---

## Задача

Для каждого пользователя предсказать **топ-10 фильмов**, которые он бы оценил высоко. Классическая постановка top-N recommendation на implicit feedback.

## Данные

[MovieLens-1M](https://files.grouplens.org/datasets/movielens/ml-1m.zip) - 1 000 209 оценок, 6 040 пользователей, 3 706 фильмов (1995-2003). Открытый датасет от GroupLens. Скачивается автоматически.

## Pipeline

1. **Загрузка**: автоматическое скачивание ml-1m.zip + распаковка, ре-индексация user_id / item_id в непрерывные.
2. **Time-based split** (80/20 по `timestamp`): train содержит все взаимодействия до квантили q=0.8, test - после. Тест ограничен пользователями, у которых есть хотя бы одно train-взаимодействие. Это ближе к продакшен-сценарию, чем случайный split (нет утечки из будущего).
3. **Модели** обучаются на одной и той же CSR-матрице (6040 × 3706, ~800k nnz):
   - **Popularity baseline**: топ-N самых популярных по числу оценок в train.
   - **ALS** (`implicit.als.AlternatingLeastSquares`, factors=64, regularization=0.1, iterations=20).
   - **BPR** (`implicit.bpr.BayesianPersonalizedRanking`, factors=64, learning_rate=0.05, regularization=0.01, iterations=100).
4. **Метрики**: `Recall@10`, `NDCG@10`, `MAP@10` - реализованы вручную, без библиотечной чёрной коробки, чтобы понимать формулу.
5. **Результаты**: `metrics.csv` + `images/metrics.png`.

## Стек

`Python 3.10` · `pandas` · `numpy` · `scipy` (CSR matrix) · `implicit` (ALS + BPR) · `matplotlib`

## Результаты

Time-based split (q=0.8), train = 800 168 interactions, test = 104 539 interactions. Топ-N выдача с фильтрацией уже просмотренного.

| Модель | Recall@10 | NDCG@10 | MAP@10 | Время обучения |
|---|---:|---:|---:|---:|
| Popularity | 0.0177 | 0.1213 | 0.2086 | 0.04 s |
| **ALS** | **0.0421** | **0.2571** | **0.3739** | 4.03 s |
| BPR | 0.0273 | 0.1508 | 0.2449 | 18.4 s |

![Ranking metrics at k=10](images/metrics.png)

### Наблюдения

- **ALS чисто доминирует** по всем трём метрикам: NDCG@10 в 2.1× выше popularity, MAP@10 в 1.8×, Recall@10 в 2.4×.
- **BPR в этом прогоне отстал от ALS** - неожиданно для классического сравнения, где BPR обычно даёт +5-10% к ALS. В логе обучения видно, что `skipped ≈ 25%` тренировочных шагов: BPR не нашёл достаточно негативных примеров для значимой части позитивных взаимодействий. Это знак, что **дефолтные гиперпараметры субоптимальны для ml-1m**: стоит пробовать больше итераций (200-300), большее `learning_rate` или другую стратегию sampling. Это естественное продолжение проекта.
- **Popularity не разваливается полностью** - NDCG@10 = 0.12 показывает, что популярные фильмы в test-периоде действительно популярны. Но Recall@10 = 1.8% означает, что персональные рекомендации в принципе нужны.
- **Latency vs качество**: ALS обучается за 4 секунды и даёт лучшие метрики - явный winner. BPR в 4.5× медленнее и хуже, popularity - мгновенно но слабо.

### Что показывает этот проект

- Чтение и обработка датасета на 1M+ взаимодействий.
- **Time-based split** (а не случайный) - то, что отличает продакшен-style от учебного.
- Ranking-метрики (Recall@k, NDCG@k, MAP@k) **реализованы руками**, без `evaluation` API: понимаю формулу discounted gain, learn-to-rank precision и т.п.
- Сравнение трёх классов алгоритмов в одной CV-рамке.
- Аналитическое обсуждение результатов, в том числе **неудобной правды про BPR** - честный разбор, а не подгонка под красивые цифры.

## Структура репозитория

```
recsys-movielens/
├── README.md
├── requirements.txt
├── scripts/
│   └── run_benchmark.py        # end-to-end: download → split → 3 модели → метрики → plot
├── data/                       # MovieLens-1M скачивается сюда (gitignored)
├── images/
│   └── metrics.png             # сравнительный bar chart
└── metrics.csv                 # таблица метрик
```

## Quickstart

```bash
git clone https://github.com/piece-of-infinity/recsys-movielens.git
cd recsys-movielens
python3 -m venv .venv && source .venv/bin/activate
pip install pandas numpy scipy implicit matplotlib tabulate
python scripts/run_benchmark.py
```

Время прогона: 25-30 секунд на Mac M-серии, ~1 минута на Intel. MovieLens-1M скачивается автоматически в `data/`.

## Roadmap

- [x] Time-based split + ranking-метрики из коробки
- [x] Popularity baseline
- [x] ALS (`implicit.als`)
- [x] BPR (`implicit.bpr`)
- [ ] Тюнинг BPR (больше итераций, sampling strategy) для честного сравнения с ALS
- [ ] LightFM с фичами по жанрам - гибридная модель
- [ ] Two-Tower (PyTorch) - нейросетевой baseline с in-batch negatives
- [ ] FastAPI-эндпоинт `/recommend?user_id=...` - демонстрационный сервис

## Лицензия

MIT (код). Данные MovieLens - под лицензией GroupLens.
