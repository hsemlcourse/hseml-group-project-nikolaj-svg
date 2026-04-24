[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/kOqwghv0)
# ML Project — Freelance Orders Response Classification

**Студент:** Nikolaj Zasuhin

## Цель

Цель CP1: построить честный baseline для бинарной классификации заказов и предсказать, стоит ли откликаться на заказ.

- Target: `responded`
- Главная метрика: `f1`
- Дополнительные метрики: `accuracy`, `precision`, `recall`, `roc_auc`

## Данные

Используется датасет заказов с полями:

- текст: `title`, `description`
- категории: `category`, `platform`, `source` при наличии
- target: `responded`

После очистки пайплайн использует только признаки, доступные до принятия решения об отклике.

## Data Leakage

Колонки `client_replied`, `moved_to_crm`, `closed_lost`, `outreach_count` явно исключены из признаков. Они возникают после решения откликаться и поэтому содержат утечку относительно `responded`. Если использовать такие признаки, качество на CP1 будет искусственно завышено и не будет отражать реальную задачу.

## Preprocessing

- удаляются строки без `title` или `description`
- пропуски в тексте заменяются пустой строкой
- `title + description` объединяются в колонку `text`
- категориальные признаки кодируются через `OneHotEncoder(handle_unknown="ignore")`
- текст кодируется через `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)`
- данные делятся на `train/validation/test` со `stratify=y`
- `RANDOM_STATE=42`

## Модели

- `DummyClassifier` как честный baseline
- `LogisticRegression(class_weight="balanced")`
- `RandomForestClassifier(class_weight="balanced")`
- `GradientBoostingClassifier`

Для моделей с `predict_proba` выполняется threshold tuning по validation split: перебираются пороги от `0.1` до `0.9`, затем на test считается качество для лучшего порога.

## Результаты CP1

Актуальная таблица экспериментов сохраняется в `data/processed/cp1_model_metrics.csv`. Лучшая модель определяется по `f1`.

На текущем датасете классы сильно несбалансированы: положительный класс редкий. Поэтому `accuracy` сама по себе недостаточна: модель может иметь высокую accuracy и при этом почти не находить положительные кейсы. CP1 фиксирует baseline и демонстрирует проблему дисбаланса. На CP2 качество нужно улучшать через дополнительные признаки, переразметку, более аккуратный подбор моделей и дальнейшую настройку threshold.

## Артефакты

После запуска `python -m src.train` создаются:

- `models/best_response_model.joblib`
- `models/tfidf_vectorizer.joblib`
- `data/processed/cp1_model_metrics.csv`
- `data/processed/cp1_best_model.txt`
- `data/processed/cp1_confusion_matrix.csv`

## Запуск

```bash
git clone <repo-url>
cd hseml-group-project-nikolaj-svg

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp ../orders_dataset.csv data/raw/orders_dataset.csv

python -m src.train
pytest
```

## Структура

```text
.
├── data
│   ├── processed
│   └── raw
├── models
├── notebooks
│   └── cp1_experiments.ipynb
├── presentation
├── report
├── src
│   ├── preprocessing.py
│   ├── modeling.py
│   └── train.py
├── tests
│   ├── conftest.py
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```
