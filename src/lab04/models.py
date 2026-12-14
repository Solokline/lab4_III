
"""Модели кластеризации игроков и прогнозирования оттока."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cluster(X, k_range=range(2, 8), seed=42):
    """Подбирает количество кластеров по Silhouette Score."""
    if X.empty or len(X) < 3:
        raise ValueError("Для кластеризации требуется не менее трёх объектов.")

    if X.isna().any().any():
        raise ValueError("Матрица признаков содержит пропущенные значения.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    scores = {}

    for k in k_range:
        if k >= len(X):
            continue

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=seed,
        )

        labels = model.fit_predict(X_scaled)
        scores[k] = silhouette_score(X_scaled, labels)

    if not scores:
        raise ValueError("Не удалось подобрать количество кластеров.")

    best_k = max(scores, key=scores.get)

    best_model = KMeans(
        n_clusters=best_k,
        n_init=10,
        random_state=seed,
    )

    labels = best_model.fit_predict(X_scaled)

    return best_k, scores, labels


def _precision_at_top_fraction(y_true, probabilities, fraction=0.2):
    """Доля ушедших игроков среди игроков с наибольшим риском оттока."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction должна находиться в диапазоне (0, 1].")

    count = max(1, int(np.ceil(len(y_true) * fraction)))
    top_indices = np.argsort(probabilities)[::-1][:count]

    return float(np.mean(y_true.iloc[top_indices].to_numpy()))


def compare_churn_models(X, y, seed=42):
    """
    Обучает Logistic Regression и Random Forest.

    Возвращает обученные модели, таблицу метрик
    и важность признаков Random Forest.
    """
    if not X.index.is_unique or not y.index.is_unique:
        raise ValueError("Индексы игроков должны быть уникальными.")

    y = y.reindex(X.index)

    valid = y.notna()
    X = X.loc[valid].copy()
    y = y.loc[valid].astype(int)

    if X.empty or y.nunique() != 2:
        raise ValueError("Для обучения необходимы оба класса churn.")

    if X.isna().any().any():
        raise ValueError("Матрица признаков содержит пропущенные значения.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Матрица признаков содержит бесконечные значения.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Целевая переменная должна содержать значения 0 и 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=seed,
        stratify=y,
    )

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=3000,
                random_state=seed,
            ),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        ),
    }

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        results.append({
            "model": name,
            "roc_auc": roc_auc_score(y_test, probabilities),
            "precision_at_top20": _precision_at_top_fraction(
                y_test,
                probabilities,
                0.2,
            ),
            "baseline_precision": float(y_test.mean()),
        })

    random_forest = models["Random Forest"]

    importance = (
        pd.DataFrame({
            "feature": X.columns,
            "importance": random_forest.feature_importances_,
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return models, pd.DataFrame(results), importance


def churn_model(X, y, seed=42):
    """Совместимость с исходным интерфейсом проекта."""
    models, metrics, _ = compare_churn_models(X, y, seed)

    auc = metrics.loc[
        metrics["model"] == "Random Forest",
        "roc_auc",
    ].iloc[0]

    return models["Random Forest"], float(auc)
