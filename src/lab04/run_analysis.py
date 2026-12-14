
"""Полный воспроизводимый анализ игровых стилей и оттока игроков."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from lab04.features import player_features
from lab04.models import cluster, compare_churn_models

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "events.csv"
RESULTS = ROOT / "results"


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка данных и построение признаков.
    df = pd.read_csv(DATA_PATH)
    features = player_features(df)

    target = (
        df.groupby("player_id")["churned"]
        .first()
        .reindex(features.index)
    )

    archetypes = (
        df.groupby("player_id")["archetype"]
        .first()
        .reindex(features.index)
    )

    features.to_csv(RESULTS / "player_features.csv")

    # 2. Кластеризация.
    best_k, scores, labels = cluster(features)

    cluster_labels = pd.Series(
        labels,
        index=features.index,
        name="cluster",
    )

    ari = adjusted_rand_score(archetypes, labels)

    assignments = pd.DataFrame({
        "player_id": features.index,
        "cluster": labels,
        "archetype": archetypes.to_numpy(),
    })

    assignments.to_csv(
        RESULTS / "cluster_assignments.csv",
        index=False,
    )

    profiles = features.assign(cluster=labels).groupby("cluster").mean()
    profiles.to_csv(RESULTS / "cluster_profiles.csv")

    composition = pd.crosstab(
        cluster_labels,
        archetypes,
        normalize="index",
    )

    composition.to_csv(RESULTS / "cluster_archetype_composition.csv")

    cluster_metrics = pd.DataFrame([{
        "best_k": best_k,
        "silhouette_score": scores[best_k],
        "adjusted_rand_index": ari,
    }])

    cluster_metrics.to_csv(
        RESULTS / "cluster_metrics.csv",
        index=False,
    )

    # 3. PCA-визуализация кластеров.
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(scaled_features)

    pca_data = pd.DataFrame({
        "player_id": features.index,
        "PC1": coordinates[:, 0],
        "PC2": coordinates[:, 1],
        "cluster": labels,
    })

    pca_data.to_csv(RESULTS / "cluster_pca_coordinates.csv", index=False)

    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        c=labels,
        cmap="viridis",
        s=18,
        alpha=0.7,
    )
    plt.colorbar(scatter, label="Кластер")
    plt.xlabel("Главная компонента 1")
    plt.ylabel("Главная компонента 2")
    plt.title(f"Кластеризация игроков: K-Means, k={best_k}")
    plt.tight_layout()
    plt.savefig(RESULTS / "cluster_pca.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        list(scores.keys()),
        list(scores.values()),
        marker="o",
    )
    plt.xticks(list(scores.keys()))
    plt.xlabel("Количество кластеров")
    plt.ylabel("Silhouette Score")
    plt.title("Подбор количества кластеров")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "silhouette_scores.png", dpi=160)
    plt.close()

    # 4. Обучение моделей без утечки.
    models, metrics, importance = compare_churn_models(
        features,
        target,
    )

    metrics.to_csv(RESULTS / "churn_model_metrics.csv", index=False)
    importance.to_csv(RESULTS / "feature_importance.csv", index=False)

    # 5. Важность признаков Random Forest.
    top_features = (
        importance.head(15)
        .sort_values("importance", ascending=True)
    )

    plt.figure(figsize=(9, 7))
    plt.barh(
        top_features["feature"],
        top_features["importance"],
    )
    plt.xlabel("Важность")
    plt.ylabel("Признак")
    plt.title("Важность признаков Random Forest")
    plt.tight_layout()
    plt.savefig(RESULTS / "feature_importance.png", dpi=160)
    plt.close()

    # 6. Демонстрация утечки будущих данных.
    future_sessions = (
        df[df["day"] >= 21]
        .groupby("player_id")["session_id"]
        .nunique()
        .reindex(features.index, fill_value=0)
    )

    features_with_leak = features.copy()
    features_with_leak["future_sessions_leak"] = future_sessions

    _, leak_metrics, _ = compare_churn_models(
        features_with_leak,
        target,
    )

    clean_metrics = metrics[["model", "roc_auc"]].copy()
    clean_metrics["experiment"] = "Без утечки"

    leaked_metrics = leak_metrics[["model", "roc_auc"]].copy()
    leaked_metrics["experiment"] = "С утечкой"

    leakage = pd.concat(
        [clean_metrics, leaked_metrics],
        ignore_index=True,
    )

    leakage = leakage[["experiment", "model", "roc_auc"]]
    leakage.to_csv(RESULTS / "leakage_comparison.csv", index=False)

    # 7. Сравнение ROC-AUC.
    pivot = leakage.pivot(
        index="model",
        columns="experiment",
        values="roc_auc",
    )

    pivot.plot(kind="bar", figsize=(9, 5))
    plt.ylabel("ROC-AUC")
    plt.title("Сравнение моделей и влияния утечки")
    plt.xticks(rotation=0)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(RESULTS / "churn_model_comparison.png", dpi=160)
    plt.close()

    # 8. Итоговый вывод.
    print("=== ИГРОВАЯ АНАЛИТИКА ===")
    print(f"Игроков: {len(features)}")
    print(f"Сессий: {len(df)}")
    print(f"Признаков: {features.shape[1]}")

    print("\n=== КЛАСТЕРИЗАЦИЯ ===")
    print(f"Оптимальное число кластеров: {best_k}")
    print(f"Silhouette Score: {scores[best_k]:.4f}")
    print(f"ARI: {ari:.4f}")
    print("\nСостав кластеров:")
    print(composition.round(3).to_string())

    print("\n=== CHURN-МОДЕЛИ ===")
    print(metrics.round(4).to_string(index=False))

    print("\n=== УТЕЧКА ДАННЫХ ===")
    print(leakage.round(4).to_string(index=False))

    print("\n=== ВАЖНЫЕ ПРИЗНАКИ ===")
    print(importance.head(10).round(4).to_string(index=False))

    print("\nРезультаты сохранены в:", RESULTS)


if __name__ == "__main__":
    main()
