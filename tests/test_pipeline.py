
import pandas as pd

from lab04.features import player_features
from lab04.make_dataset import make
from lab04.models import churn_model, cluster, compare_churn_models


def test_dataset_has_correct_churn_definition():
    """Отток определяется отсутствием сессий в будущем периоде."""
    df = make(n_players=150, seed=1)

    labels = df.groupby("player_id")["churned"].first()

    future_sessions = (
        df[df["day"] >= 21]
        .groupby("player_id")["session_id"]
        .nunique()
        .reindex(labels.index, fill_value=0)
    )

    assert len(labels) == 150
    assert (labels == (future_sessions == 0).astype(int)).all()


def test_features_use_only_observation_period():
    """Изменение будущих сессий не должно менять признаки."""
    df = make(n_players=150, seed=2)

    original_features = player_features(df)

    modified = df.copy()
    future_mask = modified["day"] >= 21

    modified.loc[future_mask, "kills"] = 999
    modified.loc[future_mask, "deaths"] = 999
    modified.loc[future_mask, "explored"] = 0.99
    modified.loc[future_mask, "chats"] = 999
    modified.loc[future_mask, "length_s"] = 99999

    modified_features = player_features(modified)

    pd.testing.assert_frame_equal(
        original_features,
        modified_features,
    )

    assert original_features.shape[1] >= 10
    assert original_features["last_day"].max() <= 20
    assert "churned" not in original_features.columns
    assert "archetype" not in original_features.columns


def test_clustering_returns_valid_groups():
    """Кластеризация возвращает допустимое число групп."""
    df = make(n_players=150, seed=3)
    features = player_features(df)

    best_k, scores, labels = cluster(
        features,
        k_range=range(2, 6),
    )

    assert 2 <= best_k <= 5
    assert best_k in scores
    assert len(labels) == len(features)
    assert len(set(labels)) == best_k
    assert scores[best_k] > 0


def test_churn_models_return_valid_metrics():
    """Обе модели обучаются и возвращают метрики."""
    df = make(n_players=300, seed=42)
    features = player_features(df)

    target = (
        df.groupby("player_id")["churned"]
        .first()
        .reindex(features.index)
    )

    models, metrics, importance = compare_churn_models(
        features,
        target,
    )

    assert set(models) == {
        "Logistic Regression",
        "Random Forest",
    }

    assert len(metrics) == 2
    assert metrics["roc_auc"].between(0, 1).all()
    assert metrics["precision_at_top20"].between(0, 1).all()

    assert not importance.empty
    assert importance["importance"].ge(0).all()


def test_legacy_churn_model_interface():
    """Сохраняется совместимость со старым интерфейсом."""
    df = make(n_players=150, seed=4)
    features = player_features(df)

    target = (
        df.groupby("player_id")["churned"]
        .first()
        .reindex(features.index)
    )

    model, auc = churn_model(features, target)

    assert model is not None
    assert 0 <= auc <= 1
