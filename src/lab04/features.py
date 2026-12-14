
"""Расчёт поведенческих признаков игроков по периоду наблюдения."""

import pandas as pd


def player_features(
    df: pd.DataFrame,
    observation_end_day: int = 20,
) -> pd.DataFrame:
    """
    Рассчитывает признаки игроков только по игровым сессиям
    периода наблюдения (дни 0–observation_end_day).

    Целевые переменные и архетипы не используются.
    """
    required = {
        "player_id",
        "session_id",
        "day",
        "kills",
        "deaths",
        "explored",
        "chats",
        "length_s",
    }

    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"В датасете отсутствуют столбцы: {sorted(missing)}")

    if observation_end_day < 0:
        raise ValueError("Последний день наблюдения не может быть отрицательным.")

    observed = df.loc[df["day"] <= observation_end_day].copy()

    if observed.empty:
        raise ValueError("Нет сессий в заданном периоде наблюдения.")

    grouped = observed.groupby("player_id", sort=True)

    features = pd.DataFrame(index=grouped.size().index)

    # Интенсивность игровой активности.
    features["n_sessions"] = grouped["session_id"].nunique()
    features["active_days"] = grouped["day"].nunique()
    features["sessions_per_active_day"] = (
        features["n_sessions"] / features["active_days"]
    )
    features["sessions_per_observation_day"] = (
        features["n_sessions"] / (observation_end_day + 1)
    )

    # Продолжительность сессий.
    features["avg_len"] = grouped["length_s"].mean()
    features["median_len"] = grouped["length_s"].median()
    features["total_len"] = grouped["length_s"].sum()

    # Боевые действия.
    features["kills_per_session"] = grouped["kills"].mean()
    features["deaths_per_session"] = grouped["deaths"].mean()
    features["total_kills"] = grouped["kills"].sum()
    features["total_deaths"] = grouped["deaths"].sum()
    features["kd_ratio"] = (
        (features["total_kills"] + 1)
        / (features["total_deaths"] + 1)
    )

    # Исследование игрового мира.
    features["explored_mean"] = grouped["explored"].mean()
    features["explored_std"] = grouped["explored"].std().fillna(0)

    # Социальная активность.
    features["chats_per_session"] = grouped["chats"].mean()
    features["total_chats"] = grouped["chats"].sum()

    # Временные характеристики.
    features["first_day"] = grouped["day"].min()
    features["last_day"] = grouped["day"].max()
    features["activity_span_days"] = (
        features["last_day"] - features["first_day"] + 1
    )

    day_gaps = grouped["day"].apply(
        lambda values: (
            values.drop_duplicates()
            .sort_values()
            .diff()
            .dropna()
            .mean()
        )
    )
    features["mean_gap_between_active_days"] = day_gaps.fillna(0)

    return features.astype(float)
