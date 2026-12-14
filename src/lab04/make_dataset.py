
"""Генерация синтетических игровых сессий для анализа поведения и оттока."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "data" / "events.csv"

OBSERVATION_DAYS = 21
TOTAL_DAYS = 30

ARCHETYPES = {
    "aggressive": {
        "kills": 8,
        "deaths": 4,
        "explored": 0.3,
        "chats": 1,
        "sessions": 12,
        "churn_probability": 0.35,
    },
    "explorer": {
        "kills": 2,
        "deaths": 2,
        "explored": 0.9,
        "chats": 2,
        "sessions": 9,
        "churn_probability": 0.20,
    },
    "social": {
        "kills": 3,
        "deaths": 3,
        "explored": 0.5,
        "chats": 10,
        "sessions": 15,
        "churn_probability": 0.20,
    },
}


def _make_session(
    rng: np.random.Generator,
    player_id: str,
    session_number: int,
    day: int,
    archetype: str,
) -> dict:
    """Создаёт одну игровую сессию."""
    profile = ARCHETYPES[archetype]

    return {
        "player_id": player_id,
        "session_id": f"{player_id}_s{session_number}",
        "day": day,
        "kills": int(rng.poisson(profile["kills"])),
        "deaths": int(rng.poisson(profile["deaths"])),
        "explored": float(
            np.clip(rng.normal(profile["explored"], 0.1), 0, 1)
        ),
        "chats": int(rng.poisson(profile["chats"])),
        "length_s": float(rng.gamma(3, 200)),
        "archetype": archetype,
    }


def make(n_players: int = 1200, seed: int = 42) -> pd.DataFrame:
    """
    Создаёт 30-дневный набор игровых сессий.

    Дни 0–20: период наблюдения для расчёта признаков.
    Дни 21–29: период определения оттока.

    Игрок считается ушедшим, если в период 21–29
    у него не зарегистрировано ни одной сессии.
    """
    if n_players <= 0:
        raise ValueError("Количество игроков должно быть положительным.")

    rng = np.random.default_rng(seed)
    all_rows = []

    for pid in range(n_players):
        player_id = f"p{pid}"
        archetype = str(rng.choice(list(ARCHETYPES)))
        profile = ARCHETYPES[archetype]

        # Скрытая склонность к прекращению активности.
        dropout_tendency = (
            rng.random() < profile["churn_probability"]
        )

        # Индивидуальная интенсивность игровой активности.
        engagement = rng.lognormal(mean=-0.045, sigma=0.3)

        player_rows = []
        session_number = 0

        for day in range(TOTAL_DAYS):
            if day >= OBSERVATION_DAYS and dropout_tendency:
                continue

            daily_rate = (
                profile["sessions"] / TOTAL_DAYS * engagement
            )

            # У игроков со склонностью к оттоку активность
            # ниже уже в период наблюдения.
            if day < OBSERVATION_DAYS and dropout_tendency:
                daily_rate *= 0.58

            sessions_today = int(rng.poisson(daily_rate))

            for _ in range(sessions_today):
                player_rows.append(
                    _make_session(
                        rng,
                        player_id,
                        session_number,
                        day,
                        archetype,
                    )
                )
                session_number += 1

        # Гарантируем наличие истории наблюдений у каждого игрока.
        has_observation = any(
            row["day"] < OBSERVATION_DAYS for row in player_rows
        )

        if not has_observation:
            fallback_day = int(rng.integers(0, OBSERVATION_DAYS))
            player_rows.append(
                _make_session(
                    rng,
                    player_id,
                    session_number,
                    fallback_day,
                    archetype,
                )
            )

        # Целевая переменная определяется только по будущему периоду.
        future_sessions = sum(
            row["day"] >= OBSERVATION_DAYS for row in player_rows
        )
        churned = int(future_sessions == 0)

        for row in player_rows:
            row["churned"] = churned

        all_rows.extend(player_rows)

    return pd.DataFrame(all_rows)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)

    df = make()
    df.to_csv(OUT, index=False)

    print(
        f"{len(df)} игровых сессий, "
        f"{df['player_id'].nunique()} игроков → {OUT}"
    )
