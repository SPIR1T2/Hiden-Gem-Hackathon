
import pandas as pd
import numpy as np


# ==================================================
# 1. ОЧИСТКА АНОМАЛИЙ
# ==================================================

def clean_anomalies(df):
    df = df.copy()

    anomaly_rules = {
        "Год выпуска": (1990, 2026, False),
        "Размер команды": (0, 5000, True),
        "Цена в долларах": (0, 500, False),
        "Количество поддерживаемых языков": (0, 200, True),
        "Размер игры (ГБ)": (0, 1000, True),
        "Добавления в список желаемого (тыс.)": (0, 5000, False),
        "Просмотры трейлера (тыс.)": (0, 50000, False)
    }

    for column, (lower, upper, inclusive_lower) in anomaly_rules.items():

        if inclusive_lower:
            invalid = df[column] <= lower
        else:
            invalid = df[column] < lower

        invalid = invalid | (df[column] > upper)

        df.loc[invalid, column] = np.nan

    return df


# ==================================================
# 2. ГЕНЕРАЦИЯ ДОПОЛНИТЕЛЬНЫХ ПРИЗНАКОВ
# ==================================================

def create_features(df):
    df = df.copy()

    df["trailer_conversion"] = (
        df["Добавления в список желаемого (тыс.)"] /
        df["Просмотры трейлера (тыс.)"].replace(0, np.nan)
    )

    df["team_load"] = (
        df["Добавления в список желаемого (тыс.)"] /
        df["Размер команды"].replace(0, np.nan)
    )

    missing_columns = {
        "Жанр": "missing_genre",
        "Размер команды": "missing_team",
        "Цена в долларах": "missing_price",
        "Поддержка контроллеров": "missing_controller",
        "Количество поддерживаемых языков": "missing_languages",
        "Размер игры (ГБ)": "missing_game_size",
        "Добавления в список желаемого (тыс.)": "missing_wishlist",
        "Просмотры трейлера (тыс.)": "missing_trailer"
    }

    for column, feature in missing_columns.items():
        df[feature] = df[column].isna().astype(int)

    return df


# ==================================================
# 3. ПОЛНАЯ ПОДГОТОВКА ПРИЗНАКОВ
# ==================================================

def prepare_features(df):
    df = clean_anomalies(df)

    df["Есть бюджет"] = (
        df["Бюджет издателя (тыс.)"].notna().astype(int)
    )

    columns_to_drop = [
        "id",
        "Название игры",
        "Платформа",
        "Цена в евро",
        "Цена в фунтах",
        "target"
    ]

    df = df.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    df = create_features(df)

    categorical_columns = [
        "Жанр",
        "Игровой движок"
    ]

    for column in categorical_columns:
        df[column] = (
            df[column]
            .fillna("Неизвестно")
            .astype(str)
        )

    return df
