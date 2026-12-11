import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier

from .shap_analysis import compute_ensemble_shap
from .recommendations import build_recommendations

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(ROOT_DIR, "ML"))

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from features import prepare_features  # noqa: E402

SHORT_TO_RAW = {
    "genre": "Жанр",
    "year": "Год выпуска",
    "indie": "Инди-игра",
    "team": "Размер команды",
    "price": "Цена в долларах",
    "multi": "Многопользовательский режим",
    "early_access": "Ранний доступ",
    "controller": "Поддержка контроллеров",
    "langs": "Количество поддерживаемых языков",
    "size_gb": "Размер игры (ГБ)",
    "wishlists": "Добавления в список желаемого (тыс.)",
    "views": "Просмотры трейлера (тыс.)",
    "platform": "Платформа",
    "engine": "Игровой движок",
    "age": "Возрастное ограничение",
    "budget": "Бюджет издателя (тыс.)",
}

RAW_COLUMNS = list(SHORT_TO_RAW.values())

CAT_FEATURES = ["Жанр", "Игровой движок"]

LGBM_CATEGORIES = {
    "Жанр": [
        "Action", "Strategy", "Horror", "Adventure", "RPG", "Shooter",
        "Puzzle", "Racing", "Survival", "Sports", "Неизвестно",
        "Simulation", "Platformer"
    ],
    "Игровой движок": [
        "Unity", "Custom engine", "Unreal Engine", "Godot", "Other", "GameMaker"
    ],
}

FEATURE_COLUMNS = [
    "Жанр", "Год выпуска", "Инди-игра", "Размер команды", "Цена в долларах",
    "Многопользовательский режим", "Ранний доступ", "Поддержка контроллеров",
    "Количество поддерживаемых языков", "Размер игры (ГБ)",
    "Добавления в список желаемого (тыс.)", "Просмотры трейлера (тыс.)",
    "Игровой движок", "Возрастное ограничение", "Бюджет издателя (тыс.)",
    "Есть бюджет", "trailer_conversion", "team_load",
    "missing_genre", "missing_team", "missing_price", "missing_controller",
    "missing_languages", "missing_game_size", "missing_wishlist", "missing_trailer"
]

WEIGHT_CB = 0.4
WEIGHT_LGBM = 0.6

_model_cb = CatBoostClassifier(thread_count=1)
_model_cb.load_model(os.path.join(MODEL_DIR, "catboost_model.cbm"))

_booster_lgbm = lgb.Booster(model_file=os.path.join(MODEL_DIR, "lightgbm_model.txt"))


def _normalize_game_dict(game: dict) -> dict:
    normalized = {}
    for k, v in game.items():
        raw_key = SHORT_TO_RAW.get(k, k)
        normalized[raw_key] = v
    return {col: normalized.get(col, np.nan) for col in RAW_COLUMNS}


def _prepare_matrices(game: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    norm_game = _normalize_game_dict(game)
    df_raw = pd.DataFrame([norm_game])
    X = prepare_features(df_raw)[FEATURE_COLUMNS]

    X_cb = X.copy()
    X_lgbm = X.copy()
    for col in CAT_FEATURES:
        X_cb[col] = X_cb[col].fillna("Неизвестно").astype(str)
        X_lgbm[col] = pd.Categorical(
            X_lgbm[col].fillna("Неизвестно"),
            categories=LGBM_CATEGORIES[col],
        )
    return norm_game, X_cb, X_lgbm


def predict_game(game: dict) -> float:
    _, X_cb, X_lgbm = _prepare_matrices(game)
    prob_cb = float(_model_cb.predict_proba(X_cb)[0, 1])
    prob_lgbm = float(_booster_lgbm.predict(X_lgbm)[0])
    return float(WEIGHT_CB * prob_cb + WEIGHT_LGBM * prob_lgbm)


def predict_and_explain(game: dict) -> dict:
    norm_game, X_cb, X_lgbm = _prepare_matrices(game)

    prob_cb = float(_model_cb.predict_proba(X_cb)[0, 1])
    prob_lgbm = float(_booster_lgbm.predict(X_lgbm)[0])
    prob_ensemble = float(WEIGHT_CB * prob_cb + WEIGHT_LGBM * prob_lgbm)

    base_value, top_positive, top_negative = compute_ensemble_shap(
        model_cb=_model_cb,
        booster_lgbm=_booster_lgbm,
        X_cb=X_cb,
        X_lgbm=X_lgbm,
        cat_features=CAT_FEATURES,
        feature_columns=FEATURE_COLUMNS,
        weight_cb=WEIGHT_CB,
        weight_lgbm=WEIGHT_LGBM,
    )

    recommendations = build_recommendations(norm_game, top_negative)

    return {
        "prediction": round(prob_ensemble, 4),
        "base_value": base_value,
        "shap_available": True,
        "top_positive": top_positive,
        "top_negative": top_negative,
        "recommendations": recommendations,
        "model_probabilities": {
            "catboost": round(prob_cb, 4),
            "lightgbm": round(prob_lgbm, 4),
            "ensemble": round(prob_ensemble, 4),
        },
        "shap_space": "raw",
    }


def what_if(game: dict, changes: dict) -> dict:
    base_prob = predict_game(game)
    modified = game.copy()
    for k, v in changes.items():
        raw_key = SHORT_TO_RAW.get(k, k)
        modified[raw_key] = v
    new_prob = predict_game(modified)
    return {
        "base_prediction": round(base_prob, 4),
        "new_prediction": round(new_prob, 4),
        "delta": round(new_prob - base_prob, 4),
    }