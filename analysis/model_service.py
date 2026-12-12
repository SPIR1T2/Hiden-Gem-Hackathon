import os
import sys
import joblib
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    QuantileTransformer,
    SplineTransformer,
    PolynomialFeatures,
    StandardScaler,
    OneHotEncoder,
)

from .shap_analysis import FEATURE_TITLES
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

INTEREST_COLS = [
    "Добавления в список желаемого (тыс.)",
    "Просмотры трейлера (тыс.)",
]

CONT_COLS = [
    "Размер команды",
    "Цена в долларах",
    "Количество поддерживаемых языков",
    "Размер игры (ГБ)",
    "Добавления в список желаемого (тыс.)",
    "Просмотры трейлера (тыс.)",
    "Бюджет издателя (тыс.)",
]

BIN_COLS = [
    "Инди-игра",
    "Многопользовательский режим",
    "Ранний доступ",
    "Поддержка контроллеров",
    "Возрастное ограничение",
]

MISS_SRC = [
    "Размер команды",
    "Цена в долларах",
    "Поддержка контроллеров",
    "Количество поддерживаемых языков",
    "Размер игры (ГБ)",
    "Добавления в список желаемого (тыс.)",
    "Просмотры трейлера (тыс.)",
    "Бюджет издателя (тыс.)",
    "Жанр",
]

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

WEIGHTS_V2 = {
    "linear_v2": 0.40,
    "lgbm_et": 0.30,
    "catboost": 0.15,
    "spline_2d": 0.15,
}

LGBM_SEEDS = list(range(1000, 1010))
CATBOOST_SEEDS = list(range(1000, 1005))
ARTIFACT_V2_PATH = os.path.join(MODEL_DIR, "ensemble_v2_bundle.joblib")


def _make_linear_raw_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for col in CONT_COLS:
        values = pd.to_numeric(frame[col], errors="coerce").astype(float)
        out[col] = np.log1p(values.clip(lower=0)).to_numpy()

    wishlist = pd.to_numeric(frame[INTEREST_COLS[0]], errors="coerce").clip(lower=0)
    trailer = pd.to_numeric(frame[INTEREST_COLS[1]], errors="coerce").clip(lower=0)
    trailer = trailer.replace(0, np.nan)
    conversion = (wishlist / trailer).replace([np.inf, -np.inf], np.nan)
    out["log_conv"] = np.log1p(conversion).to_numpy(dtype=float)

    for col in BIN_COLS:
        out["bin_" + col] = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
    for col in MISS_SRC:
        out["miss_" + col] = frame[col].isna().to_numpy(dtype=float)

    return pd.DataFrame(out)


def _make_dense_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _fit_and_save_v2_bundle() -> dict:
    x_train_path = os.path.join(MODEL_DIR, "X_train.csv")
    y_train_path = os.path.join(MODEL_DIR, "y_train.csv")
    if not (os.path.isfile(x_train_path) and os.path.isfile(y_train_path)):
        raise FileNotFoundError(
            "Для обучения ансамбля v2 скопируйте X_train.csv и y_train.csv в папку ML."
        )

    X_train = pd.read_csv(x_train_path)[FEATURE_COLUMNS]
    y_train = pd.read_csv(y_train_path)["target"].to_numpy()

    # 1. Rank-gauss Logistic Regression (40%)
    M_train = _make_linear_raw_matrix(X_train)
    rank_cols = [c for c in M_train.columns if not c.startswith(("bin_", "miss_"))]
    base_cols = [c for c in M_train.columns if c.startswith(("bin_", "miss_"))]

    transformers = {}
    medians = {}
    train_parts = []
    for col in rank_cols:
        a = M_train[col].to_numpy(dtype=float)
        finite = a[np.isfinite(a)]
        med = float(np.median(finite)) if finite.size else 0.0
        medians[col] = med
        a = np.where(np.isfinite(a), a, med)
        qt = QuantileTransformer(
            n_quantiles=min(1000, len(a)),
            output_distribution="normal",
            subsample=1000000,
            random_state=0,
        )
        train_parts.append(qt.fit_transform(a.reshape(-1, 1)).ravel())
        transformers[col] = qt

    train_parts.append(M_train[base_cols].to_numpy(dtype=float))
    A = np.nan_to_num(np.column_stack(train_parts), nan=0.0, posinf=0.0, neginf=0.0)
    linear_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.1))
    linear_model.fit(A, y_train)

    # 2. LightGBM Extra Trees (10 seeds, 30%)
    X_lgbm = X_train.copy()
    category_levels = {}
    for col in CAT_FEATURES:
        vals = X_lgbm[col].fillna("Неизвестно").astype(str)
        levels = sorted(vals.unique().tolist())
        category_levels[col] = levels
        X_lgbm[col] = pd.Categorical(vals, categories=levels)

    lgbm_models = []
    for seed in LGBM_SEEDS:
        m = LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=20,
            extra_trees=True,
            random_state=seed,
            verbosity=-1,
            n_jobs=2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X_lgbm, y_train)
        lgbm_models.append(m)

    # 3. CatBoost (5 seeds, 15%)
    X_cb = X_train.copy()
    for col in CAT_FEATURES:
        X_cb[col] = X_cb[col].fillna("Неизвестно").astype(str)

    cb_models = []
    for seed in CATBOOST_SEEDS:
        m = CatBoostClassifier(
            iterations=175,
            learning_rate=0.05,
            depth=6,
            loss_function="Logloss",
            random_seed=seed,
            verbose=False,
            thread_count=2,
        )
        m.fit(X_cb, y_train, cat_features=CAT_FEATURES, verbose=False)
        cb_models.append(m)

    # 4. Spline 2D Logistic Regression (15%)
    int_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("qt", QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=1000000, random_state=0)),
        ("spline", SplineTransformer(n_knots=8, degree=3, include_bias=False)),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ])
    add_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("qt", QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=1000000, random_state=0)),
        ("spline", SplineTransformer(n_knots=4, degree=3, include_bias=False)),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Неизвестно")),
        ("onehot", _make_dense_onehot_encoder()),
    ])
    other_numeric = [c for c in FEATURE_COLUMNS if c not in CAT_FEATURES + INTEREST_COLS]
    spline_transformer = ColumnTransformer([
        ("interest_2d", int_pipe, INTEREST_COLS),
        ("additive_numeric", add_pipe, other_numeric),
        ("additive_interest", add_pipe, INTEREST_COLS),
        ("categorical", cat_pipe, CAT_FEATURES),
    ], sparse_threshold=0.0)

    spline_model = Pipeline([
        ("features", spline_transformer),
        ("logistic", LogisticRegression(C=1.0, max_iter=5000)),
    ])
    spline_model.fit(X_train, y_train)

    bundle = {
        "version": "v2",
        "linear_model": linear_model,
        "linear_rank_cols": rank_cols,
        "linear_base_cols": base_cols,
        "linear_transformers": transformers,
        "linear_medians": medians,
        "lgbm_models": lgbm_models,
        "category_levels": category_levels,
        "cb_models": cb_models,
        "spline_model": spline_model,
    }
    try:
        joblib.dump(bundle, ARTIFACT_V2_PATH, compress=3)
    except OSError:
        pass
    return bundle


def _load_bundle() -> dict:
    if os.path.isfile(ARTIFACT_V2_PATH):
        bundle = joblib.load(ARTIFACT_V2_PATH)
        if isinstance(bundle, dict) and bundle.get("version") == "v2":
            return bundle
    return _fit_and_save_v2_bundle()


_BUNDLE_V2 = _load_bundle()


def _normalize_game_dict(game: dict) -> dict:
    normalized = {}
    for k, v in game.items():
        raw_key = SHORT_TO_RAW.get(k, k)
        normalized[raw_key] = v
    return {col: normalized.get(col, np.nan) for col in RAW_COLUMNS}


def _prepare_matrices(game: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    norm_game = _normalize_game_dict(game)
    df_raw = pd.DataFrame([norm_game])
    X = prepare_features(df_raw)[FEATURE_COLUMNS]

    X_cb = X.copy()
    X_lgbm = X.copy()
    levels = _BUNDLE_V2["category_levels"]
    for col in CAT_FEATURES:
        X_cb[col] = X_cb[col].fillna("Неизвестно").astype(str)
        X_lgbm[col] = pd.Categorical(
            X_lgbm[col].fillna("Неизвестно").astype(str),
            categories=levels[col],
        )
    return norm_game, X, X_cb, X_lgbm


def _predict_components(X: pd.DataFrame, X_cb: pd.DataFrame, X_lgbm: pd.DataFrame) -> dict:
    # 1. Linear v2
    M = _make_linear_raw_matrix(X)
    parts = []
    for col in _BUNDLE_V2["linear_rank_cols"]:
        arr = M[col].to_numpy(dtype=float)
        arr = np.where(np.isfinite(arr), arr, _BUNDLE_V2["linear_medians"][col])
        parts.append(_BUNDLE_V2["linear_transformers"][col].transform(arr.reshape(-1, 1)).ravel())
    parts.append(M[_BUNDLE_V2["linear_base_cols"]].to_numpy(dtype=float))
    mat = np.nan_to_num(np.column_stack(parts), nan=0.0, posinf=0.0, neginf=0.0)
    p_linear = float(_BUNDLE_V2["linear_model"].predict_proba(mat)[0, 1])

    # 2. LightGBM Extra Trees (mean over 10 seeds)
    p_lgbm = float(np.mean([
        m.predict_proba(X_lgbm)[0, 1] for m in _BUNDLE_V2["lgbm_models"]
    ]))

    # 3. CatBoost (mean over 5 seeds)
    p_cb = float(np.mean([
        m.predict_proba(X_cb)[0, 1] for m in _BUNDLE_V2["cb_models"]
    ]))

    # 4. Spline 2D Logistic Regression
    p_spline = float(_BUNDLE_V2["spline_model"].predict_proba(X)[0, 1])

    p_ensemble = float(
        WEIGHTS_V2["linear_v2"] * p_linear
        + WEIGHTS_V2["lgbm_et"] * p_lgbm
        + WEIGHTS_V2["catboost"] * p_cb
        + WEIGHTS_V2["spline_2d"] * p_spline
    )
    return {
        "linear_v2": p_linear,
        "lgbm_et": p_lgbm,
        "catboost": p_cb,
        "spline_2d": p_spline,
        "ensemble": p_ensemble,
    }


def _compute_v2_tree_shap(X_cb: pd.DataFrame, X_lgbm: pd.DataFrame) -> tuple[float, list[dict], list[dict]]:
    """Взвешенный SHAP по ансамблю CatBoost (5 сидов) и LightGBM Extra Trees (10 сидов)."""
    pool_cb = Pool(X_cb, cat_features=CAT_FEATURES)
    cb_shaps = []
    cb_bases = []
    for m in _BUNDLE_V2["cb_models"]:
        raw = m.get_feature_importance(pool_cb, type="ShapValues")[0]
        cb_shaps.append(raw[:-1])
        cb_bases.append(float(raw[-1]))
    shap_cb = np.mean(cb_shaps, axis=0)
    base_cb = float(np.mean(cb_bases))

    lgbm_shaps = []
    lgbm_bases = []
    for m in _BUNDLE_V2["lgbm_models"]:
        raw = m.booster_.predict(X_lgbm, pred_contrib=True)[0]
        lgbm_shaps.append(raw[:-1])
        lgbm_bases.append(float(raw[-1]))
    shap_lgbm = np.mean(lgbm_shaps, axis=0)
    base_lgbm = float(np.mean(lgbm_bases))

    w_sum = WEIGHTS_V2["catboost"] + WEIGHTS_V2["lgbm_et"]
    w_cb = WEIGHTS_V2["catboost"] / w_sum
    w_lgbm = WEIGHTS_V2["lgbm_et"] / w_sum

    base_value = w_cb * base_cb + w_lgbm * base_lgbm
    shap_blend = w_cb * shap_cb + w_lgbm * shap_lgbm

    positive_factors = []
    negative_factors = []
    for col, val, shap_val in zip(FEATURE_COLUMNS, X_cb.iloc[0], shap_blend):
        if col.startswith("missing_"):
            continue
        s_val = float(shap_val)
        if abs(s_val) < 1e-4:
            continue
        item = {
            "feature": col,
            "title": FEATURE_TITLES.get(col, col),
            "value": None if (isinstance(val, float) and np.isnan(val)) else val,
            "shap_value": round(s_val, 4),
        }
        if s_val > 0:
            positive_factors.append(item)
        else:
            negative_factors.append(item)

    positive_factors.sort(key=lambda x: x["shap_value"], reverse=True)
    negative_factors.sort(key=lambda x: x["shap_value"])
    return round(base_value, 4), positive_factors[:5], negative_factors[:5]


def predict_game(game: dict) -> float:
    _, X, X_cb, X_lgbm = _prepare_matrices(game)
    return _predict_components(X, X_cb, X_lgbm)["ensemble"]


def predict_games_batch(df_raw: pd.DataFrame) -> np.ndarray:
    """Векторизованный пакетный расчёт для CSV-таблиц."""
    if df_raw is None or len(df_raw) == 0:
        return np.array([], dtype=float)

    df_norm = df_raw.copy()
    for short_k, raw_k in SHORT_TO_RAW.items():
        if short_k in df_norm.columns and raw_k not in df_norm.columns:
            df_norm[raw_k] = df_norm[short_k]
    for col in RAW_COLUMNS:
        if col not in df_norm.columns:
            df_norm[col] = np.nan

    X = prepare_features(df_norm[RAW_COLUMNS])[FEATURE_COLUMNS]

    X_cb = X.copy()
    X_lgbm = X.copy()
    levels = _BUNDLE_V2["category_levels"]
    for col in CAT_FEATURES:
        X_cb[col] = X_cb[col].fillna("Неизвестно").astype(str)
        X_lgbm[col] = pd.Categorical(
            X_lgbm[col].fillna("Неизвестно").astype(str),
            categories=levels[col],
        )

    M = _make_linear_raw_matrix(X)
    parts = []
    for col in _BUNDLE_V2["linear_rank_cols"]:
        arr = M[col].to_numpy(dtype=float)
        arr = np.where(np.isfinite(arr), arr, _BUNDLE_V2["linear_medians"][col])
        parts.append(_BUNDLE_V2["linear_transformers"][col].transform(arr.reshape(-1, 1)).ravel())
    parts.append(M[_BUNDLE_V2["linear_base_cols"]].to_numpy(dtype=float))
    mat = np.nan_to_num(np.column_stack(parts), nan=0.0, posinf=0.0, neginf=0.0)
    p_linear = _BUNDLE_V2["linear_model"].predict_proba(mat)[:, 1]

    p_lgbm = np.mean([m.predict_proba(X_lgbm)[:, 1] for m in _BUNDLE_V2["lgbm_models"]], axis=0)
    p_cb = np.mean([m.predict_proba(X_cb)[:, 1] for m in _BUNDLE_V2["cb_models"]], axis=0)
    p_spline = _BUNDLE_V2["spline_model"].predict_proba(X)[:, 1]

    return (
        WEIGHTS_V2["linear_v2"] * p_linear
        + WEIGHTS_V2["lgbm_et"] * p_lgbm
        + WEIGHTS_V2["catboost"] * p_cb
        + WEIGHTS_V2["spline_2d"] * p_spline
    )


def predict_and_explain(game: dict) -> dict:
    norm_game, X, X_cb, X_lgbm = _prepare_matrices(game)
    probs = _predict_components(X, X_cb, X_lgbm)
    prob_ensemble = probs["ensemble"]

    base_value, top_positive, top_negative = _compute_v2_tree_shap(X_cb, X_lgbm)
    recommendations = build_recommendations(norm_game, top_negative)

    return {
        "prediction": round(prob_ensemble, 4),
        "base_value": base_value,
        "shap_available": True,
        "top_positive": top_positive,
        "top_negative": top_negative,
        "recommendations": recommendations,
        "model_probabilities": {
            "linear_v2": round(probs["linear_v2"], 4),
            "lgbm_et": round(probs["lgbm_et"], 4),
            "catboost": round(probs["catboost"], 4),
            "spline_2d": round(probs["spline_2d"], 4),
            "lightgbm": round(probs["lgbm_et"], 4),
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
