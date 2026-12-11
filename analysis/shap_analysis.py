import numpy as np
from catboost import Pool

FEATURE_TITLES = {
    "Жанр": "Жанр",
    "Год выпуска": "Год выпуска",
    "Инди-игра": "Статус инди-игры",
    "Размер команды": "Размер команды",
    "Цена в долларах": "Цена игры ($)",
    "Многопользовательский режим": "Мультиплеер",
    "Ранний доступ": "Ранний доступ",
    "Поддержка контроллеров": "Поддержка контроллеров",
    "Количество поддерживаемых языков": "Локализация (языки)",
    "Размер игры (ГБ)": "Размер игры (ГБ)",
    "Добавления в список желаемого (тыс.)": "Вишлисты, тыс.",
    "Просмотры трейлера (тыс.)": "Просмотры трейлера, тыс.",
    "Игровой движок": "Игровой движок",
    "Возрастное ограничение": "Возрастной рейтинг",
    "Бюджет издателя (тыс.)": "Бюджет издателя, тыс. $",
    "Есть бюджет": "Наличие издателя",
    "trailer_conversion": "Конверсия трейлера",
    "team_load": "Вишлисты на 1 разработчика",
}


def compute_ensemble_shap(
    model_cb,
    booster_lgbm,
    X_cb,
    X_lgbm,
    cat_features: list[str],
    feature_columns: list[str],
    weight_cb: float = 0.4,
    weight_lgbm: float = 0.6,
) -> tuple[float, list[dict], list[dict]]:
    pool_cb = Pool(X_cb, cat_features=cat_features)
    raw_cb = model_cb.get_feature_importance(pool_cb, type="ShapValues")[0]
    shap_cb, base_cb = raw_cb[:-1], float(raw_cb[-1])

    raw_lgbm = booster_lgbm.predict(X_lgbm, pred_contrib=True)[0]
    shap_lgbm, base_lgbm = raw_lgbm[:-1], float(raw_lgbm[-1])

    base_value = weight_cb * base_cb + weight_lgbm * base_lgbm
    shap_blend = weight_cb * shap_cb + weight_lgbm * shap_lgbm

    positive_factors = []
    negative_factors = []

    for col, val, shap_val in zip(feature_columns, X_cb.iloc[0], shap_blend):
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