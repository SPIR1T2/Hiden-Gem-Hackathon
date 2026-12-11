import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from analysis.model_service import predict_and_explain, predict_game, what_if

st.set_page_config(page_title="Hiden Gem", page_icon="💎", layout="wide")

# Оптимальный порог класса «ХИТ» по метрике F1 (уточняется у ML-лида)
HIT_THRESHOLD = 0.45
MID_THRESHOLD = HIT_THRESHOLD * 0.65

GENRES = [
    "Action", "RPG", "Strategy", "Adventure", "Horror", "Shooter",
    "Simulation", "Survival", "Platformer", "Puzzle", "Racing", "Sports", "Неизвестно"
]
ENGINES = ["Unreal Engine", "Unity", "Godot", "Custom engine", "GameMaker", "Other"]

PRESETS = {
    "🚀 Хит": {
        "genre": "RPG", "price": 19.99, "team": 25, "multi": True,
        "wishlists": 120.0, "views": 650.0, "year": 2025, "langs": 14,
        "indie": False, "early_access": False, "controller": True,
        "budget": 350.0, "size_gb": 28.0, "platform": "Multiplatform",
        "engine": "Unreal Engine", "age": 16
    },
    "⚖️ Средняк": {
        "genre": "Strategy", "price": 24.99, "team": 12, "multi": True,
        "wishlists": 24.0, "views": 180.0, "year": 2025, "langs": 8,
        "indie": True, "early_access": False, "controller": True,
        "budget": 45.0, "size_gb": 10.0, "platform": "PC",
        "engine": "Unity", "age": 12
    },
    "⚠️ Риск": {
        "genre": "Adventure", "price": 44.99, "team": 3, "multi": False,
        "wishlists": 4.0, "views": 25.0, "year": 2025, "langs": 2,
        "indie": True, "early_access": True, "controller": False,
        "budget": 5.0, "size_gb": 2.0, "platform": "PC",
        "engine": "Godot", "age": 6
    },
}

with st.sidebar:
    st.caption("Быстрые сценарии для демо:")
    b1, b2, b3 = st.columns(3)
    short_names = ["Хит", "Норма", "Риск"]
    for col, short, vals in zip([b1, b2, b3], short_names, PRESETS.values()):
        if col.button(short, use_container_width=True):
            for k, v in vals.items():
                st.session_state[k] = v

    st.header("Параметры игры")
    genre = st.selectbox("Жанр", GENRES, key="genre")
    price = st.number_input("Цена ($)", 0.0, 200.0, 19.99, key="price")
    team = st.slider("Размер команды", 1, 200, 15, key="team")
    multi = int(st.toggle("Мультиплеер", True, key="multi"))
    wishlists = st.number_input("Вишлисты (тыс.)", 0.0, 5000.0, 25.0, key="wishlists")
    views = st.number_input("Просмотры трейлера (тыс.)", 0.0, 20000.0, 140.0, key="views")
    year = st.number_input("Год выпуска", 2010, 2026, 2025, key="year")
    langs = st.number_input("Количество языков", 1, 60, 12, key="langs")
    indie = int(st.toggle("Инди-игра", True, key="indie"))
    early_access = int(st.toggle("Ранний доступ", False, key="early_access"))
    controller = int(st.toggle("Поддержка контроллеров", True, key="controller"))

    with st.expander("Дополнительные параметры"):
        budget = st.number_input("Бюджет издателя (тыс. $)", 0.0, 50000.0, 50.0, key="budget")
        size_gb = st.number_input("Размер игры (ГБ)", 0.1, 300.0, 12.0, key="size_gb")
        platform = st.selectbox("Платформа", ["PC", "Multiplatform", "Console"], key="platform")
        engine = st.selectbox("Игровой движок", ENGINES, key="engine")
        age = st.selectbox("Возрастное ограничение", [0, 3, 6, 12, 16, 18], index=4, key="age")

game_data = {
    "Жанр": genre,
    "Год выпуска": year,
    "Инди-игра": indie,
    "Размер команды": team,
    "Цена в долларах": price,
    "Многопользовательский режим": multi,
    "Ранний доступ": early_access,
    "Поддержка контроллеров": controller,
    "Количество поддерживаемых языков": langs,
    "Размер игры (ГБ)": size_gb,
    "Добавления в список желаемого (тыс.)": wishlists,
    "Просмотры трейлера (тыс.)": views,
    "Платформа": platform,
    "Игровой движок": engine,
    "Возрастное ограничение": age,
    "Бюджет издателя (тыс.)": budget,
}


def get_prediction(data: dict) -> tuple[float, dict, dict]:
    result = predict_and_explain(data)
    impacts = {}
    for factor in result.get("top_positive", []) + result.get("top_negative", []):
        impacts[factor["title"]] = float(factor["shap_value"])
    impacts = dict(sorted(impacts.items(), key=lambda x: abs(x[1]), reverse=True)[:6])
    return float(result["prediction"]), impacts, result


st.title("💎 Hiden Gem")
st.caption("Предиктивная аналитика коммерческого успеха видеоигр • Ансамбль CatBoost + LightGBM")

tab_single, tab_csv = st.tabs(["🎯 Прогноз по одной игре", "📂 Пакетный прогноз (CSV)"])

with tab_single:
    prob, impacts, result = get_prediction(game_data)
    pct = int(round(prob * 100))
    is_hit = prob >= HIT_THRESHOLD
    is_mid = MID_THRESHOLD <= prob < HIT_THRESHOLD

    with st.container(border=True):
        col_ring, col_text, col_badge = st.columns([1, 3, 1.5])

        with col_ring:
            color = "#10B981" if is_hit else ("#F59E0B" if is_mid else "#EF4444")
            fig = go.Figure(go.Pie(
                values=[pct, 100 - pct], hole=0.72,
                marker_colors=[color, "#E2E8F0"], textinfo="none"
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=False, margin=dict(t=0, b=0, l=0, r=0), height=110,
                annotations=[dict(text=f"<b>{pct}%</b>", x=0.5, y=0.5, font_size=20, showarrow=False)]
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with col_text:
            title = "ПРОГНОЗ: ХИТ 🚀" if is_hit else ("ПРОГНОЗ: ПОГРАНИЧНЫЙ ⚖️" if is_mid else "ПРОГНОЗ: РИСК ПРОВАЛА ⚠️")
            st.subheader(title)
            probs_info = result.get("model_probabilities", {})
            cb_p = probs_info.get("catboost", prob) * 100
            lgbm_p = probs_info.get("lightgbm", prob) * 100
            st.write(
                f"Вероятность коммерческого успеха (порог F1: {int(HIT_THRESHOLD * 100)}%) • "
                f"CatBoost: **{cb_p:.1f}%**, LightGBM: **{lgbm_p:.1f}%**"
            )

        with col_badge:
            if is_hit:
                st.success("Класс: ХИТ")
            elif is_mid:
                st.warning("Класс: СРЕДНИЙ ШАНС")
            else:
                st.error("Класс: НЕ ХИТ")

    col_shap, col_tips = st.columns(2)

    with col_shap:
        with st.container(border=True):
            st.subheader("Вклад факторов (SHAP, log-odds)")
            if impacts:
                labels = list(impacts.keys())
                vals = list(impacts.values())
                colors = ["#EF4444" if v < 0 else "#10B981" for v in vals]
                max_abs = max([abs(v) for v in vals] + [0.5]) * 1.35

                fig_bar = go.Figure(go.Bar(
                    x=vals,
                    y=labels,
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:+.2f}" for v in vals],
                    textposition="outside",
                    cliponaxis=False
                ))
                fig_bar.update_layout(
                    height=260,
                    margin=dict(t=10, b=10, l=10, r=55),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(
                        range=[-max_abs, max_abs],
                        zeroline=True,
                        zerolinecolor="#CBD5E1",
                        title="Вклад в log-odds (SHAP)",
                        showgrid=False
                    ),
                    yaxis=dict(autorange="reversed")
                )
                st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("Нет значимых SHAP-отклонений для текущей конфигурации.")

    with col_tips:
        with st.container(border=True):
            st.subheader("Что, если? и рекомендации")

            scenarios = [
                ("Довести вишлисты до 30 тыс.", {"wishlists": 30.0}, "success"),
                ("Добавить мультиплеер", {"multi": 1}, "info"),
                ("Расширить локализацию до 12 языков", {"langs": 12}, "info"),
                ("Оптимизировать цену до $19.99", {"price": 19.99}, "warning"),
                ("Выйти из раннего доступа", {"early_access": 0}, "warning"),
            ]

            sim_tips = []
            for label, changes, kind in scenarios:
                scenario = what_if(game_data, changes)
                delta_pp = float(scenario["delta"]) * 100.0
                if delta_pp >= 0.5:
                    sim_tips.append((delta_pp, kind, f"🔮 **{label}**: **{delta_pp:+.1f} п.п.** к шансу"))

            sim_tips.sort(key=lambda x: x[0], reverse=True)
            for _, kind, text in sim_tips[:3]:
                getattr(st, kind)(text)

            recs = result.get("recommendations", [])
            priority_map = {"high": "error", "medium": "warning", "low": "info"}
            for rec in recs[:2]:
                box_fn = getattr(st, priority_map.get(rec.get("priority", "low"), "info"))
                reason = f" — {rec['reason']}" if rec.get("reason") else ""
                box_fn(f"💡 **{rec['text']}**{reason}")

            if not sim_tips and not recs:
                st.success("✅ Показатели игры в оптимальной зоне по оценке ансамбля.")

    with st.container(border=True):
        st.subheader("Аналитика по параметрам")
        m1, m2, m3, m4 = st.columns(4)
        conv = (wishlists / views * 100) if views > 0 else 0
        m1.metric("Команда", f"{team} чел.", f"{team - 12:+d} к медиане")
        m2.metric("Цена", f"${price:.2f}", f"${price - 19.99:+.2f} к оптимуму", delta_color="inverse")
        m3.metric("Вишлисты", f"{wishlists:.1f} тыс.", f"{wishlists - 20:+.1f} тыс. от порога")
        m4.metric("Конверсия трейлера", f"{conv:.1f}%", "Вишлисты / Просмотры")

with tab_csv:
    file = st.file_uploader("Загрузите test.csv", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)
        probs = [predict_game(row.to_dict()) for _, row in df.iterrows()]
        df["hit_prob"] = [round(p, 4) for p in probs]
        df["target_pred"] = [int(p >= HIT_THRESHOLD) for p in probs]
        st.dataframe(df.head(15), use_container_width=True)
        st.download_button(
            "📥 Скачать predictions.csv",
            df.to_csv(index=False).encode("utf-8-sig"),
            "predictions.csv"
        )