import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from analysis.model_service import predict_and_explain, predict_game, predict_games_batch, what_if

st.set_page_config(
    page_title="Hiden Gem",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Оптимальный порог класса «ХИТ» по метрике F1
HIT_THRESHOLD = 0.29
MID_THRESHOLD = 0.18

# Единая палитра проекта
PALETTE = {
    "emerald": "#10B981",
    "emerald_bg": "#ECFDF5",
    "emerald_border": "#A7F3D0",
    "amber": "#F59E0B",
    "amber_bg": "#FFFBEB",
    "amber_border": "#FDE68A",
    "red": "#EF4444",
    "red_bg": "#FEF2F2",
    "red_border": "#FECACA",
    "blue": "#3B82F6",
    "blue_bg": "#EFF6FF",
    "blue_border": "#BFDBFE",
    "slate_900": "#0F172A",
    "slate_600": "#475569",
    "slate_400": "#94A3B8",
    "slate_200": "#E2E8F0",
    "slate_100": "#F1F5F9",
}

st.markdown(
    f"""
    <style>
    .block-container {{
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }}

    /* Единый стиль карточек */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: #FFFFFF;
        border: 1px solid {PALETTE["slate_200"]} !important;
        border-radius: 14px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        padding: 0.5rem 0.6rem;
    }}

    /* Развёртываемый блок настроек — крупнее и заметнее */
    div[data-testid="stExpander"] {{
        background-color: #FFFFFF;
        border: 1.5px solid {PALETTE["slate_200"]} !important;
        border-radius: 14px !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }}
    div[data-testid="stExpander"] details summary {{
        padding: 0.9rem 1.15rem !important;
    }}
    div[data-testid="stExpander"] details summary p {{
        font-size: 1.08rem !important;
        font-weight: 600 !important;
        color: {PALETTE["slate_900"]} !important;
    }}

    /* Кнопки пресетов */
    div.stButton > button {{
        border-radius: 10px;
        border: 1px solid {PALETTE["slate_200"]};
        background-color: #FFFFFF;
        color: {PALETTE["slate_900"]};
        font-weight: 500;
        padding: 0.55rem 0.9rem;
        transition: all 0.15s ease;
    }}
    div.stButton > button:hover {{
        border-color: {PALETTE["emerald"]};
        background-color: {PALETTE["emerald_bg"]};
        color: {PALETTE["slate_900"]};
    }}

    /* Вкладки */
    button[data-baseweb="tab"] {{
        font-weight: 600;
        font-size: 0.95rem;
    }}

    /* Метрики */
    div[data-testid="stMetric"] {{
        background-color: {PALETTE["slate_100"]};
        border: 1px solid {PALETTE["slate_200"]};
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }}

    /* Унифицированные карточки рекомендаций */
    .hg-card {{
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.55rem;
        font-size: 0.9rem;
        line-height: 1.4;
        color: {PALETTE["slate_900"]};
    }}
    .hg-badge {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 0.52rem 1rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.86rem;
        letter-spacing: 0.03em;
        text-align: center;
        width: 100%;
        line-height: 1.2;
    }}
    .hg-pills-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.55rem;
        margin-bottom: 0.75rem;
    }}
    .hg-pill {{
        display: inline-block;
        background-color: {PALETTE["slate_100"]};
        border: 1px solid {PALETTE["slate_200"]};
        border-radius: 8px;
        padding: 0.22rem 0.48rem;
        font-size: 0.77rem;
        color: {PALETTE["slate_600"]};
        white-space: nowrap;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

GENRES = [
    "Action", "RPG", "Strategy", "Adventure", "Horror", "Shooter",
    "Simulation", "Survival", "Platformer", "Puzzle", "Racing", "Sports", "Неизвестно"
]
ENGINES = ["Unreal Engine", "Unity", "Godot", "Custom engine", "GameMaker", "Other"]

PRESETS = {
    "🚀 Успешный инди-хит": {
        "game_name": "Chronicles of Aethelgard",
        "genre": "RPG", "price": 17.99, "team": 14, "multi": True,
        "wishlists": 85.0, "views": 420.0, "year": 2025, "langs": 14,
        "indie": True, "early_access": False, "controller": True,
        "budget": 60.0, "size_gb": 12.0, "platform": "Multiplatform",
        "engine": "Unity", "age": 12
    },
    "⚖️ Сбалансированный релиз": {
        "game_name": "Iron Dominion",
        "genre": "Strategy", "price": 24.99, "team": 12, "multi": True,
        "wishlists": 22.0, "views": 140.0, "year": 2025, "langs": 8,
        "indie": True, "early_access": False, "controller": True,
        "budget": 45.0, "size_gb": 10.0, "platform": "PC",
        "engine": "Unity", "age": 12
    },
    "💸 Переоцененный проект": {
        "game_name": "Echoes of the Void",
        "genre": "Adventure", "price": 49.99, "team": 4, "multi": False,
        "wishlists": 5.0, "views": 30.0, "year": 2025, "langs": 3,
        "indie": True, "early_access": True, "controller": False,
        "budget": 10.0, "size_gb": 3.0, "platform": "PC",
        "engine": "Godot", "age": 6
    },
}


def get_prediction(data: dict) -> tuple[float, dict, dict]:
    result = predict_and_explain(data)
    impacts = {}
    for factor in result.get("top_positive", []) + result.get("top_negative", []):
        impacts[factor["title"]] = float(factor["shap_value"])
    impacts = dict(sorted(impacts.items(), key=lambda x: abs(x[1]), reverse=True)[:6])
    return float(result["prediction"]), impacts, result


def render_styled_card(text: str, tone: str = "emerald"):
    tones = {
        "emerald": (PALETTE["emerald"], PALETTE["emerald_bg"], PALETTE["emerald_border"]),
        "amber": (PALETTE["amber"], PALETTE["amber_bg"], PALETTE["amber_border"]),
        "red": (PALETTE["red"], PALETTE["red_bg"], PALETTE["red_border"]),
        "blue": (PALETTE["blue"], PALETTE["blue_bg"], PALETTE["blue_border"]),
    }
    accent, bg, border = tones.get(tone, tones["blue"])
    st.markdown(
        f'<div class="hg-card" style="background:{bg}; border:1px solid {border}; border-left:4px solid {accent};">'
        f'{text}</div>',
        unsafe_allow_html=True,
    )


st.markdown(
    f"<h1 style='margin-bottom:0.1rem; color:{PALETTE['slate_900']};'>💎 Hiden Gem</h1>"
    f"<p style='color:{PALETTE['slate_600']}; margin-bottom:1.2rem;'>"
    f"Предиктивная аналитика коммерческого успеха видеоигр • Ансамбль v2 (Rank-Gauss + LightGBM ET + CatBoost + Spline 2D)</p>",
    unsafe_allow_html=True,
)

tab_single, tab_csv = st.tabs(["🎯 Прогноз по одной игре", "📂 Пакетный прогноз (CSV)"])

with tab_single:
    # Панель быстрых сценариев сверху
    preset_cols = st.columns(3)
    for col, (label, vals) in zip(preset_cols, PRESETS.items()):
        if col.button(label, use_container_width=True):
            for k, v in vals.items():
                st.session_state[k] = v

    cur_name = st.session_state.get("game_name", "Новый проект")
    cur_genre = st.session_state.get("genre", GENRES[0])
    cur_price = st.session_state.get("price", 19.99)
    cur_wl = st.session_state.get("wishlists", 25.0)
    cur_team = st.session_state.get("team", 15)
    expander_label = (
        f"⚙️ Параметры проекта «{cur_name}»: {cur_genre} • ${cur_price:.2f} • "
        f"{cur_wl:.1f} тыс. вишлистов • Команда {cur_team} чел."
    )

    # Развёртываемое меню настроек над прогнозом
    with st.expander(expander_label, expanded=False):
        r0c1, _ = st.columns([2, 2])
        game_name = r0c1.text_input("Название игры", value="Новый проект", key="game_name")

        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        genre = r1c1.selectbox("Жанр", GENRES, key="genre")
        price = r1c2.number_input("Цена ($)", 0.0, 200.0, 19.99, key="price")
        wishlists = r1c3.number_input("Вишлисты (тыс.)", 0.0, 5000.0, 25.0, key="wishlists")
        views = r1c4.number_input("Просмотры трейлера (тыс.)", 0.0, 20000.0, 140.0, key="views")

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        team = r2c1.slider("Размер команды", 1, 200, 15, key="team")
        langs = r2c2.number_input("Количество языков", 1, 60, 12, key="langs")
        budget = r2c3.number_input("Бюджет издателя (тыс. $)", 0.0, 50000.0, 50.0, key="budget")
        size_gb = r2c4.number_input("Размер игры (ГБ)", 0.1, 300.0, 12.0, key="size_gb")

        r3c1, r3c2, r3c3, r3c4 = st.columns(4)
        engine = r3c1.selectbox("Игровой движок", ENGINES, key="engine")
        platform = r3c2.selectbox("Платформа", ["PC", "Multiplatform", "Console"], key="platform")
        year = r3c3.number_input("Год выпуска", 2010, 2026, 2025, key="year")
        age = r3c4.selectbox("Возрастное ограничение", [0, 3, 6, 12, 16, 18], index=4, key="age")

        r4c1, r4c2, r4c3, r4c4 = st.columns(4)
        multi = int(r4c1.toggle("Мультиплеер", True, key="multi"))
        indie = int(r4c2.toggle("Инди-игра", True, key="indie"))
        early_access = int(r4c3.toggle("Ранний доступ", False, key="early_access"))
        controller = int(r4c4.toggle("Поддержка контроллеров", True, key="controller"))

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

    prob, impacts, result = get_prediction(game_data)
    pct = int(round(prob * 100))
    is_hit = prob >= HIT_THRESHOLD
    is_mid = MID_THRESHOLD <= prob < HIT_THRESHOLD

    if is_hit:
        accent, bg, border = PALETTE["emerald"], PALETTE["emerald_bg"], PALETTE["emerald_border"]
        title = "ПРОГНОЗ: КОММЕРЧЕСКИЙ ХИТ 🚀"
        badge_text = "КЛАСС: ХИТ"
    elif is_mid:
        accent, bg, border = PALETTE["amber"], PALETTE["amber_bg"], PALETTE["amber_border"]
        title = "ПРОГНОЗ: ПОГРАНИЧНЫЙ ПОТЕНЦИАЛ ⚖️"
        badge_text = "КЛАСС: СРЕДНИЙ ШАНС"
    else:
        accent, bg, border = PALETTE["red"], PALETTE["red_bg"], PALETTE["red_border"]
        title = "ПРОГНОЗ: ВЫСОКИЙ РИСК ПРОВАЛА ⚠️"
        badge_text = "КЛАСС: НЕ ХИТ"

    display_game_name = (game_name or "").strip() or "Без названия"

    with st.container(border=True):
        col_ring, col_text, col_badge = st.columns([0.95, 3.85, 1.15], vertical_alignment="top")

        with col_ring:
            fig = go.Figure(go.Pie(
                values=[pct, 100 - pct],
                hole=0.74,
                marker_colors=[accent, PALETTE["slate_200"]],
                textinfo="none",
                sort=False,
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                margin=dict(t=4, b=4, l=4, r=4),
                height=115,
                annotations=[dict(
                    text=f"<b>{pct}%</b>",
                    x=0.5, y=0.5,
                    font=dict(size=21, color=PALETTE["slate_900"], family="sans-serif"),
                    showarrow=False,
                )],
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with col_text:
            probs_info = result.get("model_probabilities", {})
            lin_p = probs_info.get("linear_v2", prob) * 100
            lgbm_p = probs_info.get("lgbm_et", probs_info.get("lightgbm", prob)) * 100
            cb_p = probs_info.get("catboost", prob) * 100
            spline_p = probs_info.get("spline_2d", prob) * 100
            ratio_f1 = prob / HIT_THRESHOLD
            st.markdown(
                f"<div style='font-size:1.05rem; font-weight:700; color:{PALETTE['slate_600']}; margin-bottom:0.1rem;'>"
                f"🎮 {display_game_name}</div>"
                f"<h3 style='margin:0 0 0.25rem 0; color:{PALETTE['slate_900']};'>{title}</h3>"
                f"<div style='color:{PALETTE['slate_600']}; font-size:0.92rem;'>"
                f"Оптимальный порог хита по F1: <b>{int(round(HIT_THRESHOLD * 100))}%</b> "
                f"(текущий прогноз: <b>{ratio_f1:.1f}×</b> от порога)</div>"
                f"<div class='hg-pills-row'>"
                f"<span class='hg-pill'>Rank-Gauss (40%): <b>{lin_p:.1f}%</b></span>"
                f"<span class='hg-pill'>LightGBM ET (30%): <b>{lgbm_p:.1f}%</b></span>"
                f"<span class='hg-pill'>CatBoost (15%): <b>{cb_p:.1f}%</b></span>"
                f"<span class='hg-pill'>Spline 2D (15%): <b>{spline_p:.1f}%</b></span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        with col_badge:
            st.markdown(
                f'<div style="padding-top: 0.35rem;">'
                f'<div class="hg-badge" style="background:{bg}; color:{accent}; border:1px solid {border};">'
                f'{badge_text}</div></div>',
                unsafe_allow_html=True,
            )

    col_shap, col_tips = st.columns(2)

    with col_shap:
        with st.container(border=True):
            st.markdown(f"<h4 style='margin:0 0 0.5rem 0; color:{PALETTE['slate_900']};'>Вклад факторов (SHAP, log-odds)</h4>", unsafe_allow_html=True)
            if impacts:
                labels = list(impacts.keys())
                vals = list(impacts.values())
                colors = [PALETTE["red"] if v < 0 else PALETTE["emerald"] for v in vals]
                max_abs = max([abs(v) for v in vals] + [0.5]) * 1.38

                fig_bar = go.Figure(go.Bar(
                    x=vals,
                    y=labels,
                    orientation="h",
                    marker_color=colors,
                    marker_line_width=0,
                    text=[f"{v:+.2f}" for v in vals],
                    textposition="outside",
                    textfont=dict(color=PALETTE["slate_900"], size=12),
                    cliponaxis=False,
                ))
                fig_bar.update_layout(
                    height=275,
                    margin=dict(t=8, b=28, l=8, r=55),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="sans-serif", color=PALETTE["slate_600"], size=12),
                    xaxis=dict(
                        range=[-max_abs, max_abs],
                        zeroline=True,
                        zerolinecolor=PALETTE["slate_400"],
                        zerolinewidth=1.2,
                        title=dict(text="SHAP, log-odds", font=dict(size=11, color=PALETTE["slate_600"])),
                        showgrid=False,
                        tickfont=dict(size=10),
                    ),
                    yaxis=dict(autorange="reversed", tickfont=dict(color=PALETTE["slate_900"], size=12)),
                )
                st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})
            else:
                render_styled_card("Нет значимых SHAP-отклонений для текущей конфигурации.", "blue")

    with col_tips:
        with st.container(border=True):
            st.markdown(f"<h4 style='margin:0 0 0.6rem 0; color:{PALETTE['slate_900']};'>Рекомендации</h4>", unsafe_allow_html=True)

            target_wl = max(round(wishlists * 1.5, 1), 30.0)
            target_views = max(round(views * 2.0, 1), 250.0)
            target_langs = max(langs + 6, 12)

            scenarios = [
                (f"Увеличить вишлисты до {target_wl:.0f} тыс.", {"wishlists": target_wl}, "emerald"),
                (f"Удвоить охват трейлера до {target_views:.0f} тыс.", {"views": target_views}, "blue"),
                ("Добавить мультиплеер / кооператив", {"multi": 1}, "blue"),
                (f"Расширить локализацию до {target_langs} языков", {"langs": target_langs}, "blue"),
                ("Оптимизировать цену до $19.99", {"price": 19.99}, "amber"),
                ("Выйти из раннего доступа", {"early_access": 0}, "amber"),
            ]

            sim_tips = []
            for label, changes, tone in scenarios:
                scenario = what_if(game_data, changes)
                delta_pp = float(scenario["delta"]) * 100.0
                if delta_pp >= 0.4:
                    sim_tips.append((delta_pp, tone, f"🔮 <b>{label}</b>: <b>{delta_pp:+.1f} п.п.</b> к шансу"))

            sim_tips.sort(key=lambda x: x[0], reverse=True)
            for _, tone, text in sim_tips[:3]:
                render_styled_card(text, tone)

            recs = result.get("recommendations", [])
            priority_tone = {"high": "red", "medium": "amber", "low": "blue"}
            for rec in recs[:2]:
                tone = priority_tone.get(rec.get("priority", "low"), "blue")
                reason = f" — {rec['reason']}" if rec.get("reason") else ""
                render_styled_card(f"💡 <b>{rec['text']}</b>{reason}", tone)

            if not sim_tips and not recs:
                render_styled_card("✅ Показатели проекта находятся в оптимальной зоне по оценке ансамбля.", "emerald")

    with st.container(border=True):
        st.markdown(f"<h4 style='margin:0 0 0.6rem 0; color:{PALETTE['slate_900']};'>Аналитика по параметрам</h4>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        conv = (wishlists / views * 100) if views > 0 else 0
        price_diff = price - 19.99
        m1.metric("Команда", f"{team} чел.", f"{team - 12:+d} к медиане")
        m2.metric(
            "Цена",
            f"${price:.2f}",
            "Оптимальная цена" if abs(price_diff) < 0.01 else f"${price_diff:+.2f} к оптимуму",
            delta_color="off" if abs(price_diff) < 0.01 else "inverse",
        )
        m3.metric("Вишлисты", f"{wishlists:.1f} тыс.", f"{wishlists - 20:+.1f} тыс. от порога")
        m4.metric("Конверсия трейлера", f"{conv:.1f}%", "Вишлисты / Просмотры")

        st.markdown("<div style='margin-top:0.8rem;'></div>", unsafe_allow_html=True)
        curve_tab_price, curve_tab_wl = st.tabs([
            "💵 Чувствительность к цене ($)",
            "⭐ Чувствительность к вишлистам (тыс.)",
        ])

        with curve_tab_price:
            price_grid = sorted(set([0.0, 4.99, 9.99, 14.99, 19.99, 24.99, 29.99, 39.99, 49.99, 59.99, round(float(price), 2)]))
            price_probs = [
                predict_game({**game_data, "Цена в долларах": p}) * 100.0
                for p in price_grid
            ]
            fig_price = go.Figure()
            fig_price.add_trace(go.Scatter(
                x=price_grid,
                y=price_probs,
                mode="lines+markers",
                line=dict(color=PALETTE["emerald"], width=3),
                marker=dict(size=7, color=PALETTE["emerald"]),
                hovertemplate="Цена: $%{x:.2f}<br>Шанс хита: %{y:.1f}%<extra></extra>",
            ))
            fig_price.add_hline(
                y=HIT_THRESHOLD * 100,
                line_dash="dash",
                line_color=PALETTE["amber"],
                annotation_text=f"Порог хита ({int(round(HIT_THRESHOLD * 100))}%)",
                annotation_position="top right",
            )
            fig_price.add_vline(
                x=price,
                line_dash="dot",
                line_color=PALETTE["blue"],
                annotation_text=f"Текущая: ${price:.2f}",
                annotation_position="top left",
            )
            fig_price.update_layout(
                height=240,
                margin=dict(t=24, b=28, l=12, r=16),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Цена в долларах ($)", gridcolor=PALETTE["slate_100"]),
                yaxis=dict(title="Вероятность хита (%)", range=[0, 100], gridcolor=PALETTE["slate_100"]),
                showlegend=False,
            )
            st.plotly_chart(fig_price, use_container_width=True, config={"displayModeBar": False})

        with curve_tab_wl:
            max_wl = max(150.0, round(float(wishlists) * 1.4, 0))
            step_wl = max(round(max_wl / 10, 0), 5.0)
            wl_grid = sorted(set([round(i * step_wl, 1) for i in range(11)] + [round(float(wishlists), 1)]))
            wl_probs = [
                predict_game({**game_data, "Добавления в список желаемого (тыс.)": w}) * 100.0
                for w in wl_grid
            ]
            fig_wl = go.Figure()
            fig_wl.add_trace(go.Scatter(
                x=wl_grid,
                y=wl_probs,
                mode="lines+markers",
                line=dict(color=PALETTE["blue"], width=3),
                marker=dict(size=7, color=PALETTE["blue"]),
                hovertemplate="Вишлисты: %{x:.1f} тыс.<br>Шанс хита: %{y:.1f}%<extra></extra>",
            ))
            fig_wl.add_hline(
                y=HIT_THRESHOLD * 100,
                line_dash="dash",
                line_color=PALETTE["amber"],
                annotation_text=f"Порог хита ({int(round(HIT_THRESHOLD * 100))}%)",
                annotation_position="top right",
            )
            fig_wl.add_vline(
                x=wishlists,
                line_dash="dot",
                line_color=PALETTE["emerald"],
                annotation_text=f"Текущие: {wishlists:.1f} тыс.",
                annotation_position="top left",
            )
            fig_wl.update_layout(
                height=240,
                margin=dict(t=24, b=28, l=12, r=16),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Добавления в список желаемого (тыс.)", gridcolor=PALETTE["slate_100"]),
                yaxis=dict(title="Вероятность хита (%)", range=[0, 100], gridcolor=PALETTE["slate_100"]),
                showlegend=False,
            )
            st.plotly_chart(fig_wl, use_container_width=True, config={"displayModeBar": False})

    report_lines = [
        f"# Аналитический отчёт Hiden Gem — {display_game_name}",
        "",
        "## 1. Итоговый прогноз (Ансамбль v2)",
        f"- **Проект:** {display_game_name}",
        f"- **Вердикт:** {title}",
        f"- **Вероятность коммерческого успеха:** {prob * 100:.1f}% (порог хита по F1: {HIT_THRESHOLD * 100:.0f}%)",
        f"- **Rank-Gauss Linear (40%):** {lin_p:.1f}% | **LightGBM ET (30%):** {lgbm_p:.1f}% | **CatBoost (15%):** {cb_p:.1f}% | **Spline 2D (15%):** {spline_p:.1f}%",
        "",
        "## 2. Ключевые параметры проекта",
        f"- **Жанр / Платформа / Движок:** {genre} / {platform} / {engine}",
        f"- **Цена:** ${price:.2f} | **Бюджет издателя:** ${budget:.1f} тыс.",
        f"- **Вишлисты:** {wishlists:.1f} тыс. | **Просмотры трейлера:** {views:.1f} тыс.",
        f"- **Команда:** {team} чел. | **Локализация:** {langs} языков | **Размер:** {size_gb:.1f} ГБ",
        "",
        "## 3. Главные факторы влияния (SHAP)",
    ]
    if impacts:
        for k, v in impacts.items():
            report_lines.append(f"- **{k}:** {v:+.2f} log-odds")
    else:
        report_lines.append("- Значимых отклонений не выявлено.")

    report_lines.append("")
    report_lines.append("## 4. Рекомендации и точки роста")
    if sim_tips:
        for _, _, tip_html in sim_tips[:3]:
            clean_tip = tip_html.replace("🔮 ", "").replace("<b>", "**").replace("</b>", "**")
            report_lines.append(f"- {clean_tip}")
    for rec in recs[:2]:
        reason = f" — {rec['reason']}" if rec.get("reason") else ""
        report_lines.append(f"- **{rec['text']}**{reason}")

    report_md = "\n".join(report_lines)
    safe_slug = "".join(ch if ch.isalnum() else "_" for ch in display_game_name.lower()).strip("_") or genre.lower()
    st.download_button(
        "📄 Скачать аналитический отчёт по проекту (.md)",
        data=report_md.encode("utf-8"),
        file_name=f"hiden_gem_report_{safe_slug}.md",
        mime="text/markdown",
        use_container_width=True,
    )

with tab_csv:
    with st.container(border=True):
        st.markdown(f"<h4 style='margin:0 0 0.4rem 0; color:{PALETTE['slate_900']};'>Пакетный расчёт вероятностей</h4>", unsafe_allow_html=True)
        file = st.file_uploader("Загрузите CSV-файл с играми (например, test.csv)", type=["csv"], key="batch_uploader")
        if file is not None:
            df = pd.read_csv(file)
            total_rows = len(df)
            with st.spinner(f"Анализируем {total_rows} игр ансамблем v2..."):
                probs = predict_games_batch(df)

            df["hit_prob"] = [round(float(p), 4) for p in probs]
            df["target_pred"] = [int(p >= HIT_THRESHOLD) for p in probs]

            hits_count = int(df["target_pred"].sum())
            hits_share = (hits_count / total_rows * 100.0) if total_rows > 0 else 0.0
            mean_prob = float(df["hit_prob"].mean() * 100.0) if total_rows > 0 else 0.0

            s1, s2, s3 = st.columns(3)
            s1.metric("Всего игр в файле", f"{total_rows:,}".replace(",", " "))
            s2.metric("Прогнозируемых хитов (≥29%)", f"{hits_count}", f"{hits_share:.1f}% от выборки")
            s3.metric("Средний шанс успеха", f"{mean_prob:.1f}%", f"Порог F1: {int(round(HIT_THRESHOLD * 100))}%")

            if "Размер команды" in df.columns:
                gems_df = df[(df["target_pred"] == 1) & (df["Размер команды"] <= 15)].sort_values(by="hit_prob", ascending=False)
                if not gems_df.empty:
                    st.markdown(
                        f"<h5 style='margin:0.9rem 0 0.4rem 0; color:{PALETTE['slate_900']};'>"
                        f"💎 Топ-5 «скрытых жемчужин» (команда ≤ 15 чел.)</h5>",
                        unsafe_allow_html=True,
                    )
                    gem_cols = [c for c in ["id", "Название игры", "Жанр", "Размер команды", "Цена в долларах", "Добавления в список желаемого (тыс.)", "hit_prob"] if c in gems_df.columns]
                    st.dataframe(gems_df[gem_cols].head(5), use_container_width=True, hide_index=True)

            st.markdown(
                f"<h5 style='margin:0.9rem 0 0.4rem 0; color:{PALETTE['slate_900']};'>Предпросмотр результатов</h5>",
                unsafe_allow_html=True,
            )
            only_hits = st.checkbox("Показать только прогнозируемые хиты (target_pred = 1)", value=False)
            view_df = df[df["target_pred"] == 1] if only_hits else df
            st.dataframe(view_df.head(25), use_container_width=True, hide_index=True)

            dl_col1, dl_col2 = st.columns(2)
            dl_col1.download_button(
                "📥 Скачать полную таблицу (predictions.csv)",
                df.to_csv(index=False).encode("utf-8-sig"),
                "predictions.csv",
                use_container_width=True,
            )
            if "id" in df.columns:
                sub_df = pd.DataFrame({"id": df["id"], "target": df["hit_prob"]})
                dl_col2.download_button(
                    "🏆 Скачать ответ для Kaggle (submission.csv)",
                    sub_df.to_csv(index=False).encode("utf-8"),
                    "submission.csv",
                    use_container_width=True,
                )
