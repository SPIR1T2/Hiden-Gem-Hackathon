import streamlit as st
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(
    page_title="Hiden Gem",
    page_icon="💎",
    layout="wide"
)

PRESETS = {
    "🚀 Хит": {
        "genre": "RPG", "price": 19.99, "team": 25, "multi": True,
        "wishlists": 85.0, "views": 450.0, "year": 2026, "langs": 14,
        "indie": False, "early_access": False, "controller": True,
        "budget": 350.0, "size_gb": 28.0, "platform": "Multiplatform",
        "engine": "Unreal Engine", "age": 16
    },
    "⚖️ Средняк": {
        "genre": "Strategy", "price": 27.99, "team": 12, "multi": True,
        "wishlists": 21.0, "views": 200.0, "year": 2026, "langs": 8,
        "indie": True, "early_access": True, "controller": True,
        "budget": 35.0, "size_gb": 10.0, "platform": "PC",
        "engine": "Unity", "age": 12
    },
    "⚠️ Риск": {
        "genre": "Indie", "price": 44.99, "team": 3, "multi": False,
        "wishlists": 4.0, "views": 25.0, "year": 2026, "langs": 2,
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
    genre = st.selectbox("Жанр", ["RPG", "Action", "Indie", "Strategy"], key="genre")
    price = st.number_input("Цена ($)", 0.0, 200.0, 19.99, key="price")
    team = st.slider("Размер команды", 1, 200, 15, key="team")
    multi = int(st.toggle("Мультиплеер", True, key="multi"))
    wishlists = st.number_input("Вишлисты (тыс.)", 0.0, 5000.0, 25.0, key="wishlists")
    views = st.number_input("Просмотры трейлера (тыс.)", 0.0, 20000.0, 140.0, key="views")
    year = st.number_input("Год выпуска", 2010, 2030, 2026, key="year")
    langs = st.number_input("Количество языков", 1, 60, 12, key="langs")
    indie = int(st.toggle("Инди-игра", True, key="indie"))
    early_access = int(st.toggle("Ранний доступ", False, key="early_access"))
    controller = int(st.toggle("Поддержка контроллеров", True, key="controller"))

    with st.expander("Дополнительные параметры"):
        budget = st.number_input("Бюджет издателя (тыс. $)", 0.0, 50000.0, 50.0, key="budget")
        size_gb = st.number_input("Размер игры (ГБ)", 0.1, 300.0, 12.0, key="size_gb")
        platform = st.selectbox("Платформа", ["PC", "Multiplatform", "Console"], key="platform")
        engine = st.selectbox("Игровой движок", ["Unreal Engine", "Unity", "Godot", "Custom"], key="engine")
        age = st.selectbox("Возрастное ограничение", [0, 6, 12, 16, 18], index=3, key="age")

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

def get_prediction(data: dict) -> tuple[float, dict]:
    prob = 0.25  # Базовый уровень (большинство игр не становятся хитами)
    impacts = {}

    # 1. Предрелизный спрос и маркетинг
    wl = data["Добавления в список желаемого (тыс.)"]
    impacts["Вишлисты"] = 22 if wl >= 50 else (12 if wl >= 20 else -12)

    views = data["Просмотры трейлера (тыс.)"]
    conv = (wl / views * 100) if views > 0 else 0
    impacts["Конверсия трейлера"] = 10 if conv >= 12 else (-6 if views < 30 else 0)

    budget = data["Бюджет издателя (тыс.)"]
    impacts["Бюджет"] = 12 if budget >= 200 else (5 if budget >= 40 else -5)

    # 2. Продуктовые и социальные фичи
    impacts["Мультиплеер"] = 12 if data["Многопользовательский режим"] == 1 else -4
    impacts["Локализация (языки)"] = 8 if data["Количество поддерживаемых языков"] >= 10 else -4
    impacts["Контроллеры"] = 4 if data["Поддержка контроллеров"] == 1 else -3
    impacts["Ранний доступ"] = -6 if data["Ранний доступ"] == 1 else 3

    # 3. Экономика, масштаб и платформа
    price = data["Цена в долларах"]
    impacts["Цена"] = -12 if price > 40 else (6 if 9.99 <= price <= 24.99 else 0)

    team = data["Размер команды"]
    impacts["Команда и масштаб"] = 6 if (team >= 10 and data["Размер игры (ГБ)"] >= 5) else -4

    plat_bonus = {"Multiplatform": 7, "PC": 3, "Console": 0}.get(data["Платформа"], 0)
    if data["Жанр"] in ["RPG", "Action", "Strategy"]:
        plat_bonus += 4
    impacts["Жанр и платформа"] = plat_bonus

    # Считаем итоговую вероятность (ограничиваем от 1% до 99%)
    prob += sum(impacts.values()) / 100.0
    prob = max(0.01, min(0.99, prob))

    # Для графика оставляем 6 самых сильных факторов по модулю
    top_impacts = dict(sorted(impacts.items(), key=lambda x: abs(x[1]), reverse=True)[:6])
    return prob, top_impacts

st.title("💎 Hiden Gem")
st.caption("Предиктивная аналитика коммерческого успеха видеоигр до релиза")

tab_single, tab_csv = st.tabs(["🎯 Прогноз по одной игре", "📂 Пакетный прогноз (CSV)"])

with tab_single:
    prob, impacts = get_prediction(game_data)
    pct = int(prob * 100)
    is_hit = prob >= 0.70
    is_mid = 0.4 <= prob < 0.70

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
            st.write("Вероятность коммерческого успеха игры до релиза")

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
            st.subheader("Что повлияло на прогноз")
            labels = list(impacts.keys())
            vals = list(impacts.values())
            colors = ["#EF4444" if v < 0 else "#10B981" for v in vals]

            fig_bar = go.Figure(go.Bar(
                x=vals,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+d}%" for v in vals],
                textposition="outside",
                cliponaxis=False  # Не обрезать подписи процентов у краёв
            ))
            fig_bar.update_layout(
                height=240,
                margin=dict(t=10, b=10, l=10, r=45),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(range=[-30, 35], zeroline=True, zerolinecolor="#CBD5E1", visible=False),
                yaxis=dict(autorange="reversed")  # Самый сильный фактор сверху
            )
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    with col_tips:
        with st.container(border=True):
            st.subheader("Что, если?")
            tips = []
            if game_data["Добавления в список желаемого (тыс.)"] < 20:
                tips.append(("success", "💡 Докрутить вишлисты выше 20 тыс. → **+24%** к шансу"))
            if game_data["Цена в долларах"] > 25:
                tips.append(("warning", "💡 Оптимизировать цену до $19.99 → **+18%** к шансу"))
            if game_data["Многопользовательский режим"] == 0:
                tips.append(("info", "💡 Добавить кооператив / мультиплеер → **+16%** к шансу"))
            if game_data["Количество поддерживаемых языков"] < 10:
                tips.append(("info", "💡 Перевести игру на 10+ языков → **+12%** к шансу"))
            if game_data["Ранний доступ"] == 1:
                tips.append(("warning", "💡 Выйти в полноценный релиз вместо Early Access → **+9%**"))
            if game_data["Бюджет издателя (тыс.)"] < 40:
                tips.append(("success", "💡 Привлечь издателя с бюджетом от $40k → **+10%**"))

            if tips:
                for kind, text in tips[:4]:  # Показываем до 4 главных советов
                    getattr(st, kind)(text)
            else:
                st.success("✅ Все ключевые показатели в оптимальной зоне!")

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
        df["hit_prob"] = [round(get_prediction(row.to_dict())[0], 3) for _, row in df.iterrows()]
        df["target_pred"] = (df["hit_prob"] >= 0.50).astype(int)
        st.dataframe(df.head(10), use_container_width=True)
        st.download_button("📥 Скачать predictions.csv", df.to_csv(index=False).encode("utf-8-sig"), "predictions.csv")