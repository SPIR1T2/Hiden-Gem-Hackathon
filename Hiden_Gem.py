import streamlit as st
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(page_title="Hit Predictor", layout="wide")

with st.sidebar:
    st.header("Параметры игры")
    genre = st.selectbox("Жанр", ["RPG", "Action", "Indie", "Strategy"])
    price = st.number_input("Цена ($)", 0.0, 200.0, 19.99)
    team = st.slider("Размер команды", 1, 200, 15)
    multi = int(st.toggle("Мультиплеер", True))
    wishlists = st.number_input("Вишлисты (тыс.)", 0.0, 5000.0, 25.0)
    views = st.number_input("Просмотры трейлера (тыс.)", 0.0, 20000.0, 140.0)

game_data = {
    "Жанр": genre, "Цена в долларах": price, "Размер команды": team,
    "Многопользовательский режим": multi,
    "Добавления в список желаемого (тыс.)": wishlists,
    "Просмотры трейлера (тыс.)": views,
}

def get_prediction(data: dict) -> tuple[float, dict]:
    prob = 0.40
    impacts = {}

    wl = 0.25 if data["Добавления в список желаемого (тыс.)"] >= 20 else -0.10
    mp = 0.15 if data["Многопользовательский режим"] == 1 else -0.05
    pr = -0.15 if data["Цена в долларах"] > 35 else 0.05

    prob += wl + mp + pr
    impacts["Вишлисты"] = int(wl * 100)
    impacts["Мультиплеер"] = int(mp * 100)
    impacts["Цена"] = int(pr * 100)

    return max(0.01, min(0.99, prob)), impacts

tab_single, tab_csv = st.tabs(["🎯 Прогноз по одной игре", "📂 Пакетный прогноз (CSV)"])

with tab_single:
    prob, impacts = get_prediction(game_data)
    pct = int(prob * 100)
    is_hit = prob >= 0.50

    with st.container(border=True):
        col_ring, col_text, col_badge = st.columns([1, 3, 1.5])

        with col_ring:
            color = "#10B981" if is_hit else "#EF4444"
            fig = go.Figure(go.Pie(
                values=[pct, 100 - pct], hole=0.72,
                marker_colors=[color, "#E2E8F0"], textinfo="none"
            ))
            fig.update_layout(
                showlegend=False, margin=dict(t=0, b=0, l=0, r=0), height=110,
                annotations=[dict(text=f"<b>{pct}%</b>", x=0.5, y=0.5, font_size=20, showarrow=False)]
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with col_text:
            st.subheader("ПРОГНОЗ: ХИТ 🚀" if is_hit else "ПРОГНОЗ: РИСК ПРОВАЛА ⚠️")
            st.write("Вероятность коммерческого успеха игры до релиза")

        with col_badge:
            if is_hit:
                st.success("Класс: ХИТ")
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
                x=vals, y=labels, orientation="h", marker_color=colors,
                text=[f"{v:+d}%" for v in vals], textposition="outside"
            ))
            fig_bar.update_layout(
                height=220, margin=dict(t=10, b=10, l=10, r=40),
                xaxis=dict(range=[-35, 35], zeroline=True, visible=False)
            )
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    with col_tips:
        with st.container(border=True):
            st.subheader("Что, если?")
            if game_data["Цена в долларах"] > 25:
                st.warning("💡 Снизить цену до $19.99 → **+15%** к шансу")
            if game_data["Многопользовательский режим"] == 0:
                st.info("💡 Добавить кооператив / мультиплеер → **+15%** к шансу")
            if game_data["Добавления в список желаемого (тыс.)"] <= 20:
                st.success("💡 Докрутить вишлисты выше 20 тыс. → **+25%** к шансу")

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