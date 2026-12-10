"""
Экран руководителя: индекс внешней среды «Альянс Алтын».

Запуск у себя (из корня репозитория):
    pip install -r app/requirements.txt
    streamlit run app/app.py

Данные берутся из файлов рядом (index_now.json, index_history.csv, scored.csv),
а если их нет — из репозитория на GitHub. Поэтому тот же файл работает
и как Hugging Face Space (SDK: Streamlit).
"""

import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)  # чтобы найти scorer.py для вкладки «Оценить новость»

REPO_RAW = os.environ.get(
    "DATA_URL", "https://raw.githubusercontent.com/meerim15/altyn-news-index/main/")
CATS = {"economic": "Экономический", "political": "Политический", "social": "Социальный",
        "technological": "Технологический", "natural": "Природный"}
GEO_RU = {"talas": "Талас", "kg": "Кыргызстан", "region": "Регион", "world": "Мир", "": "—"}


# ---------------------------------------------------------------- данные

def _path_or_url(name: str) -> str:
    for base in (ROOT, HERE):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return REPO_RAW + name


@st.cache_data(ttl=600, show_spinner="Загружаю данные…")
def load():
    src = _path_or_url("index_now.json")
    if src.startswith("http"):
        import requests
        now = requests.get(src, timeout=20).json()
    else:
        now = json.load(open(src, encoding="utf-8"))
    hist = pd.read_csv(_path_or_url("index_history.csv"))
    hist["ts"] = pd.to_datetime(hist["ts"], utc=True)
    df = pd.read_csv(_path_or_url("scored.csv"), dtype=str).fillna("")
    df["impact"] = pd.to_numeric(df["impact"], errors="coerce").fillna(0).astype(int)
    for c in CATS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    df["t"] = pd.to_datetime(df["published"], utc=True, errors="coerce")
    df = df[df["relevant"] == "True"].copy()
    return now, hist, df


def zone(v: float):
    """Цвет-светофор и смысл, как в концепции."""
    if v >= 1:
        return "#0F766E", "Благоприятно", "внешняя среда работает на компанию"
    if v >= -1:
        return "#B7791F", "Нейтрально", "существенных рисков нет"
    if v >= -2.5:
        return "#C2410C", "Требует внимания", "специалистам стоит посмотреть главные события"
    return "#B91C1C", "Риск", "нужна реакция руководства"


def change(hist: pd.DataFrame, hours: int):
    if hist.empty:
        return None
    last = hist.iloc[-1]
    old = hist[hist["ts"] <= last["ts"] - pd.Timedelta(hours=hours)]
    return None if old.empty else float(last["index"] - old.iloc[-1]["index"])


# ---------------------------------------------------------------- страница

st.set_page_config(page_title="Индекс внешней среды — Альянс Алтын", page_icon="⛰️", layout="wide")

try:
    now, hist, df = load()
except Exception as e:  # нет сети или файлов — объясняем, а не падаем
    st.error(f"Не удалось загрузить данные: {e}")
    st.stop()

value = float(now.get("index", 0))
color, label, meaning = zone(value)
d_week = change(hist, 24 * 7)
d_day = change(hist, 24)

st.caption("АЛЬЯНС АЛТЫН · месторождение Джеруй · индекс внешней среды от −5 (риск) до +5 (возможность)")

tab_main, tab_feed, tab_try, tab_how = st.tabs(
    ["Картина дня", "Лента событий", "Оценить новость", "Как это работает"])

# ---- 1. Картина дня
with tab_main:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(
            f"<div style='border-radius:16px;padding:24px;background:{color}14;border:2px solid {color}'>"
            f"<div style='font-size:72px;font-weight:800;line-height:1;color:{color}'>{value:+.1f}</div>"
            f"<div style='font-size:24px;font-weight:700;color:{color};margin-top:8px'>{label}</div>"
            f"<div style='font-size:16px;opacity:.8'>{meaning}</div></div>",
            unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.metric("За сутки", f"{d_day:+.2f}" if d_day is not None else "—")
        m2.metric("За неделю", f"{d_week:+.2f}" if d_week is not None else "—")
        st.caption(f"Новости {now.get('news', 0):+.2f} · показатели {now.get('indicators', 0):+.2f} "
                   f"(вес 60% и 40%). Обновлено: {str(now.get('ts', ''))[:16].replace('T', ' ')} UTC")
    with c2:
        st.markdown("**Индекс по времени**")
        chart = hist.set_index("ts")[["index", "news", "indicators"]].rename(
            columns={"index": "Индекс", "news": "Новости", "indicators": "Показатели"})
        st.line_chart(chart, height=260)

    top = pd.DataFrame(now.get("top_events", []))
    st.markdown("### Из чего сложился индекс")
    if top.empty:
        st.info("Пока нет событий с влиянием на компанию.")
    else:
        down, up = st.columns(2)
        with down:
            st.markdown("**Опустили индекс**")
            for r in top[top["contribution"] < 0].sort_values("contribution").head(5).itertuples():
                st.markdown(f"🔴 **{r.impact:+d}** · {r.title}  \n"
                            f"<span style='opacity:.6'>вклад {r.contribution:+.2f} · "
                            f"{GEO_RU.get(r.geo, r.geo)} · {r.age_h} ч назад</span>",
                            unsafe_allow_html=True)
        with up:
            st.markdown("**Подняли индекс**")
            for r in top[top["contribution"] > 0].sort_values("contribution", ascending=False).head(5).itertuples():
                st.markdown(f"🟢 **{r.impact:+d}** · {r.title}  \n"
                            f"<span style='opacity:.6'>вклад {r.contribution:+.2f} · "
                            f"{GEO_RU.get(r.geo, r.geo)} · {r.age_h} ч назад</span>",
                            unsafe_allow_html=True)

    parts = now.get("indicator_parts", {})
    if parts:
        names = {"gold_usd": "Цена золота", "usd_kgs": "Курс USD/KGS", "weather": "Погода у Джеруя"}
        st.markdown("**Внешние показатели:** " + " · ".join(
            f"{names.get(k, k)} {v:+.2f}" for k, v in parts.items()))

# ---- 2. Лента событий
with tab_feed:
    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1, 1])
    deps = sorted({d for x in df["departments"] if x for d in x.split("; ")})
    dep = f1.selectbox("Подразделение", ["Все"] + deps)
    cat = f2.selectbox("Категория риска", ["Все"] + list(CATS.values()))
    days = f3.selectbox("Период", [1, 3, 7, 30, 365], index=2, format_func=lambda d: f"{d} дн.")
    strong = f4.checkbox("Только сильные (|оценка| ≥ 4)")

    feed = df[df["t"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    if dep != "Все":
        feed = feed[feed["departments"].str.contains(dep, regex=False)]
    if cat != "Все":
        key = [k for k, v in CATS.items() if v == cat][0]
        feed = feed[feed[key] > 0]
    if strong:
        feed = feed[feed["impact"].abs() >= 4]
    feed = feed.reindex(feed["impact"].abs().sort_values(ascending=False, kind="stable").index)

    st.caption(f"Событий: {len(feed)} · сверху самые сильные по модулю влияния")
    for r in feed.head(60).itertuples():
        mark = "🔴" if r.impact <= -4 else "🟠" if r.impact < 0 else "🟢" if r.impact > 0 else "⚪"
        with st.expander(f"{mark} {r.impact:+d} · {r.title[:140]}"):
            cats_txt = ", ".join(f"{v} {getattr(r, k)}" for k, v in CATS.items() if getattr(r, k) > 0)
            st.markdown(f"**Тон:** {r.tone} · **Категории:** {cats_txt or '—'} · "
                        f"**География:** {GEO_RU.get(r.geo, r.geo)}")
            if r.departments:
                st.markdown(f"**Затронуты:** {r.departments.replace('; ', ', ')}")
            st.markdown(f"**Почему:** {r.explanation}")
            if r.link:
                st.markdown(f"[Открыть источник]({r.link}) · {str(r.published)[:16].replace('T', ' ')}")

# ---- 3. Оценить новость
with tab_try:
    st.markdown("Вставьте заголовок любой новости — система оценит её так же, как поток новостей.")
    text = st.text_area("Заголовок или короткий текст новости", height=90,
                        placeholder="Например: Перевал Тоо-Ашуу закрыт из-за снегопада")
    if st.button("Оценить", type="primary"):
        if not text.strip():
            st.warning("Сначала вставьте текст новости.")
        else:
            try:
                import scorer
                r = scorer.score_news(text.strip())
            except Exception as e:
                st.error(f"Оценка недоступна: {e}")
            else:
                c, lab, _ = zone(r["impact"] / 2) if r["relevant"] else ("#6B6253", "Не касается", "")
                a, b = st.columns([1, 3])
                a.markdown(f"<div style='font-size:56px;font-weight:800;color:{c}'>{r['impact']:+d}</div>"
                           f"<div style='color:{c};font-weight:700'>{r['tone']}</div>",
                           unsafe_allow_html=True)
                with b:
                    st.markdown(f"**Почему:** {r['explanation']}")
                    st.bar_chart(pd.Series({v: r[k] for k, v in CATS.items()}, name="Сила 0–5"),
                                 height=200)
                    st.caption("Знак решили: " + {"rule": "правила", "model": "модель Hugging Face",
                                                   "none": "—"}.get(r.get("sign_source", ""), "правила")
                               + (" · модель участвовала" if r.get("model_used") else
                                  " · модель не использовалась, работают правила"))

# ---- 4. Как это работает
with tab_how:
    st.markdown("""
**1. Сбор.** Каждые 15 минут система сама опрашивает Google News и прямые RSS-ленты сайтов
Кыргызстана: запросы по 5 категориям риска, 18 подразделениям и мировому рынку
(золото, ФРС, нефть, санкции). Плюс показатели: цена золота, курс USD/KGS, погода у Джеруя.

**2. Касается ли компании.** Ключевые слова по категориям с весами, близость к руднику
(Джеруй и Талас сильнее, мир слабее), слова-ловушки отсекают ложные совпадения.

**3. Оценка события −5…+5.** Знак на 60% решают правила (фразы-сигналы), на 40% — модель
тональности Hugging Face. Сила — по категориям, числам (магнитуда, %, мороз), масштабу,
факту или плану. Каждая оценка объясняется словами.

**4. Индекс.** Взвешенное среднее событий: свежие весят больше, старые затухают; одно событие
из многих изданий считается один раз; надёжные издания и новости ближе к руднику — сильнее.
Итог = 60% новости + 40% внешние показатели.

**5. Проверка.** Ручная разметка выборки новостей и метрики точности; тесты на правилах.

Вся логика — наш код. Без моделей система продолжает работать на правилах.
""")
