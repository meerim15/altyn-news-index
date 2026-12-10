
 
import html
import io
import json
import os
import time
from datetime import datetime, timezone
 
import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
 
import build_index as bi
from scorer import CATEGORIES, DEPARTMENTS
 
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_RAW = os.environ.get(
    "DATA_URL", "https://raw.githubusercontent.com/meerim15/altyn-news-index/main"
)
FILES = ["scored.csv", "index_history.csv", "indicators.csv", "index_now.json"]
CACHE_TTL = 600  # секунд: чаще 10 минут на GitHub не ходим
 
# ---------- Дизайн-система компании (цвета и шрифт с alliance-altyn.kg) ----------
C = {
    "yellow": "#fcb018",     # button-primary
    "orange": "#ff760d",     # акцент, text-accent
    "text": "#121212",       # text-primary
    "text2": "#646464",      # text-secondary
    "text3": "#cbcbcb",
    "surface": "#f4f4f4",    # background-surface-1
    "border": "#e9e9e9",
    "dark": "#121212",       # background-inverted
    "green": "#00a53d",      # base-green
    "red": "#e82d37",        # text-error
    "blue": "#0073ff",
    "light_yellow": "#ffecc5",
}
FONT = "Onest, sans-serif"
 
CAT_RU = {
    "economic": "Экономический",
    "political": "Политический",
    "social": "Социальный",
    "technological": "Технологический",
    "natural": "Природный",
}
GEO_RU = {"talas": "Талас", "kg": "Кыргызстан", "region": "Регион", "world": "Мир"}
 
# ---------- Загрузка данных ----------
 
_cache = {"t": 0, "data": None, "source": ""}
 
 
def _read(name: str, raw: bytes):
    if name.endswith(".json"):
        return json.loads(raw.decode("utf-8"))
    return pd.read_csv(io.BytesIO(raw), dtype=str).fillna("")
 
 
def load_data(force: bool = False):
    """Сначала GitHub, при ошибке — локальные файлы. Результат кешируется."""
    if not force and _cache["data"] is not None and time.time() - _cache["t"] < CACHE_TTL:
        return _cache["data"], _cache["source"]
 
    data, from_github = {}, True
    for name in FILES:
        try:
            r = requests.get(f"{REPO_RAW}/{name}", timeout=20)
            r.raise_for_status()
            data[name] = _read(name, r.content)
        except Exception:
            from_github = False
            path = os.path.join(HERE, name)
            if os.path.exists(path):
                with open(path, "rb") as f:
                    data[name] = _read(name, f.read())
            elif _cache["data"] is not None:
                data[name] = _cache["data"][name]  # последняя удачная загрузка
            else:
                data[name] = {} if name.endswith(".json") else pd.DataFrame()
 
    source = "GitHub" if from_github else "локальная копия (GitHub недоступен)"
    _cache.update(t=time.time(), data=data, source=source)
    return data, source
 
 
# ---------- Расчёты ----------
 
 
def level(v: float):
    """Словесная оценка значения индекса и его цвет."""
    if v <= -3:
        return "Высокий риск", C["red"]
    if v <= -1:
        return "Повышенный риск", C["orange"]
    if v < 1:
        return "Нейтрально", C["text2"]
    if v < 3:
        return "Благоприятно", C["green"]
    return "Очень благоприятно", C["green"]
 
 
def prepared_news(scored: pd.DataFrame) -> pd.DataFrame:
    if scored.empty:
        return scored
    return bi.prepare(scored)
 
 
def contributions(df: pd.DataFrame):
    now = pd.Timestamp.now(tz="UTC").floor("h")
    score, d = bi.news_score(df, now)
    return score, d
 
 
def department_table(df: pd.DataFrame) -> pd.DataFrame:
    """Индекс по каждому подразделению: та же формула, только по его новостям."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    rows = []
    for dep in DEPARTMENTS:
        sub = df[df["departments"].str.contains(dep, regex=False)] if len(df) else df
        score, d = bi.news_score(sub, now) if len(sub) else (0.0, sub)
        top = ""
        if len(d):
            top = d.loc[d["contribution"].abs().idxmax(), "title"]
        rows.append({"Подразделение": dep, "Индекс": round(score, 2),
                     "Событий за 30 дней": len(d), "Главное событие": top})
    return pd.DataFrame(rows).sort_values("Индекс").reset_index(drop=True)
 
 
# ---------- Графики ----------
 
LAYOUT = dict(
    font=dict(family=FONT, color=C["text"], size=13),
    paper_bgcolor="white",
    plot_bgcolor="white",
    margin=dict(l=10, r=10, t=40, b=10),
    hoverlabel=dict(font_family=FONT),
)
 
 
def fig_history(hist: pd.DataFrame):
    fig = go.Figure()
    if hist.empty:
        return fig.update_layout(**LAYOUT, title="Нет данных истории")
    h = hist.copy()
    h["ts"] = pd.to_datetime(h["ts"], utc=True).dt.tz_convert("Asia/Bishkek")
    for c in ("index", "news", "indicators"):
        h[c] = pd.to_numeric(h[c], errors="coerce")
    # зоны риска фоном
    for y0, y1, col in ((-5, -3, C["red"]), (-3, -1, C["orange"]), (1, 5, C["green"])):
        fig.add_hrect(y0=y0, y1=y1, fillcolor=col, opacity=0.06, line_width=0)
    fig.add_hline(y=0, line_color=C["text3"], line_width=1)
    fig.add_trace(go.Scatter(x=h["ts"], y=h["news"], name="Новости",
                             line=dict(color=C["yellow"], width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=h["ts"], y=h["indicators"], name="Индикаторы",
                             line=dict(color=C["text2"], width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=h["ts"], y=h["index"], name="Итоговый индекс",
                             line=dict(color=C["orange"], width=3)))
    fig.update_layout(**LAYOUT, title="Индекс за 14 дней (время Бишкека)",
                      yaxis=dict(range=[-5, 5], gridcolor=C["border"], zeroline=False),
                      xaxis=dict(gridcolor=C["border"]),
                      legend=dict(orientation="h", y=-0.15), height=420)
    return fig
 
 
def fig_contrib(d: pd.DataFrame, n: int = 12):
    fig = go.Figure()
    if d is None or d.empty:
        return fig.update_layout(**LAYOUT, title="Нет событий в окне 30 дней")
    top = d.reindex(d["contribution"].abs().sort_values(ascending=False).index).head(n)
    top = top.iloc[::-1]
    labels = [t if len(t) < 70 else t[:67] + "…" for t in top["title"]]
    colors = [C["green"] if v > 0 else C["red"] for v in top["contribution"]]
    fig.add_trace(go.Bar(x=top["contribution"], y=labels, orientation="h",
                         marker_color=colors,
                         customdata=np.stack([top["impact"], top["cat"].map(CAT_RU),
                                              top["age_h"].round()], axis=1),
                         hovertemplate="%{y}<br>вклад %{x:.3f}<br>влияние %{customdata[0]}"
                                       "<br>%{customdata[1]}, %{customdata[2]} ч назад<extra></extra>"))
    fig.update_layout(**LAYOUT, title="Какие события сильнее всего двигают индекс",
                      height=max(360, 34 * len(top)), xaxis=dict(gridcolor=C["border"]),
                      yaxis=dict(automargin=True))
    return fig
 
 
def fig_departments(t: pd.DataFrame):
    fig = go.Figure()
    if t.empty:
        return fig
    t = t.iloc[::-1]
    colors = [level(v)[1] for v in t["Индекс"]]
    fig.add_trace(go.Bar(x=t["Индекс"], y=t["Подразделение"], orientation="h",
                         marker_color=colors, text=t["Индекс"], textposition="outside",
                         hovertemplate="%{y}<br>индекс %{x}<extra></extra>"))
    fig.update_layout(**LAYOUT, title="Индекс по подразделениям", height=620,
                      xaxis=dict(range=[-5.5, 5.5], gridcolor=C["border"]),
                      yaxis=dict(automargin=True))
    return fig
 
 
def fig_indicators(ind: pd.DataFrame):
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Золото, USD за унцию", "Курс USD/KGS",
                                        "Погода у рудника: ветер, м/с"))
    if ind.empty:
        return fig.update_layout(**LAYOUT)
    d = ind.copy()
    d["ts"] = pd.to_datetime(d["ts"], utc=True, errors="coerce").dt.tz_convert("Asia/Bishkek")
    for col, row, color in (("gold_usd", 1, C["yellow"]), ("usd_kgs", 2, C["orange"]),
                            ("wind_ms", 3, C["blue"])):
        fig.add_trace(go.Scatter(x=d["ts"], y=pd.to_numeric(d[col], errors="coerce"),
                                 mode="lines+markers", line=dict(color=color, width=2),
                                 name=col, showlegend=False), row=row, col=1)
    fig.update_layout(**LAYOUT, height=620)
    fig.update_xaxes(gridcolor=C["border"])
    fig.update_yaxes(gridcolor=C["border"])
    return fig
 
 
# ---------- HTML-блоки ----------
 
 
def kpi_html(now_json: dict, ind: pd.DataFrame, scored: pd.DataFrame, source: str) -> str:
    v = float(now_json.get("index", 0) or 0)
    news = float(now_json.get("news", 0) or 0)
    indic = float(now_json.get("indicators", 0) or 0)
    name, color = level(v)
    ts = now_json.get("ts", "")
    try:
        ts = pd.Timestamp(ts).tz_convert("Asia/Bishkek").strftime("%d.%m.%Y %H:%M")
    except Exception:
        pass
 
    gold = usd = "—"
    if not ind.empty:
        g = pd.to_numeric(ind["gold_usd"], errors="coerce").dropna()
        u = pd.to_numeric(ind["usd_kgs"], errors="coerce").dropna()
        gold = f"{g.iloc[-1]:,.0f}".replace(",", " ") if len(g) else "—"
        usd = f"{u.iloc[-1]:.2f}" if len(u) else "—"
 
    day = 0
    if not scored.empty:
        t = pd.to_datetime(scored["published"], utc=True, errors="coerce")
        rel = scored["relevant"].astype(str) == "True"
        day = int(((datetime.now(timezone.utc) - t).dt.total_seconds() < 86400)[rel].sum())
 
    def card(title, value, sub="", accent=False):
        cls = "kpi kpi-main" if accent else "kpi"
        return (f'<div class="{cls}"><div class="kpi-t">{title}</div>'
                f'<div class="kpi-v">{value}</div><div class="kpi-s">{sub}</div></div>')
 
    main = (f'<div class="kpi kpi-main" style="border-color:{color}">'
            f'<div class="kpi-t">Индекс сейчас</div>'
            f'<div class="kpi-v" style="color:{color}">{v:+.2f}</div>'
            f'<div class="kpi-s" style="color:{color};font-weight:600">{name}</div></div>')
    return (
        f'<div class="kpi-row">{main}'
        + card("Новостная часть", f"{news:+.2f}", "вес 60%")
        + card("Индикаторы", f"{indic:+.2f}", "вес 40%")
        + card("Золото", gold, "USD за унцию")
        + card("USD/KGS", usd, "курс")
        + card("Новостей о компании", str(day), "за 24 часа")
        + f'</div><div class="meta">Обновлено: {ts} · Источник данных: {source}</div>'
    )
 
 
# ---------- Лента новостей ----------
 
 
def news_feed(scored: pd.DataFrame, dep: str, cat: str, days: int, min_abs: int, query: str):
    if scored.empty:
        return '<div class="meta">Нет данных.</div>'
    d = scored[scored["relevant"].astype(str) == "True"].copy()
    d["impact_n"] = pd.to_numeric(d["impact"], errors="coerce").fillna(0)
    d["t"] = pd.to_datetime(d["published"], utc=True, errors="coerce")
    d = d[d["t"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    d = d[d["impact_n"].abs() >= min_abs]
    if dep and dep != "Все":
        d = d[d["departments"].str.contains(dep, regex=False)]
    if cat and cat != "Все":
        key = [k for k, v in CAT_RU.items() if v == cat][0]
        d = d[pd.to_numeric(d[key], errors="coerce").fillna(0) > 0]
    if query:
        d = d[d["title"].str.contains(query, case=False, regex=False)]
    d = d.sort_values(["impact_n", "t"], key=lambda s: s.abs() if s.name == "impact_n" else s,
                      ascending=[False, False]).head(300)
 
    if d.empty:
        return '<div class="meta">Нет новостей под выбранные фильтры.</div>'
 
    def esc(x):
        return html.escape(str(x))
 
    rows = []
    for _, r in d.iterrows():
        v = int(r["impact_n"])
        col = C["green"] if v > 0 else C["red"] if v < 0 else C["text2"]
        deps = "<br>".join(esc(x) for x in r["departments"].split("; ") if x)
        rows.append(
            f'<tr><td class="imp" style="color:{col}">{v:+d}</td>'
            f'<td class="dt">{r["t"].tz_convert("Asia/Bishkek").strftime("%d.%m %H:%M")}</td>'
            f'<td><a href="{esc(r["link"])}" target="_blank">{esc(r["title"])}</a>'
            f'<div class="why">{esc(r["explanation"])}</div></td>'
            f'<td class="dep">{deps or "—"}</td>'
            f'<td class="dt">{GEO_RU.get(r["geo"], "—")}</td></tr>')
    return (f'<div class="meta">Показано: {len(d)}</div><table class="feed">'
            '<thead><tr><th>Влияние</th><th>Дата</th><th>Новость и объяснение</th>'
            '<th>Подразделения</th><th>География</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table>")
 
 
# ---------- Методика ----------
 
 
def method_md() -> str:
    cat = "\n".join(f"| {CAT_RU[k]} | {w:.2f} | {bi.HALF_H[k]} ч |" for k, w in bi.CAT_W.items())
    geo = ", ".join(f"{GEO_RU[k]} {v}" for k, v in bi.GEO_W.items())
    return f"""
### Как считается индекс
 
**1. Оценка каждой новости.** Правила (ключевые слова и фразы-сигналы) дают категорию риска 0–5,
знак и силу влияния −5…+5 и затронутые подразделения. Модели Hugging Face помогают с тональностью
и подбором подразделений (60% правила + 40% модель). Если модели недоступны, работает только правило.
 
**2. Вес новости** = надёжность издания × вес категории × вес географии × бонус за число изданий ×
затухание по времени `2^(−возраст / период полураспада)`.
 
| Категория | Вес | Период полураспада |
|---|---|---|
{cat}
 
География: {geo}. Одно событие из нескольких изданий учитывается один раз.
 
**3. Новостная часть** = Σ(вес × влияние) / (Σ веса + {bi.K}). Если за последние {bi.FLOOR_H} ч было
событие с влиянием −5, индекс не поднимается выше {bi.FLOOR}.
 
**4. Индикаторы**: отклонение цены золота (рост — хорошо) и курса USD/KGS (рост — плохо) от среднего
за 90 дней, плюс непогода у рудника.
 
**5. Итог** = {bi.W_NEWS} × новости + {bi.W_IND} × индикаторы, в пределах −5…+5.
 
Если GitHub или внешний источник недоступен, дашборд показывает последние сохранённые данные.
"""
 
 
# ---------- Интерфейс ----------
 
CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Onest:wght@400;500;600;700&display=swap');
.gradio-container {{ font-family: {FONT} !important; max-width: 1400px !important; }}
.header {{ background:{C['dark']}; color:#fff; padding:22px 28px; border-radius:16px;
          display:flex; justify-content:space-between; align-items:center; }}
.header h1 {{ margin:0; font-size:26px; font-weight:700; color:#fff; }}
.header p {{ margin:4px 0 0; color:{C['text3']}; font-size:14px; }}
.header .tag {{ background:{C['yellow']}; color:{C['text']}; padding:6px 14px;
               border-radius:999px; font-weight:600; font-size:13px; }}
.kpi-row {{ display:grid; grid-template-columns: 1.4fr repeat(5, 1fr); gap:12px; }}
.kpi {{ background:{C['surface']}; border-radius:14px; padding:16px 18px;
       border:2px solid transparent; }}
.kpi-main {{ background:#fff; }}
.kpi-t {{ color:{C['text2']}; font-size:13px; }}
.kpi-v {{ font-size:28px; font-weight:700; margin-top:4px; color:{C['text']}; }}
.kpi-main .kpi-v {{ font-size:40px; }}
.kpi-s {{ color:{C['text2']}; font-size:12px; margin-top:2px; }}
.meta {{ color:{C['text2']}; font-size:12px; margin-top:8px; }}
.feed {{ width:100%; border-collapse:collapse; font-size:14px; border:none !important; }}
.feed th, .feed td {{ border-left:none !important; border-right:none !important; border-top:none !important; }}
.feed th {{ text-align:left; color:{C['text2']}; font-weight:500; font-size:12px;
           padding:10px 8px; border-bottom:2px solid {C['border']}; background:#fff; }}
.feed td {{ padding:12px 8px; border-bottom:1px solid {C['border']}; vertical-align:top; }}
.feed tr:hover td {{ background:{C['surface']}; }}
.feed .imp {{ font-weight:700; font-size:18px; width:70px; text-align:center; }}
.feed .dt {{ color:{C['text2']}; white-space:nowrap; font-size:13px; }}
.feed .dep {{ font-size:12px; color:{C['text2']}; width:24%; }}
.feed .why {{ color:{C['text2']}; font-size:12px; margin-top:4px; }}
.feed a {{ color:{C['text']}; text-decoration:none; font-weight:500; }}
.feed a:hover {{ color:{C['orange']}; }}
button.primary {{ background:{C['yellow']} !important; color:{C['text']} !important;
                 border:none !important; }}
button.primary:hover {{ background:#f0990f !important; }}
.tab-nav button.selected, button[role="tab"][aria-selected="true"] {{
    color:{C['orange']} !important; border-color:{C['orange']} !important; }}
@media (max-width: 900px) {{ .kpi-row {{ grid-template-columns: repeat(2, 1fr); }} }}
"""
 
THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#fff8e8", c100="#ffecc5", c200="#fedc8f", c300="#fdc95a", c400="#fcb018",
        c500="#f0990f", c600="#f08811", c700="#ff760d", c800="#ee5306", c900="#e64f09",
        c950="#b33d05"),
    neutral_hue="gray",
    font=[gr.themes.GoogleFont("Onest"), "sans-serif"],
    radius_size="lg",
)
 
 
def refresh(force=True):
    data, source = load_data(force)
    scored = data["scored.csv"]
    df = prepared_news(scored)
    _, d = contributions(df)
    deps = department_table(df)
    return (
        kpi_html(data["index_now.json"], data["indicators.csv"], scored, source),
        fig_history(data["index_history.csv"]),
        fig_contrib(d),
        fig_departments(deps),
        deps,
        fig_indicators(data["indicators.csv"]),
    )
 
 
def feed(dep, cat, days, min_abs, query):
    data, _ = load_data()
    return news_feed(data["scored.csv"], dep, cat, int(days), int(min_abs), query or "")
 
 
with gr.Blocks(title="Индекс влияния внешней среды — Альянс Алтын") as demo:
    gr.HTML(
        '<div class="header"><div><h1>Индекс влияния внешней среды</h1>'
        '<p>Альянс Алтын · месторождение Джеруй, Таласская область</p></div>'
        '<span class="tag">шкала −5 … +5</span></div>'
    )
    with gr.Row():
        kpi = gr.HTML()
    with gr.Row():
        btn = gr.Button("Обновить данные", variant="primary", scale=0, min_width=220)
 
    with gr.Tabs():
        with gr.Tab("Индекс"):
            p_hist = gr.Plot(show_label=False)
            p_contrib = gr.Plot(show_label=False)
 
        with gr.Tab("Лента новостей"):
            with gr.Row():
                f_dep = gr.Dropdown(["Все", *DEPARTMENTS], value="Все", label="Подразделение")
                f_cat = gr.Dropdown(["Все", *CAT_RU.values()], value="Все", label="Категория риска")
                f_days = gr.Slider(1, 30, value=7, step=1, label="За сколько дней")
                f_min = gr.Slider(0, 5, value=1, step=1, label="Сила влияния не меньше")
            f_q = gr.Textbox(label="Поиск по заголовку", placeholder="например: перевал, золото, лицензия")
            t_feed = gr.HTML()
 
        with gr.Tab("Подразделения"):
            p_dep = gr.Plot(show_label=False)
            t_dep = gr.Dataframe(wrap=True, interactive=False)
 
        with gr.Tab("Индикаторы"):
            p_ind = gr.Plot(show_label=False)
 
        with gr.Tab("Методика"):
            gr.Markdown(method_md())
 
    outs = [kpi, p_hist, p_contrib, p_dep, t_dep, p_ind]
    filters = [f_dep, f_cat, f_days, f_min, f_q]
 
    demo.load(lambda: refresh(False), outputs=outs)
    demo.load(feed, inputs=filters, outputs=t_feed)
    btn.click(refresh, outputs=outs).then(feed, inputs=filters, outputs=t_feed)
    for f in filters:
        f.change(feed, inputs=filters, outputs=t_feed)
 
 
if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)