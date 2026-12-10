"""
Дашборд «Индекс влияния внешней среды» — «Альянс Алтын».

Данные берутся из репозитория GitHub (их туда каждые 15 минут кладёт робот).
Если GitHub недоступен, используются локальные файлы рядом с app.py.

Вкладки: Главное (вывод для руководителя), Индекс, Лента новостей, Подразделения,
Индикаторы, Проверить новость (наша модель), Статистика кейса, Как это работает, Методика.

Запуск у себя:
    pip install -r requirements-app.txt
    python app.py           -> откроется http://127.0.0.1:7860

Hugging Face Space: app.py + build_index.py + dedup.py + scorer.py + requirements.txt
(это requirements-app.txt под именем requirements.txt).
"""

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
import scorer as scorer_mod
from scorer import CATEGORIES, DEPARTMENTS

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_RAW = os.environ.get(
    "DATA_URL", "https://raw.githubusercontent.com/meerim15/altyn-news-index/main"
)
FILES = ["scored.csv", "index_history.csv", "indicators.csv", "index_now.json", "forecast.json"]
OPTIONAL = ["metrics.json"]  # появится после ручной разметки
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

    for name in OPTIONAL:
        try:
            r = requests.get(f"{REPO_RAW}/{name}", timeout=10)
            data[name] = r.json() if r.ok else {}
        except Exception:
            path = os.path.join(HERE, name)
            data[name] = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}

    source = "GitHub" if from_github else "локальная копия (GitHub недоступен)"
    _cache.update(t=time.time(), data=data, source=source)
    return data, source


# ---------- Расчёты ----------


ZONES = [  # (нижняя граница, название, цвет, что значит для бизнеса)
    (1.0, "Благоприятно", C["green"], "внешняя среда работает на компанию"),
    (-1.0, "Нейтрально", C["text2"], "существенных внешних рисков нет"),
    (-2.5, "Требует внимания", C["orange"], "профильным службам стоит посмотреть главные события"),
    (-99, "Риск", C["red"], "нужна реакция руководства"),
]


def zone(v: float):
    for lo, name, color, meaning in ZONES:
        if v >= lo:
            return name, color, meaning
    return ZONES[-1][1:]


def level(v: float):
    """Словесная оценка значения индекса и его цвет."""
    name, color, _ = zone(v)
    return name, color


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


def fig_forecast(fc: dict):
    """История индекса по дням и прогноз на 14 дней с 80% интервалом."""
    fig = go.Figure()
    if not fc or not fc.get("history"):
        return fig.update_layout(**LAYOUT, title="Прогноз появится после первого расчёта")
    h = pd.DataFrame(fc["history"])
    h = h[pd.to_datetime(h["date"]) >= pd.to_datetime(h["date"]).max() - pd.Timedelta(days=60)]
    fig.add_hline(y=0, line_color=C["text3"], line_width=1)
    fig.add_trace(go.Scatter(x=h["date"], y=h["value"], name="Индекс по дням", mode="lines",
                             line=dict(color=C["orange"], width=2.5)))
    if fc.get("forecast"):
        f = pd.DataFrame(fc["forecast"])
        start = {"date": h["date"].iloc[-1], "value": h["value"].iloc[-1],
                 "low": h["value"].iloc[-1], "high": h["value"].iloc[-1]}
        f = pd.concat([pd.DataFrame([start]), f], ignore_index=True)
        fig.add_trace(go.Scatter(x=list(f["date"]) + list(f["date"][::-1]),
                                 y=list(f["high"]) + list(f["low"][::-1]), fill="toself",
                                 fillcolor="rgba(252,176,24,0.25)", line=dict(width=0),
                                 name="80% интервал", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f["date"], y=f["value"], name="Прогноз", mode="lines",
                                 line=dict(color=C["orange"], width=2.5, dash="dash")))
    fig.update_layout(**LAYOUT, title="Индекс по дням (60 дней) и прогноз на 14 дней", height=420,
                      yaxis=dict(gridcolor=C["border"], zeroline=False),
                      xaxis=dict(gridcolor=C["border"]), legend=dict(orientation="h", y=-0.15))
    return fig


def forecast_md(fc: dict) -> str:
    if not fc:
        return "Прогноз ещё не рассчитан."
    if fc.get("status") != "ok":
        return fc.get("note", "Прогноз ещё не рассчитан.")
    bt = fc.get("backtest", {})
    txt = (f"**{fc['summary']}**\n\nМодель: {fc['method']} — собственная, по истории "
           f"{fc['history_days']} дн. Обычный уровень индекса {fc['mean_level']:+.2f}, "
           f"доля отклонения, которая сохраняется на следующий день, {fc['persistence']:.2f}.")
    if bt.get("origins"):
        txt += (f"\n\n**Проверка на истории:** прогноз на {bt['horizon_days']} дн. ошибается в среднем на "
                f"{bt['mae_model']:.2f} балла, наивный «как сегодня» — на {bt['mae_naive']:.2f} "
                f"({bt['better_than_naive_pct']:+.1f}% точности).")
    txt += ("\n\nПрогноз не знает о событиях, которых ещё не было в новостях (землетрясение, "
            "решение правительства), поэтому показан с интервалом.")
    return txt


MARKETS = {"Кыргызстан и регион": {"talas", "kg", "region"}, "Мир": {"world"}}


def market_frames(df: pd.DataFrame, days: int = 30):
    """Новостной индекс по дням отдельно для местных и мировых новостей."""
    now = pd.Timestamp.now(tz="UTC").normalize()
    out = {}
    for name, geos in MARKETS.items():
        sub = df[df["geo"].isin(geos)] if len(df) else df
        out[name] = (bi.daily_index(sub, None, now - pd.Timedelta(days=days), now + pd.Timedelta(days=1))
                     if len(sub) else pd.DataFrame(columns=["day", "news", "events"]))
    return out


def fig_markets(frames: dict):
    fig = go.Figure()
    fig.add_hline(y=0, line_color=C["text3"], line_width=1)
    for (name, d), color in zip(frames.items(), (C["blue"], C["text"])):
        if len(d):
            fig.add_trace(go.Scatter(x=d["day"], y=d["news"], name=name, line=dict(color=color, width=2.5)))
    fig.update_layout(**LAYOUT, title="Новостной индекс по рынкам за 30 дней", height=380,
                      yaxis=dict(gridcolor=C["border"], zeroline=False),
                      xaxis=dict(gridcolor=C["border"]), legend=dict(orientation="h", y=-0.18))
    return fig


def markets_md(df: pd.DataFrame, frames: dict) -> str:
    if df.empty:
        return "Нет данных."
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)
    d = df[df["t"] >= since]
    parts = []
    for name, geos in MARKETS.items():
        m = d[d["geo"].isin(geos)]
        if m.empty:
            parts.append(f"**{name}.** Событий за 30 дней нет.")
            continue
        neg, pos = m[m["impact"] < 0], m[m["impact"] > 0]
        risk_w = {CAT_RU[c]: float(m.loc[pd.to_numeric(m[c], errors="coerce").fillna(0) > 0, "impact"]
                                   .clip(upper=0).abs().sum()) for c in CAT_RU}
        tot = sum(risk_w.values())
        top = ", ".join(f"{k.lower()} {v / tot:.0%}" for k, v in sorted(risk_w.items(), key=lambda kv: -kv[1])[:2]
                        if v) if tot else "—"
        f = frames[name]
        trend = ""
        if len(f) >= 2:
            delta = f["news"].iloc[-1] - f["news"].iloc[0]
            trend = (f" Новостной индекс сейчас {f['news'].iloc[-1]:+.2f} "
                     f"({'хуже, чем' if delta < -0.2 else 'лучше, чем' if delta > 0.2 else 'примерно как'} "
                     f"месяц назад).")
        worst = "".join(f"\n- {int(r.impact):+d} · {html.escape(r.title[:110])}"
                        for r in neg.sort_values("impact").head(3).itertuples())
        best = "".join(f"\n- {int(r.impact):+d} · {html.escape(r.title[:110])}"
                       for r in pos.sort_values("impact", ascending=False).head(2).itertuples())
        parts.append(f"**{name}:** {len(m)} событий, рисков {len(neg)}, возможностей {len(pos)}, "
                     f"средняя оценка {m['impact'].mean():+.2f}.{trend} Откуда риски: {top}.{worst}{best}")
    kg, w = frames["Кыргызстан и регион"], frames["Мир"]
    if len(kg) and len(w):
        driver = "местные события" if kg["news"].mean() < w["news"].mean() else "мировые события"
        parts.append(f"**Итог:** за 30 дней сильнее на компанию давили {driver}.")
    return "\n\n".join(parts)


def score_one(text: str):
    """Оценка любой новости, вставленной вручную, — как в потоке новостей."""
    if not text or not text.strip():
        return "Вставьте заголовок или короткий текст новости."
    from scorer import score_news
    r = score_news(text.strip())
    v = r["impact"]
    col = C["green"] if v > 0 else C["red"] if v < 0 else C["text2"]
    cats = " · ".join(f"{CAT_RU[c]} {r[c]}" for c in CAT_RU if r[c])
    src = {"rule": "правила", "model": "модель Hugging Face"}.get(r.get("sign_source"), "—")
    return (f'<div class="kpi kpi-main" style="border-color:{col}">'
            f'<div class="kpi-t">Оценка влияния</div>'
            f'<div class="kpi-v" style="color:{col}">{v:+d}</div>'
            f'<div class="kpi-s" style="color:{col};font-weight:600">{html.escape(r["tone"])}'
            f'{" · не касается компании" if not r["relevant"] else ""}</div></div>'
            f'<div class="meta" style="font-size:14px;margin-top:12px">'
            f'<b>Категории:</b> {cats or "—"}<br><b>Почему:</b> {html.escape(r["explanation"])}<br>'
            f'<b>Знак решили:</b> {src}{" · модель участвовала" if r.get("model_used") else ""}</div>')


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


# ---------- Главное (для руководителя) ----------

DEP_SHORT = {
    "Рудник (карьер и подземная добыча)": "Рудник",
    "Золотоизвлекательная фабрика (ЗИФ)": "ЗИФ",
    "Связи с государством и общественностью (GR и PR)": "GR и PR",
    "Вахтовый посёлок и административно-хозяйственная часть": "Вахтовый посёлок",
    "Управление дата-аналитики, инноваций и методологии": "Дата-аналитика",
    "Охрана труда и промышленная безопасность": "Охрана труда",
    "Дирекция по техническому состоянию активов": "Техсостояние активов",
}


def change(hist: pd.DataFrame, hours: int):
    if hist is None or hist.empty:
        return None
    h = hist.copy()
    h["ts"] = pd.to_datetime(h["ts"], utc=True)
    h["index"] = pd.to_numeric(h["index"], errors="coerce")
    last = h.iloc[-1]
    old = h[h["ts"] <= last["ts"] - pd.Timedelta(hours=hours)]
    return None if old.empty else float(last["index"] - old.iloc[-1]["index"])


def _arrow(x):
    if x is None:
        return '<span class="chg">нет данных</span>'
    col = C["green"] if x > 0.05 else C["red"] if x < -0.05 else C["text2"]
    sign = "▲" if x > 0.05 else "▼" if x < -0.05 else "●"
    return f'<span class="chg" style="color:{col}">{sign} {x:+.2f}</span>'


def _event_card(r, kind):
    col = C["red"] if kind == "risk" else C["green"]
    deps = ", ".join(DEP_SHORT.get(x, x) for x in str(r.get("departments", "")).split("; ") if x)
    when = f'{int(r["age_h"])} ч назад' if pd.notna(r.get("age_h")) else ""
    return (f'<div class="ev" style="border-left-color:{col}">'
            f'<div class="ev-h"><b style="color:{col}">{int(r["impact"]):+d}</b> · {html.escape(str(r["title"]))}</div>'
            f'<div class="ev-s">{CAT_RU.get(r.get("cat"), "")} · {GEO_RU.get(r.get("geo"), "")} · {when}'
            f'{(" · затронуты: " + html.escape(deps)) if deps else ""}</div></div>')


def summary_html(now_json: dict, hist: pd.DataFrame, d: pd.DataFrame, deps: pd.DataFrame) -> str:
    v = float(now_json.get("index", 0) or 0)
    name, color, meaning = zone(v)
    d_day, d_week = change(hist, 24), change(hist, 24 * 7)

    risks = d[d["contribution"] < 0].sort_values("contribution").head(3) if len(d) else d
    opps = d[d["contribution"] > 0].sort_values("contribution", ascending=False).head(3) if len(d) else d

    # короткий вывод обычными словами
    parts = [f"Индекс внешней среды сейчас <b>{v:+.1f}</b> из диапазона от −5 до +5 — "
             f"<b style='color:{color}'>{name.lower()}</b>: {meaning}."]
    if len(risks):
        parts.append(f"Сильнее всего индекс тянет вниз: «{html.escape(risks.iloc[0]['title'][:110])}».")
    if len(opps):
        parts.append(f"Поддерживает: «{html.escape(opps.iloc[0]['title'][:110])}».")
    if d_week is not None:
        trend = "улучшилась" if d_week > 0.1 else "ухудшилась" if d_week < -0.1 else "почти не изменилась"
        parts.append(f"За неделю обстановка {trend} ({d_week:+.2f}).")
    attention = deps[deps["Индекс"] <= -1].head(5) if len(deps) else deps
    if len(attention):
        names = ", ".join(DEP_SHORT.get(x, x) for x in attention["Подразделение"])
        parts.append(f"Внимание подразделениям: {html.escape(names)}.")

    big = (f'<div class="big" style="border-color:{color};background:{color}0f">'
           f'<div class="big-v" style="color:{color}">{v:+.1f}</div>'
           f'<div class="big-n" style="color:{color}">{name}</div>'
           f'<div class="big-m">{meaning}</div>'
           f'<div class="big-c">за сутки {_arrow(d_day)} &nbsp; за неделю {_arrow(d_week)}</div></div>')
    scale = "".join(f'<span style="background:{c}">{n}</span>' for _, n, c, _ in reversed(ZONES))

    risk_html = "".join(_event_card(r, "risk") for _, r in risks.iterrows()) or '<div class="meta">Значимых рисков нет.</div>'
    opp_html = "".join(_event_card(r, "opp") for _, r in opps.iterrows()) or '<div class="meta">Значимых возможностей нет.</div>'

    dep_rows = ""
    for _, r in attention.iterrows():
        col = level(r["Индекс"])[1]
        dep_rows += (f'<tr><td>{html.escape(r["Подразделение"])}</td>'
                     f'<td style="color:{col};font-weight:700">{r["Индекс"]:+.1f}</td>'
                     f'<td class="ev-s">{html.escape(str(r["Главное событие"])[:120])}</td></tr>')
    dep_html = (f'<table class="feed"><thead><tr><th>Подразделение</th><th>Индекс</th>'
                f'<th>Почему</th></tr></thead><tbody>{dep_rows}</tbody></table>'
                if dep_rows else '<div class="meta">Ни у одного подразделения индекс не ниже −1.</div>')

    return (f'<div class="sum-top">{big}<div class="sum-txt"><h3>Вывод на сегодня</h3>'
            f'<p>{" ".join(parts)}</p><div class="scale">{scale}</div>'
            f'<div class="meta">Шкала: ниже −2,5 риск · от −2,5 до −1 требует внимания · '
            f'от −1 до +1 нейтрально · выше +1 благоприятно</div></div></div>'
            f'<div class="two"><div><h3>Главные риски</h3>{risk_html}</div>'
            f'<div><h3>Главные возможности</h3>{opp_html}</div></div>'
            f'<h3>Кому обратить внимание</h3>{dep_html}')


# ---------- Проверить новость (модель) ----------

EXAMPLES = [
    "Перевал Тоо-Ашуу закрыт из-за снегопада и лавинной опасности",
    "Цена золота обновила исторический максимум на фоне снижения ставки ФРС",
    "Жители Таласской области вышли на митинг против работы рудника",
    "Нацбанк повысил учетную ставку, курс доллара вырос",
    "На месторождении Джеруй завершён плановый ремонт оборудования ЗИФ",
    "Сборная Кыргызстана завоевала золотую медаль на чемпионате Азии",
]


def try_news(text: str):
    text = (text or "").strip()
    if not text:
        return '<div class="meta">Вставьте заголовок или короткий текст новости.</div>', go.Figure()
    try:
        r = scorer_mod.score_news(text)
    except Exception as e:
        return f'<div class="meta">Оценка недоступна: {html.escape(str(e))}</div>', go.Figure()

    imp = int(r["impact"])
    if not r["relevant"]:
        name, color, meaning = "Не касается компании", C["text2"], "система не нашла связи с рисками «Альянс Алтын»"
    else:
        color = C["green"] if imp > 0 else C["red"] if imp < 0 else C["text2"]
        name = "Возможность" if imp > 0 else "Риск" if imp < 0 else "Нейтрально"
        meaning = {5: "очень сильное", 4: "сильное", 3: "заметное", 2: "умеренное",
                   1: "слабое", 0: "без явного"}[abs(imp)] + " влияние на компанию"
    src = {"rule": "правила (ключевые фразы)", "model": "модель тональности Hugging Face",
           "none": "знак не определён"}.get(r.get("sign_source", ""), "правила")
    if r.get("model_used"):
        model = "модели Hugging Face участвовали в оценке"
    elif scorer_mod._models_tried and not scorer_mod.MODEL_ERRORS and scorer_mod._sentiment is None:
        model = "модели ещё загружаются — пока оценка только по правилам"
    else:
        model = "модели не подключены — оценка только по правилам"
        if scorer_mod.MODEL_ERRORS:
            model += " (" + html.escape("; ".join(scorer_mod.MODEL_ERRORS)[:300]) + ")"
    deps = "".join(f"<li>{html.escape(x)}</li>" for x in str(r["departments"]).split("; ") if x) or "<li>—</li>"
    card = (f'<div class="sum-top"><div class="big" style="border-color:{color};background:{color}0f">'
            f'<div class="big-v" style="color:{color}">{imp:+d}</div>'
            f'<div class="big-n" style="color:{color}">{name}</div>'
            f'<div class="big-m">{meaning}</div></div>'
            f'<div class="sum-txt"><h3>Почему так</h3><p>{html.escape(r["explanation"])}</p>'
            f'<p class="meta">Тон: {r["tone"]} · география: {GEO_RU.get(r.get("geo"), "—")} · '
            f'знак решили: {src} · {model}</p>'
            f'<h3>Каких подразделений касается</h3><ul class="deps">{deps}</ul></div></div>')

    fig = go.Figure(go.Bar(x=[CAT_RU[c] for c in CATEGORIES], y=[r[c] for c in CATEGORIES],
                           marker_color=[C["orange"] if r[c] >= 3 else C["yellow"] for c in CATEGORIES],
                           text=[r[c] for c in CATEGORIES], textposition="outside"))
    fig.update_layout(**LAYOUT, title="Сила по категориям риска (0 — нет, 5 — очень сильно)",
                      yaxis=dict(range=[0, 5.5], gridcolor=C["border"]), height=320)
    return card, fig


# ---------- Статистика кейса ----------


def stats_html(scored: pd.DataFrame, now_json: dict) -> str:
    if scored.empty:
        return '<div class="meta">Нет данных.</div>'
    s = scored.copy()
    s["t"] = pd.to_datetime(s["published"], utc=True, errors="coerce")
    rel = s[s["relevant"].astype(str) == "True"]
    imp = pd.to_numeric(rel["impact"], errors="coerce").fillna(0)
    pubs = s["publisher"].replace("", np.nan).dropna().nunique() if "publisher" in s else 0
    since = s["t"].dropna()
    since = since[since > pd.Timestamp("2026-01-01", tz="UTC")]
    days = max(1, (since.max() - since.min()).days) if len(since) else 0
    last7 = s[s["t"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)]

    def card(v, t, sub):
        return f'<div class="kpi"><div class="kpi-t">{t}</div><div class="kpi-v">{v}</div><div class="kpi-s">{sub}</div></div>'

    sp = lambda n: f"{n:,}".replace(",", " ")
    cards = (card(sp(len(s)), "Новостей собрано", "всего в базе")
             + card(sp(len(rel)), "Касаются компании", f"{len(rel) / len(s):.0%} от всех")
             + card(sp(int((imp != 0).sum())), "Влияют на индекс", "оценка не 0")
             + card(sp(int((imp <= -3).sum())), "Сильных рисков", "оценка −3 и ниже")
             + card(sp(int((imp >= 3).sum())), "Сильных возможностей", "оценка +3 и выше")
             + card(sp(pubs), "Изданий", f"{s['source'].nunique()} поисковых лент")
             + card(sp(len(last7)), "Новостей за 7 дней", f"≈{len(last7) // 7} в день")
             + card("96", "Обновлений в сутки", "автоматически, каждые 15 мин"))
    return f'<div class="kpi-grid">{cards}</div>'


def fig_daily(scored: pd.DataFrame):
    s = scored.copy()
    s["t"] = pd.to_datetime(s["published"], utc=True, errors="coerce").dt.tz_convert("Asia/Bishkek")
    s = s[s["t"] >= pd.Timestamp.now(tz="Asia/Bishkek") - pd.Timedelta(days=30)]
    s["day"] = s["t"].dt.date
    s["rel"] = s["relevant"].astype(str) == "True"
    g = s.groupby("day").agg(all=("id", "count"), rel=("rel", "sum")).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=g["day"], y=g["all"] - g["rel"], name="Не касаются", marker_color=C["border"]))
    fig.add_trace(go.Bar(x=g["day"], y=g["rel"], name="Касаются компании", marker_color=C["yellow"]))
    fig.update_layout(**LAYOUT, barmode="stack", title="Сколько новостей система находит каждый день",
                      height=340, legend=dict(orientation="h", y=-0.2), yaxis=dict(gridcolor=C["border"]))
    return fig


def fig_breakdown(scored: pd.DataFrame):
    from plotly.subplots import make_subplots
    rel = scored[scored["relevant"].astype(str) == "True"].copy()
    imp = pd.to_numeric(rel["impact"], errors="coerce").fillna(0).astype(int)
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.12,
                        subplot_titles=("По категориям риска", "Риски и возможности", "Насколько близко к руднику"))
    cats = [int((pd.to_numeric(rel[c], errors="coerce").fillna(0) > 0).sum()) for c in CATEGORIES]
    fig.add_trace(go.Bar(x=[CAT_RU[c] for c in CATEGORIES], y=cats, marker_color=C["orange"],
                         text=cats, textposition="outside"), row=1, col=1)
    vc = imp.value_counts().reindex(range(-5, 6), fill_value=0)
    fig.add_trace(go.Bar(x=list(vc.index), y=vc.values,
                         marker_color=[C["red"] if i < 0 else C["green"] if i > 0 else C["text3"] for i in vc.index]),
                  row=1, col=2)
    geo = rel["geo"].replace("", "world").map(GEO_RU).value_counts()
    geo = geo.reindex([g for g in ["Талас", "Кыргызстан", "Регион", "Мир"] if g in geo.index])
    fig.add_trace(go.Bar(x=geo.index, y=geo.values, marker_color=C["yellow"], text=geo.values,
                         textposition="outside"), row=1, col=3)
    fig.update_layout(**LAYOUT, showlegend=False, height=360)
    fig.update_yaxes(gridcolor=C["border"])
    fig.update_xaxes(title_text="оценка влияния", row=1, col=2)
    return fig


def fig_sources(scored: pd.DataFrame):
    rel = scored[scored["relevant"].astype(str) == "True"]
    top = rel["publisher"].replace("", np.nan).dropna().value_counts().head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=C["yellow"],
                           text=top.values, textposition="outside"))
    fig.update_layout(**LAYOUT, title="Откуда приходят важные новости (топ-12 изданий)", height=420,
                      xaxis=dict(gridcolor=C["border"]), yaxis=dict(automargin=True))
    return fig


def quality_md(data: dict) -> str:
    m = data.get("metrics.json") or {}
    if not m:
        return ("**Точность системы.** Будет показана здесь после ручной проверки: команда размечает "
                "120 случайных новостей (касается ли компании, какая оценка), и система сравнивает "
                "свои ответы с человеческими (`python evaluate.py sample` → разметка → "
                "`python evaluate.py score` → файл `metrics.json` в репозитории).")
    rows = "\n".join(f"| {k} | {v} |" for k, v in m.items())
    return f"**Точность системы по ручной проверке**\n\n| Показатель | Значение |\n|---|---|\n{rows}"


HOW_HTML = f"""
<div class="flow">
  <div class="step"><b>1. Собираем</b><span>каждые 15 минут: новости Кыргызстана и мира из десятков лент
  Google News и RSS сайтов, цена золота, курс доллара, погода у Джеруя</span></div>
  <div class="arr">→</div>
  <div class="step"><b>2. Отбираем</b><span>оставляем то, что касается компании; убираем дубли
  и ложные совпадения вроде «золотой медали»</span></div>
  <div class="arr">→</div>
  <div class="step"><b>3. Оцениваем</b><span>каждой новости — оценка от −5 (риск) до +5 (возможность),
  категория риска, затронутые подразделения и объяснение словами</span></div>
  <div class="arr">→</div>
  <div class="step"><b>4. Считаем индекс</b><span>свежие и близкие к руднику события весят больше,
  старые постепенно забываются; 60% новости + 40% рыночные показатели</span></div>
  <div class="arr">→</div>
  <div class="step"><b>5. Показываем</b><span>этот экран, прогноз на 14 дней, индекс по подразделениям,
  дайджест в Telegram и месячный отчёт</span></div>
</div>
<div class="two">
<div><h3>Что получает бизнес</h3><ul>
<li>Одно число вместо сотен новостей: видно, спокойно ли вокруг рудника</li>
<li>Раннее предупреждение: закрытие перевала, отключения света, протесты, решения по лицензиям</li>
<li>Адресность: каждая новость привязана к подразделениям, которым она важна</li>
<li>Прозрачность: у каждой оценки есть объяснение, почему система так решила</li>
</ul></div>
<div><h3>Надёжность</h3><ul>
<li>Работает сам, без участия людей, круглосуточно</li>
<li>Если сайт или модель недоступны — система продолжает работать на правилах и последних данных</li>
<li>Одно событие из десяти изданий считается один раз</li>
<li>Правила проверяются автоматическими тестами при каждом изменении</li>
</ul></div></div>
"""

# ---------- Методика ----------


def method_md() -> str:
    cat = "\n".join(f"| {CAT_RU[k]} | {w:.2f} | {bi.HALF_H[k]} ч |" for k, w in bi.CAT_W.items())
    geo = ", ".join(f"{GEO_RU[k]} {v}" for k, v in bi.GEO_W.items())
    return f"""
### Как считается индекс

**1. Оценка каждой новости.** Правила (ключевые слова и фразы-сигналы) дают категорию риска 0–5,
знак и силу влияния −5…+5 и затронутые подразделения. Знак решают правила; модель тональности Hugging Face
проверяет: если она уверенно не согласна, сила ×0,7, а без правил решает знак только для сильных событий
рядом с компанией. Если модели недоступны, работают только правила.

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

**6. Прогноз** на 14 дней: собственная модель «возврат к среднему + сезон по месяцу», точность проверена
на истории против наивного прогноза «как сегодня».

Если GitHub или внешний источник недоступен, дашборд показывает последние сохранённые данные.
"""


# ---------- Интерфейс ----------

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Onest:wght@400;500;600;700&display=swap');
.gradio-container {{ font-family: {FONT} !important; max-width: 1400px !important; }}
.header {{ background:{C['dark']}; color:#fff; padding:22px 28px; border-radius:16px;
          display:flex; justify-content:space-between; align-items:center; }}
.header h1 {{ margin:0; font-size:26px; font-weight:700; color:#fff !important; }}
.header p {{ margin:4px 0 0; color:{C['text3']} !important; font-size:14px; }}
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
.sum-top {{ display:grid; grid-template-columns: 300px 1fr; gap:24px; align-items:start; }}
.big {{ border:2px solid; border-radius:18px; padding:24px; }}
.big-v {{ font-size:72px; font-weight:800; line-height:1; }}
.big-n {{ font-size:24px; font-weight:700; margin-top:8px; }}
.big-m {{ color:{C['text2']}; font-size:14px; margin-top:4px; }}
.big-c {{ margin-top:14px; font-size:13px; color:{C['text2']}; }}
.chg {{ font-weight:700; }}
.sum-txt h3, .two h3, h3 {{ font-size:18px; font-weight:700; margin:6px 0 10px; color:{C['text']}; }}
.sum-txt p {{ font-size:16px; line-height:1.55; color:{C['text']}; }}
.scale {{ display:flex; gap:4px; margin:12px 0 6px; }}
.scale span {{ flex:1; color:#fff; font-size:12px; font-weight:600; text-align:center;
              padding:6px 4px; border-radius:8px; }}
.two {{ display:grid; grid-template-columns:1fr 1fr; gap:24px; margin:22px 0; }}
.ev {{ border-left:4px solid; background:{C['surface']}; border-radius:10px; padding:10px 14px; margin-bottom:8px; }}
.ev-h {{ font-size:14px; font-weight:500; }}
.ev-s {{ font-size:12px; color:{C['text2']}; margin-top:3px; }}
.deps {{ margin:0; padding-left:18px; color:{C['text']}; }}
.kpi-grid {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; }}
.flow {{ display:flex; align-items:stretch; gap:6px; margin:10px 0 18px; }}
.step {{ flex:1; background:{C['surface']}; border-top:4px solid {C['yellow']}; border-radius:12px; padding:14px; }}
.step b {{ display:block; font-size:15px; margin-bottom:6px; }}
.step span {{ font-size:13px; color:{C['text2']}; line-height:1.4; }}
.arr {{ align-self:center; color:{C['orange']}; font-size:22px; font-weight:700; }}
@media (max-width: 900px) {{ .sum-top, .two {{ grid-template-columns:1fr; }}
  .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }} .flow {{ flex-direction:column; }} .arr {{ display:none; }} }}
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
    frames = market_frames(df)
    fc = data.get("forecast.json") or {}
    return (
        kpi_html(data["index_now.json"], data["indicators.csv"], scored, source),
        summary_html(data["index_now.json"], data["index_history.csv"], d, deps),
        fig_history(data["index_history.csv"]),
        fig_contrib(d),
        fig_departments(deps),
        deps,
        fig_indicators(data["indicators.csv"]),
        fig_forecast(fc),
        forecast_md(fc),
        fig_markets(frames),
        markets_md(df, frames),
        stats_html(scored, data["index_now.json"]),
        fig_daily(scored),
        fig_breakdown(scored),
        fig_sources(scored),
        quality_md(data),
    )


def feed(dep, cat, days, min_abs, query):
    data, _ = load_data()
    return news_feed(data["scored.csv"], dep, cat, int(days), int(min_abs), query or "")


with gr.Blocks(title="Индекс влияния внешней среды — Альянс Алтын") as demo:
    gr.HTML(
        '<div class="header"><div><h1 style="color:#fff">Индекс влияния внешней среды</h1>'
        '<p style="color:#cbcbcb">Альянс Алтын · месторождение Джеруй, Таласская область</p></div>'
        '<span class="tag">шкала −5 … +5</span></div>'
    )
    with gr.Row():
        kpi = gr.HTML()
    with gr.Row():
        btn = gr.Button("Обновить данные", variant="primary", scale=0, min_width=220)

    with gr.Tabs():
        with gr.Tab("Главное"):
            h_sum = gr.HTML()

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

        with gr.Tab("Прогноз и рынки"):
            p_fc = gr.Plot(show_label=False)
            m_fc = gr.Markdown()
            p_mk = gr.Plot(show_label=False)
            m_mk = gr.Markdown()

        with gr.Tab("Проверить новость"):
            gr.Markdown("Вставьте заголовок любой новости — система оценит её так же, "
                        "как оценивает поток новостей каждые 15 минут.")
            t_in = gr.Textbox(label="Заголовок или короткий текст новости", lines=2,
                              placeholder="Например: Перевал Тоо-Ашуу закрыт из-за снегопада")
            b_try = gr.Button("Оценить", variant="primary", scale=0, min_width=220)
            gr.Examples(EXAMPLES, inputs=t_in, label="Примеры — нажмите, чтобы подставить",
                        cache_examples=False)
            h_try = gr.HTML()
            p_try = gr.Plot(show_label=False)

        with gr.Tab("Статистика кейса"):
            h_stats = gr.HTML()
            p_daily = gr.Plot(show_label=False)
            p_break = gr.Plot(show_label=False)
            p_src = gr.Plot(show_label=False)
            m_quality = gr.Markdown()

        with gr.Tab("Как это работает"):
            gr.HTML(HOW_HTML)

        with gr.Tab("Методика"):
            gr.Markdown(method_md())

    outs = [kpi, h_sum, p_hist, p_contrib, p_dep, t_dep, p_ind, p_fc, m_fc, p_mk, m_mk,
            h_stats, p_daily, p_break, p_src, m_quality]
    filters = [f_dep, f_cat, f_days, f_min, f_q]

    demo.load(lambda: refresh(False), outputs=outs)
    demo.load(feed, inputs=filters, outputs=t_feed)
    btn.click(refresh, outputs=outs).then(feed, inputs=filters, outputs=t_feed)
    for f in filters:
        f.change(feed, inputs=filters, outputs=t_feed)
    b_try.click(try_news, inputs=t_in, outputs=[h_try, p_try])
    t_in.submit(try_news, inputs=t_in, outputs=[h_try, p_try])


# Модели Hugging Face грузим в фоне при старте, чтобы первая проверка новости не ждала
import threading
threading.Thread(target=scorer_mod.load_models, daemon=True).start()

# Бесплатные Gradio Spaces работают на железе ZeroGPU. Оно запускает приложение,
# только если в коде есть хотя бы одна функция с @spaces.GPU. Видеокарта дашборду
# не нужна, поэтому функция пустая. На своём компьютере (без пакета spaces) блок пропускается.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_check():
        return True
except ImportError:
    pass

# Экран сделан в светлой дизайн-системе компании: тёмную тему браузера не применяем
FORCE_LIGHT = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
  }
}"""

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, js=FORCE_LIGHT)
