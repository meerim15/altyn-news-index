"""
Месячный отчёт для руководства -> reports/ГГГГ-ММ.md + графики в reports/ГГГГ-ММ/

  python monthly_report.py            # прошлый месяц
  python monthly_report.py 2026-12    # указанный месяц (текущий — по сегодняшний день)

Что внутри:
  1. индекс по дням (график) и по неделям, сравнение с тем же месяцем год назад;
  2. прогноз на 14 дней (график, интервал, точность на истории);
  3. 10 главных событий;
  4. риски и возможности по категориям (график) и подразделениям (график);
  5. выводы по рынку Кыргызстана и глобальному рынку: свой индекс у каждого (график),
     что двигало каждый рынок, главные события.
Индекс считается той же формулой, что и в build_index.py.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import build_index as bi  # noqa: E402
from scorer import geo_level  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CATS = {"economic": "экономический", "political": "политический", "social": "социальный",
        "technological": "технологический", "natural": "природный"}
LOCAL = {"talas", "kg", "region"}
MONTHS = ["январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август",
          "сентябрь", "октябрь", "ноябрь", "декабрь"]

# Цвета (проверены на различимость при дальтонизме): риск — оранжевый, возможность — синий
RISK, GOOD, INK, MUTED, GRID = "#d4520a", "#0073ff", "#121212", "#646464", "#e9e9e9"
KG_C, WORLD_C, BAND = "#0073ff", "#444444", "#fcb018"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def short(t: str, n: int = 95) -> str:
    t = t.rsplit(" - ", 1)[0] if " - " in t[-45:] else t
    return (t if len(t) <= n else t[: n - 1] + "…").replace("|", "/")


def month_bounds(arg):
    today = pd.Timestamp.now(tz="UTC").normalize()
    start = (pd.Timestamp(arg + "-01", tz="UTC") if arg
             else (today.replace(day=1) - pd.Timedelta(days=1)).replace(day=1))
    end = min(start + pd.offsets.MonthBegin(1), today + pd.Timedelta(days=1))
    return start, end


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _finish(fig, ax, title, path, dates=False):
    fig.text(0.012, 0.97, title, fontsize=12, color=INK, fontweight="bold", va="top")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if dates:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax.tick_params(axis="x", rotation=0)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- графики

def chart_index(di, fc, path, title):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.plot(di["day"], di["index"], color=RISK, linewidth=2, label="Индекс")
    if fc is not None and len(fc):
        start = pd.DataFrame({"day": [di["day"].iloc[-1]], "value": [di["index"].iloc[-1]],
                              "low": [di["index"].iloc[-1]], "high": [di["index"].iloc[-1]]})
        fc = pd.concat([start, fc[["day", "value", "low", "high"]]], ignore_index=True)
        ax.fill_between(fc["day"], fc["low"], fc["high"], color=BAND, alpha=0.3, linewidth=0)
        ax.plot(fc["day"], fc["value"], color=RISK, linewidth=2, linestyle="--")
        ax.annotate("прогноз, 80% интервал", (fc["day"].iloc[-1], fc["high"].iloc[-1]),
                    xytext=(0, 6), textcoords="offset points", ha="right", fontsize=9, color=MUTED)
    lo = min(-1.5, di["index"].min() - 0.5, fc["low"].min() - 0.3 if fc is not None and len(fc) else 0)
    hi = max(1.5, di["index"].max() + 0.5, fc["high"].max() + 0.3 if fc is not None and len(fc) else 0)
    ax.set_ylim(max(-5, lo), min(5, hi))
    ax.set_ylabel("индекс, −5…+5")
    _finish(fig, ax, title, path, dates=True)


def chart_categories(month, path):
    names = list(CATS.values())[::-1]
    keys = list(CATS)[::-1]
    risks = [int(((month[k] > 0) & (month["impact"] < 0)).sum()) for k in keys]
    goods = [int(((month[k] > 0) & (month["impact"] > 0)).sum()) for k in keys]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(names, [-r for r in risks], color=RISK, height=0.6)
    ax.barh(names, goods, color=GOOD, height=0.6)
    for y, (r, g) in enumerate(zip(risks, goods)):
        if r:
            ax.text(-r, y, f"{r} ", ha="right", va="center", fontsize=9, color=INK)
        if g:
            ax.text(g, y, f" {g}", ha="left", va="center", fontsize=9, color=INK)
    m = max(risks + goods + [1])
    ax.set_xlim(-m * 1.25, m * 1.25)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks([])
    ax.text(0.02, -0.06, "← риски", transform=ax.transAxes, color=RISK, fontsize=9, fontweight="bold", va="top")
    ax.text(0.98, -0.06, "возможности →", transform=ax.transAxes, color=GOOD, fontsize=9,
            fontweight="bold", ha="right", va="top")
    _finish(fig, ax, "Риски и возможности по категориям, число событий", path)


def chart_departments(g, path):
    g = g.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    labels = [d if len(d) <= 42 else d[:41] + "…" for d in g.index]
    ax.barh(labels, g["risks"], color=RISK, height=0.6)
    for y, v in enumerate(g["risks"]):
        ax.text(v, y, f" {int(v)}", va="center", fontsize=9, color=INK)
    ax.set_xticks([])
    ax.set_xlim(0, max(g["risks"].max(), 1) * 1.15)
    _finish(fig, ax, "Подразделения: больше всего рисков, число событий", path)


def chart_markets(mk, path):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for col, color, name in (("kg", KG_C, "Кыргызстан и регион"), ("world", WORLD_C, "Мир")):
        s = mk[mk[col].notna()]
        if len(s):
            ax.plot(s["day"], s[col], color=color, linewidth=2)
            ax.annotate(name, (s["day"].iloc[-1], s[col].iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_ylabel("новостной индекс")
    ax.set_xlim(mk["day"].min(), mk["day"].max() + (mk["day"].max() - mk["day"].min()) * 0.25)
    _finish(fig, ax, "Новостной индекс по рынкам: Кыргызстан и регион против мира", path, dates=True)


# ---------------------------------------------------------------- рынки

def market_series(df, start, end):
    """Новостной индекс отдельно по новостям КР/региона и по мировым — по дням."""
    geo = df["geo"].where(df["geo"].isin(LOCAL | {"world"}), df["title"].str.lower().map(geo_level))
    kg = bi.daily_index(df[geo.isin(LOCAL)], None, start, end)
    wd = bi.daily_index(df[geo == "world"], None, start, end)
    out = pd.DataFrame({"day": pd.date_range(start, end, freq="D", inclusive="left")})
    out = out.merge(kg[["day", "news"]].rename(columns={"news": "kg"}), on="day", how="left")
    out = out.merge(wd[["day", "news"]].rename(columns={"news": "world"}), on="day", how="left")
    return out


def market_summary(part: pd.DataFrame, name: str, series) -> list[str]:
    if part.empty:
        return [f"**{name}.** Событий с влиянием на компанию не было.", ""]
    neg, pos = part[part["impact"] < 0], part[part["impact"] > 0]
    mean = part["impact"].mean()
    tone = "давил на компанию" if mean < -0.3 else "поддерживал компанию" if mean > 0.3 else "был нейтральным"
    lines = [f"**{name}** в целом {tone}: {len(part)} событий, рисков {len(neg)}, возможностей {len(pos)}, "
             f"средняя оценка {mean:+.2f}."]
    s = series.dropna()
    if len(s) >= 2:
        lines.append(f"Новостной индекс рынка: в среднем {s.mean():+.2f}, на конец периода {s.iloc[-1]:+.2f} "
                     f"({'ухудшение' if s.iloc[-1] < s.iloc[0] - 0.2 else 'улучшение' if s.iloc[-1] > s.iloc[0] + 0.2 else 'без заметного тренда'} за месяц).")
    weight = {CATS[c]: float(part.loc[part[c] > 0, "impact"].clip(upper=0).abs().sum()) for c in CATS}
    total = sum(weight.values())
    if total:
        top = sorted(weight.items(), key=lambda kv: -kv[1])[:2]
        lines.append("Откуда риски: " + ", ".join(f"«{k}» {v / total:.0%}" for k, v in top if v) + " суммарной силы рисков.")
    lines += [f"- {r.impact:+d} · {r.t:%d.%m} · {short(r.title)}" for r in neg.sort_values("impact").head(3).itertuples()]
    lines += [f"- {r.impact:+d} · {r.t:%d.%m} · {short(r.title)}"
              for r in pos.sort_values("impact", ascending=False).head(2).itertuples()]
    return lines + [""]


# ---------------------------------------------------------------- отчёт

def main():
    start, end = month_bounds(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None)
    tag = f"{start:%Y-%m}"
    out_dir = os.path.join(HERE, "reports", tag)
    os.makedirs(out_dir, exist_ok=True)

    raw = pd.read_csv(os.path.join(HERE, "scored.csv"), dtype=str).fillna("")
    df = bi.prepare(raw)                                   # важные, без дублей, с категорией
    ip = os.path.join(HERE, "indicators.csv")
    ind = pd.read_csv(ip) if os.path.exists(ip) else None

    month = df[(df["t"] >= start) & (df["t"] < end)].copy()
    month["geo"] = [g if g in LOCAL | {"world"} else geo_level(t.lower())
                    for g, t in zip(month["geo"], month["title"])]
    title = f"{MONTHS[start.month - 1].capitalize()} {start.year}"
    last = end - pd.Timedelta(days=1)
    L = [f"# Месячный отчёт · {title}", "",
         f"Индекс внешней среды «Альянс Алтын» за {start:%d.%m}–{last:%d.%m.%Y}. "
         f"Событий с влиянием на компанию: **{len(month)}** "
         f"(рисков {(month['impact'] < 0).sum()}, возможностей {(month['impact'] > 0).sum()}).", ""]

    # 1. индекс
    di = bi.daily_index(df, ind, start, end)
    fc = None
    fp = os.path.join(HERE, "forecast.json")
    f_json = json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else {}
    if f_json.get("forecast") and end > pd.Timestamp.now(tz="UTC").normalize():
        fc = pd.DataFrame(f_json["forecast"])
        fc["day"] = pd.to_datetime(fc["date"], utc=True)
    if not di.empty:
        chart_index(di, fc, os.path.join(out_dir, "index.png"), f"Индекс по дням · {title}")
        lo, hi = di.loc[di["index"].idxmin()], di.loc[di["index"].idxmax()]
        L += ["## 1. Индекс за месяц", "", f"![Индекс по дням]({tag}/index.png)", "",
              f"- Средний: **{di['index'].mean():+.2f}**; на конец периода **{di['index'].iloc[-1]:+.2f}** "
              f"(за месяц {di['index'].iloc[-1] - di['index'].iloc[0]:+.2f}).",
              f"- Худший день {lo['day']:%d.%m} ({lo['index']:+.2f}), лучший {hi['day']:%d.%m} ({hi['index']:+.2f})."]
        ly = bi.daily_index(df, ind, start - pd.DateOffset(years=1), end - pd.DateOffset(years=1), min_events=5)
        if len(ly) >= 10:
            L.append(f"- Год назад в этом месяце индекс был в среднем {ly['index'].mean():+.2f} — "
                     f"сейчас {'хуже' if di['index'].mean() < ly['index'].mean() else 'лучше'} "
                     f"на {abs(di['index'].mean() - ly['index'].mean()):.2f}.")
        di["week"] = di["day"].dt.tz_localize(None).dt.to_period("W").astype(str)
        wk = di.groupby("week").agg(index=("index", "mean"), news=("news", "mean"), ind=("indicators", "mean"))
        L += ["", table(["Неделя", "Индекс", "Новости", "Показатели"],
                        [(w.replace("/", " – "), f"{r['index']:+.2f}", f"{r['news']:+.2f}", f"{r['ind']:+.2f}")
                         for w, r in wk.iterrows()]), ""]

    # 2. прогноз
    if f_json:
        L += ["## 2. Прогноз", ""]
        if f_json.get("status") == "ok":
            bt = f_json.get("backtest", {})
            L += [f_json["summary"], "",
                  f"Модель: {f_json['method']} (собственная, по истории {f_json['history_days']} дн.). "
                  + (f"Проверка на истории: ошибка прогноза на {bt['horizon_days']} дн. — {bt['mae_model']:.2f} балла "
                     f"против {bt['mae_naive']:.2f} у прогноза «как сегодня» "
                     f"({bt['better_than_naive_pct']:+.1f}% точности)." if bt.get("origins") else ""), ""]
        else:
            L += [f_json.get("note", "Прогноза пока нет."), ""]

    # 3. события
    top = month.reindex(month["impact"].abs().sort_values(ascending=False, kind="stable").index).head(10)
    L += ["## 3. 10 главных событий", ""]
    L += [table(["Дата", "Оценка", "Событие", "Затронуты"],
                [(f"{r.t:%d.%m}", f"{int(r.impact):+d}", short(r.title, 80),
                  ", ".join(d.split(" (")[0] for d in r.departments.split("; ")[:2] if d))
                 for r in top.itertuples()]) if len(top) else "Событий нет.", ""]

    # 4. категории и подразделения
    if len(month):
        chart_categories(month, os.path.join(out_dir, "categories.png"))
        L += ["## 4. Категории и подразделения", "", f"![Категории]({tag}/categories.png)", ""]
        exp = month.assign(dep=month["departments"].str.split("; ")).explode("dep")
        exp = exp[exp["dep"].fillna("") != ""]
        if len(exp):
            g = exp.groupby("dep").agg(n=("impact", "size"), risks=("impact", lambda s: (s < 0).sum()),
                                       avg=("impact", "mean")).sort_values(["risks", "n"], ascending=False)
            chart_departments(g, os.path.join(out_dir, "departments.png"))
            L += [f"![Подразделения]({tag}/departments.png)", "",
                  table(["Подразделение", "Событий", "Рисков", "Средняя оценка"],
                        [(d, int(r.n), int(r.risks), f"{r.avg:+.2f}") for d, r in g.iterrows()]), ""]

    # 5. рынки
    mk = market_series(df, start, end)
    L += ["## 5. Выводы по рынкам", ""]
    if mk[["kg", "world"]].notna().any().any():
        chart_markets(mk, os.path.join(out_dir, "markets.png"))
        L += [f"![Рынки]({tag}/markets.png)", ""]
    L += market_summary(month[month["geo"].isin(LOCAL)], "Рынок Кыргызстана и региона", mk["kg"])
    L += market_summary(month[month["geo"] == "world"], "Глобальный рынок", mk["world"])
    kg_s, w_s = mk["kg"].dropna(), mk["world"].dropna()
    if len(kg_s) and len(w_s):
        driver = "местные события" if kg_s.mean() < w_s.mean() else "мировые события"
        L += [f"**Итог:** сильнее всего на компанию в этом месяце давили {driver} "
              f"(средний новостной индекс: Кыргызстан и регион {kg_s.mean():+.2f}, мир {w_s.mean():+.2f}).", ""]
    L += ["_Отчёт собран автоматически по оценкам системы. Оценки отдельных новостей могут ошибаться — "
          "проверяйте источник по ссылке на экране руководителя._", ""]

    path = os.path.join(HERE, "reports", f"{tag}.md")
    open(path, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print(f"\nСохранено: reports/{tag}.md и графики в reports/{tag}/")

    if not di.empty:
        from digest import send, send_photo
        caption = (f"<b>Месячный отчёт · {title}</b>\nСредний индекс {di['index'].mean():+.2f}, "
                   f"на конец периода {di['index'].iloc[-1]:+.2f}. Событий: {len(month)}.")
        if not send_photo(os.path.join(out_dir, "index.png"), caption):
            send(caption)
        if os.path.exists(os.path.join(out_dir, "markets.png")):
            send_photo(os.path.join(out_dir, "markets.png"), "Рынки: Кыргызстан и регион против мира")


if __name__ == "__main__":
    main()
