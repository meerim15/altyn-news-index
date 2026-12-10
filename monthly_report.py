"""
Месячный отчёт для руководства -> reports/ГГГГ-ММ.md

  python monthly_report.py            # прошлый месяц
  python monthly_report.py 2026-12    # указанный месяц (текущий — по сегодняшний день)

Что внутри: индекс по дням и неделям, 10 главных событий, разбор по подразделениям
и категориям, выводы по рынку Кыргызстана и глобальному рынку.
Индекс считается той же формулой, что и в build_index.py.
"""

import os
import sys

import pandas as pd

import build_index as bi
from scorer import geo_level

HERE = os.path.dirname(os.path.abspath(__file__))
CATS = {"economic": "экономический", "political": "политический", "social": "социальный",
        "technological": "технологический", "natural": "природный"}
LOCAL = {"talas", "kg", "region"}
MONTHS = ["январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август",
          "сентябрь", "октябрь", "ноябрь", "декабрь"]


def short(t: str, n: int = 95) -> str:
    t = t.rsplit(" - ", 1)[0] if " - " in t[-45:] else t
    return (t if len(t) <= n else t[: n - 1] + "…").replace("|", "/")


def month_bounds(arg: str | None):
    today = pd.Timestamp.now(tz="UTC").normalize()
    start = (pd.Timestamp(arg + "-01", tz="UTC") if arg
             else (today.replace(day=1) - pd.Timedelta(days=1)).replace(day=1))
    end = min(start + pd.offsets.MonthBegin(1), today + pd.Timedelta(days=1))
    return start, end


def daily_index(df, ind, start, end):
    rows = []
    for day in pd.date_range(start, end - pd.Timedelta(days=1), freq="D"):
        t = day + pd.Timedelta(hours=12)
        n, _ = bi.news_score(df[df["t"] <= t], t)
        i, _ = bi.indicator_score(ind[ind["ts"] <= t] if ind is not None else None, t)
        rows.append({"day": day, "news": n, "indicators": i, "index": bi.W_NEWS * n + bi.W_IND * i})
    return pd.DataFrame(rows)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def market_summary(part: pd.DataFrame, name: str) -> list[str]:
    if part.empty:
        return [f"**{name}.** Событий с влиянием на компанию не было."]
    neg = part[part["impact"] < 0]
    cat_neg = {CATS[c]: int((neg[c] > 0).sum()) for c in CATS}
    main_risk = max(cat_neg, key=cat_neg.get) if neg.shape[0] else None
    tone = ("в целом давил на компанию" if part["impact"].mean() < -0.3 else
            "в целом поддерживал компанию" if part["impact"].mean() > 0.3 else "был нейтральным")
    lines = [f"**{name}** {tone}: {len(part)} событий, средняя оценка {part['impact'].mean():+.2f}, "
             f"рисков {len(neg)}, возможностей {(part['impact'] > 0).sum()}."]
    if main_risk:
        lines.append(f"Больше всего рисков пришло из категории «{main_risk}» ({cat_neg[main_risk]} событий).")
    worst = part.sort_values("impact").head(3)
    best = part.sort_values("impact", ascending=False).head(2)
    lines += [f"- {r.impact:+d} · {short(r.title)}" for r in worst.itertuples() if r.impact < 0]
    lines += [f"- {r.impact:+d} · {short(r.title)}" for r in best.itertuples() if r.impact > 0]
    return lines


def main():
    start, end = month_bounds(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None)
    raw = pd.read_csv(os.path.join(HERE, "scored.csv"), dtype=str).fillna("")
    df = bi.prepare(raw)                                   # важные, без дублей, с категорией
    ip = os.path.join(HERE, "indicators.csv")
    ind = None
    if os.path.exists(ip):
        ind = pd.read_csv(ip)
        ind["ts"] = pd.to_datetime(ind["ts"], utc=True, errors="coerce")

    month = df[(df["t"] >= start) & (df["t"] < end)].copy()
    month["geo"] = [g if g in LOCAL | {"world"} else geo_level(t.lower())
                    for g, t in zip(month["geo"], month["title"])]
    title = f"{MONTHS[start.month - 1].capitalize()} {start.year}"
    lines = [f"# Месячный отчёт · {title}", "",
             f"Индекс внешней среды «Альянс Алтын» за период {start:%d.%m}–"
             f"{(end - pd.Timedelta(days=1)):%d.%m.%Y}. Событий с влиянием на компанию: {len(month)}.", ""]

    di = daily_index(df, ind, start, end)
    if not di.empty:
        lo, hi = di.loc[di["index"].idxmin()], di.loc[di["index"].idxmax()]
        lines += ["## Индекс за месяц", "",
                  f"- Средний: **{di['index'].mean():+.2f}**; на конец периода: **{di['index'].iloc[-1]:+.2f}** "
                  f"(изменение за период {di['index'].iloc[-1] - di['index'].iloc[0]:+.2f}).",
                  f"- Минимум {lo['index']:+.2f} — {lo['day']:%d.%m}; максимум {hi['index']:+.2f} — {hi['day']:%d.%m}.",
                  ""]
        di["week"] = di["day"].dt.to_period("W").astype(str)
        wk = di.groupby("week").agg(index=("index", "mean"), news=("news", "mean"), ind=("indicators", "mean"))
        lines += [table(["Неделя", "Индекс", "Новости", "Показатели"],
                        [(w.replace("/", " – "), f"{r['index']:+.2f}", f"{r['news']:+.2f}", f"{r['ind']:+.2f}")
                         for w, r in wk.iterrows()]), ""]

    top = month.reindex(month["impact"].abs().sort_values(ascending=False, kind="stable").index).head(10)
    lines += ["## 10 главных событий", ""]
    lines += [table(["Дата", "Оценка", "Событие", "Затронуты"],
                    [(f"{r.t:%d.%m}", f"{int(r.impact):+d}", short(r.title, 80),
                      ", ".join(d.split(" (")[0] for d in r.departments.split("; ")[:2] if d))
                     for r in top.itertuples()]) if len(top) else "Событий нет.", ""]

    exp = month.assign(dep=month["departments"].str.split("; ")).explode("dep")
    exp = exp[exp["dep"].fillna("") != ""]
    if len(exp):
        g = exp.groupby("dep").agg(n=("impact", "size"), risks=("impact", lambda s: (s < 0).sum()),
                                   avg=("impact", "mean")).sort_values(["risks", "n"], ascending=False)
        lines += ["## По подразделениям", "",
                  table(["Подразделение", "Событий", "Рисков", "Средняя оценка"],
                        [(d, int(r.n), int(r.risks), f"{r.avg:+.2f}") for d, r in g.iterrows()]), ""]

    lines += ["## По категориям риска", "",
              table(["Категория", "Событий", "Рисков", "Средняя оценка"],
                    [(v, int((month[c] > 0).sum()), int(((month[c] > 0) & (month["impact"] < 0)).sum()),
                      f"{month.loc[month[c] > 0, 'impact'].mean():+.2f}" if (month[c] > 0).any() else "—")
                     for c, v in CATS.items()]), ""]

    lines += ["## Выводы по рынкам", ""]
    lines += market_summary(month[month["geo"].isin(LOCAL)], "Рынок Кыргызстана и региона") + [""]
    lines += market_summary(month[month["geo"] == "world"], "Глобальный рынок") + [""]
    lines += ["_Отчёт собран автоматически по оценкам системы. Оценки отдельных новостей могут "
              "ошибаться — проверяйте источник по ссылке на экране руководителя._", ""]

    os.makedirs(os.path.join(HERE, "reports"), exist_ok=True)
    path = os.path.join(HERE, "reports", f"{start:%Y-%m}.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nСохранено: reports/{start:%Y-%m}.md")

    if not di.empty:
        from digest import send
        send(f"<b>Месячный отчёт · {title}</b>\nСредний индекс {di['index'].mean():+.2f}, "
             f"на конец периода {di['index'].iloc[-1]:+.2f}. Событий: {len(month)}.\n"
             f"Полный отчёт: reports/{start:%Y-%m}.md в репозитории.")


if __name__ == "__main__":
    main()
