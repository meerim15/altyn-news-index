"""
Оценивает новости из news.csv и пишет scored.csv.

  python score_news.py          # только новые (по id)
  python score_news.py --all    # переоценить всё заново (после правки словарей)

Новые колонки: geo (talas/kg/region/world), publisher, trust, sign_source (rule/model/none).
"""

import os
import sys

import pandas as pd

from scorer import CATEGORIES, score_news

HERE = os.path.dirname(os.path.abspath(__file__))
NEWS_FILE = os.path.join(HERE, "news.csv")
SCORED_FILE = os.path.join(HERE, "scored.csv")

COLUMNS = ["id", "published", "source", "title", "link", "tone", "impact", *CATEGORIES,
           "departments", "explanation", "relevant", "model_used",
           "geo", "publisher", "trust", "sign_source"]


def score_rows(df):
    rows = []
    for _, n in df.iterrows():
        r = score_news(n["title"], n["summary"], n["source"])
        rows.append({
            "id": n["id"], "published": n["published"], "source": n["source"],
            "title": n["title"], "link": n["link"],
            "tone": r["tone"], "impact": r["impact"],
            **{c: r[c] for c in CATEGORIES},
            "departments": r["departments"], "explanation": r["explanation"],
            "relevant": r["relevant"], "model_used": r["model_used"],
            "geo": r["geo"], "publisher": r["publisher"], "trust": r["trust"],
            "sign_source": r["sign_source"],
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    if not os.path.exists(NEWS_FILE):
        print("news.csv ещё нет — сначала запусти collector.py")
        return
    redo = "--all" in sys.argv
    news = pd.read_csv(NEWS_FILE, dtype=str).fillna("")
    old = None
    done = set()
    if os.path.exists(SCORED_FILE) and not redo:
        old = pd.read_csv(SCORED_FILE, dtype=str).fillna("")
        # строки, оценённые старой версией (нет geo/trust), переоцениваем один раз
        stale = old["geo"] == "" if "geo" in old else pd.Series(True, index=old.index)
        if stale.any():
            print(f"Переоцениваю старой версией оценённые строки: {int(stale.sum())}")
        old = old[~stale]
        done = set(old["id"])

    todo = news[~news["id"].isin(done)]
    print(f"Новостей для оценки: {len(todo)}")
    if todo.empty:
        return
    out = score_rows(todo)
    if old is not None:
        # старые строки без новых колонок остаются, новые колонки у них пустые
        out = pd.concat([old.reindex(columns=COLUMNS), out], ignore_index=True)
    out.to_csv(SCORED_FILE, index=False, encoding="utf-8")
    rel = out[out["relevant"].astype(str) == "True"]
    print(f"Всего в scored.csv: {len(out)}, касаются компании: {len(rel)}")


if __name__ == "__main__":
    main()
