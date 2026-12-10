"""
Оценивает новости из news.csv и пишет scored.csv.

  python score_news.py          # новые новости + строки, оценённые старой версией правил
  python score_news.py --all    # переоценить всё заново

Версия правил хранится в колонке version (scorer.VERSION): поправили словари —
поменяйте VERSION, и при следующем запуске старые строки переоценятся сами.
Результат сохраняется частями, поэтому остановка по времени не теряет сделанное.
"""

import os
import sys

import pandas as pd

from scorer import CATEGORIES, VERSION, score_news

HERE = os.path.dirname(os.path.abspath(__file__))
NEWS_FILE = os.path.join(HERE, "news.csv")
SCORED_FILE = os.path.join(HERE, "scored.csv")
CHUNK = 2000

COLUMNS = ["id", "published", "source", "title", "link", "tone", "impact", *CATEGORIES,
           "departments", "explanation", "relevant", "model_used",
           "geo", "publisher", "trust", "sign_source", "version"]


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
            "sign_source": r["sign_source"], "version": VERSION,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    if not os.path.exists(NEWS_FILE):
        print("news.csv ещё нет — сначала запусти collector.py")
        return
    redo = "--all" in sys.argv
    news = pd.read_csv(NEWS_FILE, dtype=str).fillna("")
    kept = pd.DataFrame(columns=COLUMNS)
    if os.path.exists(SCORED_FILE) and not redo:
        old = pd.read_csv(SCORED_FILE, dtype=str).fillna("").reindex(columns=COLUMNS, fill_value="")
        stale = old["version"] != VERSION
        if stale.any():
            print(f"Переоцениваю строки старой версии правил: {int(stale.sum())}")
        kept = old[~stale & old["id"].isin(news["id"])]

    todo = news[~news["id"].isin(set(kept["id"]))]
    print(f"Новостей для оценки: {len(todo)}")
    if todo.empty:
        return
    for start in range(0, len(todo), CHUNK):
        part = score_rows(todo.iloc[start:start + CHUNK])
        kept = pd.concat([kept, part], ignore_index=True)
        kept.to_csv(SCORED_FILE, index=False, encoding="utf-8")
        print(f"  сохранено {min(start + CHUNK, len(todo))} из {len(todo)}")
    rel = kept[kept["relevant"].astype(str) == "True"]
    print(f"Всего в scored.csv: {len(kept)}, касаются компании: {len(rel)}")


if __name__ == "__main__":
    main()
