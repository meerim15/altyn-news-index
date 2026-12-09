"""
Берёт новые новости из news.csv, оценивает их и дописывает в scored.csv.
Уже оценённые новости (по id) повторно не трогает.

Запуск: python score_news.py
"""

import os

import pandas as pd

from scorer import CATEGORIES, score_news

HERE = os.path.dirname(os.path.abspath(__file__))
NEWS_FILE = os.path.join(HERE, "news.csv")
SCORED_FILE = os.path.join(HERE, "scored.csv")


def main():
    if not os.path.exists(NEWS_FILE):
        print("news.csv ещё нет — сначала запусти collector.py")
        return

    news = pd.read_csv(NEWS_FILE, dtype=str).fillna("")
    done = set()
    if os.path.exists(SCORED_FILE):
        done = set(pd.read_csv(SCORED_FILE, dtype=str, usecols=["id"])["id"])

    todo = news[~news["id"].isin(done)]
    print(f"Новых новостей для оценки: {len(todo)}")
    if todo.empty:
        return

    rows = []
    for _, n in todo.iterrows():
        r = score_news(n["title"], n["summary"])
        rows.append({
            "id": n["id"], "published": n["published"], "source": n["source"],
            "title": n["title"], "link": n["link"],
            "tone": r["tone"], "impact": r["impact"],
            **{c: r[c] for c in CATEGORIES},
            "departments": r["departments"], "explanation": r["explanation"],
            "relevant": r["relevant"], "model_used": r["model_used"],
        })

    out = pd.DataFrame(rows)
    out.to_csv(SCORED_FILE, mode="a", index=False,
               header=not os.path.exists(SCORED_FILE), encoding="utf-8")
    rel = out[out["relevant"]]
    print(f"Оценено: {len(out)}, касаются компании: {len(rel)}")


if __name__ == "__main__":
    main()
