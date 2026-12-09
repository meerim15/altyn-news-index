"""Кластеризация дублей: одно событие, о котором написали 10 изданий, считается один раз.

Заголовки очищаются от названия издания, сравниваются по SequenceMatcher и Jaccard
в окне 72 часа. В кластере главным (is_primary) остаётся самая надёжная публикация.
"""
import re
from difflib import SequenceMatcher

import pandas as pd

WINDOW_H = 72


def norm(t: str) -> str:
    t = re.sub(r"\s[-–—]\s[^-–—]{2,40}$", "", str(t)).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())


def similar(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if SequenceMatcher(None, a, b).ratio() > 0.8:
        return True
    sa, sb = set(a.split()), set(b.split())
    return len(sa) >= 4 and len(sb) >= 4 and len(sa & sb) / len(sa | sb) >= 0.55


def add_clusters(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_t"] = pd.to_datetime(df["published"], utc=True, errors="coerce")
    df["_n"] = df["title"].map(norm)
    df = df.sort_values("_t").reset_index(drop=True)
    cluster = list(range(len(df)))
    for i in range(len(df)):
        for j in range(i - 1, -1, -1):
            dt = (df.at[i, "_t"] - df.at[j, "_t"]).total_seconds() / 3600
            if pd.notna(dt) and dt > WINDOW_H:
                break
            if similar(df.at[i, "_n"], df.at[j, "_n"]):
                cluster[i] = cluster[j]
                break
    df["cluster_id"] = cluster
    df["n_sources"] = df.groupby("cluster_id")["id"].transform("count")
    trust = pd.to_numeric(df.get("trust", 0.6), errors="coerce").fillna(0.6)
    df["_rank"] = trust
    best = df.groupby("cluster_id")["_rank"].idxmax()  # первая из самых надёжных; ничьи не дублируются
    df["is_primary"] = df.index.isin(best.values)
    return df.drop(columns=["_t", "_n", "_rank"])
