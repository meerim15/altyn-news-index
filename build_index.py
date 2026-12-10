"""Строит индекс влияния внешней среды (-5..+5) из scored.csv и indicators.csv.

  w_i = trust_i * cat_weight * geo_weight * |impact|-доля * 2^(-возраст / T_категории)
  Новости = sum(w_i * impact_i) / (sum(w_i) + K)
  Индекс  = 0.6 * Новости + 0.4 * Индикаторы
Дубли учитываются один раз (is_primary из dedup.py).
Выход: index_history.csv, index_now.json
"""
import json
import os

import numpy as np
import pandas as pd

from dedup import add_clusters

HERE = os.path.dirname(os.path.abspath(__file__))
CAT_W = {"economic": .30, "technological": .25, "natural": .20, "political": .15, "social": .10}
HALF_H = {"natural": 12, "technological": 24, "economic": 72, "social": 120, "political": 336}
GEO_W = {"talas": 1.0, "kg": 0.7, "region": 0.5, "world": 0.4}
WINDOW_D = 30
K = 0.3
W_NEWS, W_IND = 0.6, 0.4
FLOOR, FLOOR_H = -2.0, 48
IND_W = {"gold_usd": .35, "usd_kgs": .20, "weather": .20}


def prepare(scored: pd.DataFrame) -> pd.DataFrame:
    df = scored.copy()
    df["impact"] = pd.to_numeric(df["impact"], errors="coerce").fillna(0)
    df["t"] = pd.to_datetime(df["published"], utc=True, errors="coerce")
    df["relevant"] = df["relevant"].astype(str) == "True"
    df["trust"] = pd.to_numeric(df.get("trust"), errors="coerce").fillna(0.6)
    if "geo" not in df:
        df["geo"] = "world"
    df["geo"] = df["geo"].replace("", "world").fillna("world")
    for c in CAT_W:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df = df[df["relevant"] & df["t"].notna() & (df["impact"] != 0)]
    if df.empty:
        return df.assign(cat="economic", cluster_id=0, is_primary=True)
    df = add_clusters(df)
    df = df[df["is_primary"]]
    df["cat"] = df[list(CAT_W)].idxmax(axis=1)
    return df


def news_score(df: pd.DataFrame, now: pd.Timestamp):
    if df.empty:
        return 0.0, df
    d = df.copy()
    d["age_h"] = (now - d["t"]).dt.total_seconds() / 3600
    d = d[(d["age_h"] >= 0) & (d["age_h"] <= WINDOW_D * 24)]
    if d.empty:
        return 0.0, d
    d["w"] = (d["trust"] * d["cat"].map(CAT_W) / max(CAT_W.values()) * d["geo"].map(GEO_W).fillna(.4)
              * (1 + d["n_sources"].clip(upper=5) * 0.05)
              * 2 ** (-d["age_h"] / d["cat"].map(HALF_H)))
    d["contribution"] = d["w"] * d["impact"]
    s = d["contribution"].sum() / (d["w"].sum() + K)
    # активное тяжёлое событие не даёт индексу выглядеть спокойным
    act = d[(d["impact"] <= -5) & (d["age_h"] <= FLOOR_H)]
    if not act.empty:
        s = min(s, FLOOR)
    return float(np.clip(s, -5, 5)), d


def indicator_score(ind: pd.DataFrame, now: pd.Timestamp):
    """z-score за 90 дней; золото вверх — хорошо, доллар вверх — плохо, плохая погода — плохо."""
    if ind is None or ind.empty:
        return 0.0, {}
    ind = ind.copy()
    ind["ts"] = pd.to_datetime(ind["ts"], utc=True, errors="coerce")
    ind = ind[ind["ts"] > now - pd.Timedelta(days=90)]
    parts = {}
    for col, sign in (("gold_usd", +1), ("usd_kgs", -1)):
        s = pd.to_numeric(ind[col], errors="coerce").dropna()
        # нижняя граница разброса 0.5% от среднего: иначе почти постоянный курс
        # (87.40 -> 87.45) даёт «сигма 5» и максимальный штраф из-за копеек
        sd = max(s.std(), 0.005 * abs(s.mean())) if len(s) else 0
        if len(s) >= 5 and sd > 0:
            parts[col] = float(np.clip(sign * (s.iloc[-1] - s.mean()) / sd, -2, 2) * 2.5 / 2)
    if "wind_ms" in ind:
        wnd = pd.to_numeric(ind["wind_ms"], errors="coerce").dropna()
        prc = pd.to_numeric(ind["precip_mm"], errors="coerce").dropna()
        if len(wnd) and len(prc):
            bad = (wnd.iloc[-1] > 15) + (prc.iloc[-1] > 5)
            parts["weather"] = -2.5 * bad / 2
    tw = sum(IND_W[k] for k in parts)
    return (sum(IND_W[k] * v for k, v in parts.items()) / tw if tw else 0.0), parts


def main():
    sp = os.path.join(HERE, "scored.csv")
    if not os.path.exists(sp):
        print("scored.csv нет")
        return
    df = prepare(pd.read_csv(sp, dtype=str).fillna(""))
    ip = os.path.join(HERE, "indicators.csv")
    ind = pd.read_csv(ip) if os.path.exists(ip) else None
    now = pd.Timestamp.now(tz="UTC").floor("h")

    hist = []
    for t in pd.date_range(now - pd.Timedelta(days=14), now, freq="6h"):
        n, _ = news_score(df[df["t"] <= t], t)
        i, _ = indicator_score(ind[pd.to_datetime(ind["ts"], utc=True) <= t] if ind is not None else None, t)
        hist.append({"ts": t.isoformat(), "news": round(n, 3), "indicators": round(i, 3),
                     "index": round(W_NEWS * n + W_IND * i, 3)})
    pd.DataFrame(hist).to_csv(os.path.join(HERE, "index_history.csv"), index=False)

    n, d = news_score(df, now)
    i, parts = indicator_score(ind, now)
    top = d.reindex(d["contribution"].abs().sort_values(ascending=False).index).head(10) if len(d) else d
    out = {"ts": now.isoformat(), "index": round(W_NEWS * n + W_IND * i, 2),
           "news": round(n, 2), "indicators": round(i, 2), "indicator_parts": parts,
           "top_events": [{"title": r.title, "impact": int(r.impact), "contribution": round(r.contribution, 3),
                           "geo": r.geo, "age_h": round(r.age_h)} for r in top.itertuples()]}
    json.dump(out, open(os.path.join(HERE, "index_now.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"Индекс сейчас: {out['index']:+.2f} (новости {n:+.2f}, индикаторы {i:+.2f})")


if __name__ == "__main__":
    main()


def daily_index(df: pd.DataFrame, ind, start, end, hour: int = 12, min_events: int = 0) -> pd.DataFrame:
    """Индекс на каждый день [start, end) в hour:00 UTC — для отчётов и прогноза.

    min_events: день попадает в ряд, только если в окне 30 дней было не меньше стольких событий
    (иначе индекс «0» значит не «спокойно», а «нет данных»).
    """
    if ind is not None and len(ind):
        ind = ind.copy()
        ind["ts"] = pd.to_datetime(ind["ts"], utc=True, errors="coerce")
    rows = []
    for day in pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end), freq="D", inclusive="left"):
        t = day + pd.Timedelta(hours=hour)
        n, d = news_score(df[df["t"] <= t], t)
        if len(d) < min_events:
            continue
        i, _ = indicator_score(ind[ind["ts"] <= t] if ind is not None and len(ind) else None, t)
        rows.append({"day": day, "news": n, "indicators": i, "index": W_NEWS * n + W_IND * i, "events": len(d)})
    return pd.DataFrame(rows, columns=["day", "news", "indicators", "index", "events"])
