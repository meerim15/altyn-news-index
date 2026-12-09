"""Чувствительность индекса: веса категорий ±20% -> насколько меняется текущее значение."""
import pandas as pd

import build_index as bi

df = bi.prepare(pd.read_csv("scored.csv", dtype=str).fillna(""))
now = pd.Timestamp.now(tz="UTC").floor("h")
base, _ = bi.news_score(df, now)
print(f"База: {base:+.3f}")
orig = dict(bi.CAT_W)
for c in orig:
    for k in (0.8, 1.2):
        bi.CAT_W.clear(); bi.CAT_W.update(orig); bi.CAT_W[c] = orig[c] * k
        v, _ = bi.news_score(df, now)
        print(f"{c} x{k}: {v:+.3f} (Δ {v - base:+.3f})")
bi.CAT_W.clear(); bi.CAT_W.update(orig)
