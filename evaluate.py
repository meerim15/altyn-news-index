"""Валидация. Два шага:
  python evaluate.py sample   -> labeling.csv: 120 новостей для ручной разметки командой
  python evaluate.py score    -> метрики по размеченному labeling.csv
В labeling.csv заполните колонки true_relevant (0/1) и true_impact (-5..5).
"""
import sys

import pandas as pd

N = 120


def sample():
    df = pd.read_csv("scored.csv", dtype=str).fillna("")
    df["relevant"] = df["relevant"] == "True"
    df["impact"] = pd.to_numeric(df["impact"], errors="coerce").fillna(0)
    parts = [df[df.relevant & (df.impact < 0)].sample(min(40, (df.relevant & (df.impact < 0)).sum()), random_state=1),
             df[df.relevant & (df.impact > 0)].sample(min(30, (df.relevant & (df.impact > 0)).sum()), random_state=1),
             df[df.relevant & (df.impact == 0)].sample(min(20, (df.relevant & (df.impact == 0)).sum()), random_state=1),
             df[~df.relevant].sample(min(30, (~df.relevant).sum()), random_state=1)]
    s = pd.concat(parts)[["id", "title", "impact", "relevant", "explanation"]]
    s["true_relevant"] = ""
    s["true_impact"] = ""
    s.to_csv("labeling.csv", index=False, encoding="utf-8-sig")
    print(f"Записано {len(s)} строк в labeling.csv — разметьте true_relevant и true_impact")


def score():
    d = pd.read_csv("labeling.csv", dtype=str).fillna("")
    d = d[d.true_relevant != ""]
    pr = (d.relevant == "True").astype(int)
    tr = d.true_relevant.astype(int)
    tp, fp, fn = ((pr == 1) & (tr == 1)).sum(), ((pr == 1) & (tr == 0)).sum(), ((pr == 0) & (tr == 1)).sum()
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print(f"Релевантность: precision {p:.2f}, recall {r:.2f}, F1 {2*p*r/max(p+r,1e-9):.2f}")
    m = d[(d.true_impact != "") & (tr == 1)]
    if len(m):
        a, b = pd.to_numeric(m.impact), pd.to_numeric(m.true_impact)
        nz = b != 0
        print(f"Знак совпал: {((a[nz] > 0) == (b[nz] > 0)).mean():.2f}; MAE: {(a - b).abs().mean():.2f}; "
              f"Spearman: {a.corr(b, method='spearman'):.2f}")


if __name__ == "__main__":
    {"sample": sample, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "sample"]()
