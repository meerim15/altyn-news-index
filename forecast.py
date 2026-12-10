"""
Прогноз индекса внешней среды на 14 дней -> forecast.json

  python forecast.py

Модель «возврат к среднему + сезон» — простая и объяснимая:
  индекс колеблется вокруг своего среднего μ; отклонение от него каждый день
  сохраняется с долей ρ (оценка по истории), остальное «забывается».
  Если истории больше 11 месяцев, добавляется сезонная поправка по месяцу
  (зимой перевалы и дефицит электроэнергии, весной паводки).
  прогноз(t+h) = μ + сезон(t+h) + ρ^h · (сегодня − μ − сезон(сегодня))
  80%-интервал растёт с горизонтом: ±1,28·σ·√((1−ρ^2h)/(1−ρ²)).

Качество проверяется на истории (бэктест): прогноз на 7 дней вперёд из каждого
прошлого дня сравнивается с тем, что было на самом деле, и с наивным прогнозом
«завтра будет как сегодня».
"""

import json
import os

import numpy as np
import pandas as pd

import build_index as bi

HERE = os.path.dirname(os.path.abspath(__file__))
HORIZON = 14
MIN_DAYS = 180         # прогноз включается сам, когда в ряду накопится полгода дней с данными
MIN_EVENTS = 5         # день в ряду, только если в окне 30 дней ≥ 5 событий
SEASON_DAYS = 330      # сезонная поправка — только при истории почти за год
Z80 = 1.2816


def fit(y: pd.Series) -> dict:
    """Параметры модели по ряду y (индекс по дням, DatetimeIndex)."""
    mu = float(y.mean())
    season = {}
    if (y.index[-1] - y.index[0]).days >= SEASON_DAYS:
        for m, part in y.groupby(y.index.month):
            # усадка к нулю: месяц с малым числом дней влияет меньше
            season[int(m)] = float((part.mean() - mu) * len(part) / (len(part) + 30))
    s = np.array([season.get(int(m), 0.0) for m in y.index.month])
    x = y.values - mu - s
    if len(x) >= 3 and np.dot(x[:-1], x[:-1]) > 1e-9:
        rho = float(np.clip(np.dot(x[:-1], x[1:]) / np.dot(x[:-1], x[:-1]), 0.0, 0.98))
    else:
        rho = 0.9
    resid = x[1:] - rho * x[:-1] if len(x) >= 2 else np.array([0.5])
    sigma = float(max(np.std(resid), 0.1))
    return {"mu": mu, "rho": rho, "sigma": sigma, "season": season, "last": float(x[-1]),
            "last_day": y.index[-1]}


def predict(p: dict, horizon: int = HORIZON) -> pd.DataFrame:
    rows = []
    for h in range(1, horizon + 1):
        day = p["last_day"] + pd.Timedelta(days=h)
        mean = p["mu"] + p["season"].get(day.month, 0.0) + p["rho"] ** h * p["last"]
        r2 = p["rho"] ** 2
        spread = Z80 * p["sigma"] * np.sqrt((1 - r2 ** h) / (1 - r2) if r2 < 0.999 else h)
        rows.append({"day": day, "value": float(np.clip(mean, -5, 5)),
                     "low": float(np.clip(mean - spread, -5, 5)), "high": float(np.clip(mean + spread, -5, 5))})
    return pd.DataFrame(rows)


def backtest(y: pd.Series, h: int = 7, max_origins: int = 60) -> dict:
    """Прогноз на h дней из прошлых дней против факта и против «как сегодня»."""
    origins = range(max(21, len(y) - h - max_origins), len(y) - h)
    err_m, err_n = [], []
    for o in origins:
        p = fit(y.iloc[: o + 1])
        f = predict(p, h).iloc[-1]["value"]
        fact = y.iloc[o + h]
        err_m.append(abs(f - fact))
        err_n.append(abs(y.iloc[o] - fact))
    if not err_m:
        return {"origins": 0}
    mae_m, mae_n = float(np.mean(err_m)), float(np.mean(err_n))
    return {"origins": len(err_m), "horizon_days": h, "mae_model": round(mae_m, 3),
            "mae_naive": round(mae_n, 3),
            "better_than_naive_pct": round((1 - mae_m / mae_n) * 100, 1) if mae_n > 0 else None}


def main():
    scored = pd.read_csv(os.path.join(HERE, "scored.csv"), dtype=str).fillna("")
    df = bi.prepare(scored)
    ip = os.path.join(HERE, "indicators.csv")
    ind = pd.read_csv(ip) if os.path.exists(ip) else None
    today = pd.Timestamp.now(tz="UTC").normalize()
    start = df["t"].min() if len(df) else today
    series = bi.daily_index(df, ind, max(start, today - pd.Timedelta(days=730)), today + pd.Timedelta(days=1),
                            min_events=MIN_EVENTS)
    y = series.set_index("day")["index"]
    out = {"made_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="minutes"),
           "method": "возврат к среднему + сезонная поправка по месяцу",
           "history_days": int(len(y)), "horizon_days": HORIZON}

    if len(y) < MIN_DAYS:
        out["status"] = "мало истории"
        out["note"] = (f"Прогноз включится автоматически, когда накопится история: сейчас {len(y)} дн. "
                       f"с данными, нужно не меньше {MIN_DAYS}. Модель и проверка точности уже готовы.")
        out["forecast"] = []
    else:
        p = fit(y)
        fc = predict(p)
        out.update({
            "status": "ok",
            "mean_level": round(p["mu"], 3), "persistence": round(p["rho"], 3),
            "daily_noise": round(p["sigma"], 3), "seasonal": bool(p["season"]),
            "season_by_month": {str(k): round(v, 3) for k, v in sorted(p["season"].items())},
            "today": round(float(y.iloc[-1]), 3),
            "forecast": [{"date": r.day.strftime("%Y-%m-%d"), "value": round(r.value, 2),
                          "low": round(r.low, 2), "high": round(r.high, 2)} for r in fc.itertuples()],
            "backtest": backtest(y),
        })
        half = np.log(0.5) / np.log(p["rho"]) if 0 < p["rho"] < 1 else None
        week = fc.iloc[6]
        out["summary"] = (f"Через неделю индекс ожидается около {week.value:+.1f} "
                          f"(80% интервал от {week.low:+.1f} до {week.high:+.1f})."
                          + (f" Отклонение от среднего {p['mu']:+.1f} уходит наполовину за {half:.0f} дн."
                             if half and half < 60 else ""))
    out["history"] = [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
                      for d, v in y.tail(120).items()]
    json.dump(out, open(os.path.join(HERE, "forecast.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(out.get("summary") or out.get("note"))
    if out.get("backtest"):
        print("Бэктест:", out["backtest"])


if __name__ == "__main__":
    main()
