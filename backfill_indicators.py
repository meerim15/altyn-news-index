"""Докачка истории внешних индикаторов за прошлые дни -> indicators.csv.

Зачем: индекс считает отклонение золота и курса от среднего за 90 дней.
Пока в indicators.csv всего несколько строк, эта часть индекса почти не работает.

Источники (бесплатные, без ключа):
  золото   — Yahoo Finance GC=F, дневные цены закрытия
  USD/KGS  — Yahoo Finance KGS=X, дневные цены (запасной: архив НБКР по дням)
  погода   — архив Open-Meteo, значение на 12:00 UTC у Джеруя

Запуск:
  python backfill_indicators.py            # 90 дней
  python backfill_indicators.py --days 30

Строки, которые уже есть (тот же день), не дублируются. Если источник недоступен,
скрипт пишет предупреждение и сохраняет то, что удалось получить.
"""
import os
import sys
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "indicators.csv")
FIELDS = ["ts", "gold_usd", "usd_kgs", "temp_c", "wind_ms", "precip_mm"]
UA = {"User-Agent": "Mozilla/5.0"}
T = 30
LAT, LON = 42.5, 72.3  # Джеруй


def yahoo_daily(ticker: str, days: int) -> pd.Series:
    """Дневные цены закрытия с Yahoo: индекс — дата (UTC)."""
    rng = "1y" if days > 90 else "3mo" if days > 30 else "1mo"
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
                     params={"range": rng, "interval": "1d"}, headers=UA, timeout=T)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).date
    close = res["indicators"]["quote"][0]["close"]
    s = pd.Series(close, index=ts, dtype="float64").dropna()
    return s[~s.index.duplicated(keep="last")]


def nbkr_usd(days: int) -> pd.Series:
    """Запасной путь для курса: официальный курс НБКР за каждый день (медленнее)."""
    out = {}
    for i in range(days):
        d = date.today() - timedelta(days=i)
        try:
            r = requests.get("https://www.nbkr.kg/XML/daily.xml",
                             params={"date": d.strftime("%d.%m.%Y")}, timeout=T)
            for c in ET.fromstring(r.content).iter("Currency"):
                if c.get("ISOCode") == "USD":
                    out[d] = float(c.find("Value").text.replace(",", "."))
        except Exception:
            continue
    return pd.Series(out, dtype="float64").sort_index()


def weather_daily(days: int) -> pd.DataFrame:
    """Погода у рудника в 12:00 UTC каждого дня из архива Open-Meteo."""
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=days)
    r = requests.get("https://archive-api.open-meteo.com/v1/archive",
                     params={"latitude": LAT, "longitude": LON,
                             "start_date": start.isoformat(), "end_date": end.isoformat(),
                             "hourly": "temperature_2m,wind_speed_10m,precipitation",
                             "wind_speed_unit": "ms", "timezone": "UTC"}, timeout=T)
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h = h[h["time"].dt.hour == 12]
    h.index = h["time"].dt.date
    return h.rename(columns={"temperature_2m": "temp_c", "wind_speed_10m": "wind_ms",
                             "precipitation": "precip_mm"})[["temp_c", "wind_ms", "precip_mm"]]


def safe(name, fn, *a):
    try:
        v = fn(*a)
        print(f"  {name}: {len(v)} дней")
        return v
    except Exception as e:
        print(f"  [!] {name}: недоступно — {type(e).__name__} {e}")
        return None


def main():
    days = 90
    if "--days" in sys.argv:
        days = int(sys.argv[sys.argv.index("--days") + 1])
    print(f"Докачка индикаторов за {days} дней")

    gold = safe("золото (Yahoo GC=F)", yahoo_daily, "GC=F", days)
    usd = safe("USD/KGS (Yahoo KGS=X)", yahoo_daily, "KGS=X", days)
    if usd is None or usd.empty:
        usd = safe("USD/KGS (архив НБКР)", nbkr_usd, days)
    wx = safe("погода (архив Open-Meteo)", weather_daily, days)

    first_day = date.today() - timedelta(days=days)
    all_days = sorted({d for s in (gold, usd) if s is not None for d in s.index}
                      | (set(wx.index) if wx is not None else set()))
    all_days = [d for d in all_days if d >= first_day and d < date.today()]

    rows = []
    for d in all_days:
        row = {"ts": datetime(d.year, d.month, d.day, 12, tzinfo=timezone.utc).isoformat(timespec="minutes"),
               "gold_usd": gold.get(d, "") if gold is not None else "",
               "usd_kgs": usd.get(d, "") if usd is not None else ""}
        for c in ("temp_c", "wind_ms", "precip_mm"):
            row[c] = wx.at[d, c] if wx is not None and d in wx.index else ""
        rows.append(row)
    new = pd.DataFrame(rows, columns=FIELDS)

    old = pd.read_csv(OUT, dtype=str) if os.path.exists(OUT) else pd.DataFrame(columns=FIELDS)
    old_days = set(pd.to_datetime(old["ts"], utc=True, errors="coerce").dt.date)
    new = new[~pd.to_datetime(new["ts"], utc=True).dt.date.isin(old_days)]

    out = pd.concat([old, new.astype(str).replace("nan", "")], ignore_index=True)
    out["_t"] = pd.to_datetime(out["ts"], utc=True, errors="coerce")
    out = out.sort_values("_t").drop(columns="_t")
    out.to_csv(OUT, index=False, encoding="utf-8")
    print(f"Добавлено дней: {len(new)}. Всего строк в indicators.csv: {len(out)}")


if __name__ == "__main__":
    main()
