"""Внешние индикаторы: золото, USD/KGS, погода в Таласе -> indicators.csv.

Каждый индикатор берётся из цепочки источников: упал первый — пробуем следующий.
Если не получилось ничего, колонка остаётся пустой, система не падает.
"""
import csv
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "indicators.csv")
FIELDS = ["ts", "gold_usd", "usd_kgs", "temp_c", "wind_ms", "precip_mm"]
T = 15


def gold():
    chain = [
        lambda: requests.get("https://api.gold-api.com/price/XAU", timeout=T).json()["price"],
        lambda: requests.get("https://query1.finance.yahoo.com/v8/finance/chart/GC=F",
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=T
                             ).json()["chart"]["result"][0]["meta"]["regularMarketPrice"],
    ]
    return first(chain)


def usd_kgs():
    def nbkr():
        r = requests.get("https://www.nbkr.kg/XML/daily.xml", timeout=T)
        for c in ET.fromstring(r.content).iter("Currency"):
            if c.get("ISOCode") == "USD":
                return float(c.find("Value").text.replace(",", "."))
    chain = [nbkr,
             lambda: requests.get("https://api.frankfurter.app/latest?from=USD&to=KGS",
                                  timeout=T).json()["rates"]["KGS"]]
    return first(chain)


def weather():
    """Джеруй ~ 42.5 с.ш., 72.3 в.д."""
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast",
                         params={"latitude": 42.5, "longitude": 72.3,
                                 "current": "temperature_2m,wind_speed_10m,precipitation",
                                 "wind_speed_unit": "ms"}, timeout=T).json()["current"]
        return r["temperature_2m"], r["wind_speed_10m"], r["precipitation"]
    except Exception as e:
        print("[weather]", e)
        return "", "", ""


def first(chain):
    for fn in chain:
        try:
            v = fn()
            if v is not None:
                return float(v)
        except Exception as e:
            print("[indicator]", type(e).__name__, e)
    return ""


def main():
    t, w, p = weather()
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="minutes"),
           "gold_usd": gold(), "usd_kgs": usd_kgs(), "temp_c": t, "wind_ms": w, "precip_mm": p}
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        wr.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
