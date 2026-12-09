"""
Докачка новостей за прошлый период (по умолчанию — за год).

Запускается ОДИН РАЗ у себя на компьютере, не на GitHub.
Идёт по дням назад и просит у Google News новости за каждый день.
Новости дописываются в тот же news.csv, дубли пропускаются.

Если прервать (Ctrl+C или выключить ноутбук) — при следующем запуске
продолжит с того места, где остановился (прогресс в backfill_done.txt).

Запуск:
  python backfill.py              # за 365 дней
  python backfill.py --days 30    # за 30 дней (для пробы)
"""

import csv
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from urllib.parse import quote

from collector import COLUMNS, CSV_FILE, fetch_feed, load_seen_ids, make_id, to_iso

HERE = os.path.dirname(os.path.abspath(__file__))
DONE_FILE = os.path.join(HERE, "backfill_done.txt")
PAUSE_SEC = 2          # пауза между запросами, чтобы Google не заблокировал

# Широкие ленты: все новости сайта, по ОДНОМУ дню (сайт пишет до ~100 новостей в день)
DAILY = {
    "24.kg":        "site:24.kg",
    "kaktus.media": "site:kaktus.media",
    "akipress":     "site:akipress.org",
    "kabar.kg":     "site:kabar.kg",
}

# Тематические запросы: новостей мало, поэтому берём по НЕДЕЛЕ
WEEKLY = {
    "company":     '"Альянс Алтын" OR Джеруй',
    "eco_gold":    '"цена золота" OR "золото подорожало" OR "золото подешевело"',
    "eco_rate":    'Нацбанк "учетная ставка" OR "курс доллара" Кыргызстан',
    "eco_fuel":    "дизельное топливо цены Кыргызстан",
    "eco_duty":    "пошлина ввоз оборудования Кыргызстан OR ЕАЭС",
    "pol_subsoil": "недропользование OR недра закон Кыргызстан",
    "pol_license": "лицензия месторождение Кыргызстан",
    "pol_mining":  "горнодобывающая отрасль Кыргызстан",
    "soc_talas":   "Талас жители рудник OR месторождение",
    "soc_protest": "митинг OR протест рудник Кыргызстан",
    "tech_power":  "отключения электроэнергии Кыргызстан",
    "tech_pass":   '"Тоо-Ашуу" OR "перевал Отмок" OR "Бишкек — Талас"',
    "tech_cyber":  "кибератака Кыргызстан",
    "nat_quake":   "землетрясение Кыргызстан OR Талас",
    "nat_hazard":  "сель OR лавина OR паводок Таласская область",
    "nat_water":   "маловодье ГЭС Кыргызстан",
    "dep_hr":      "зарплаты горняков OR вахтовый метод OR отток специалистов Кыргызстан",
    "dep_safety":  "несчастный случай рудник OR авария шахта Кыргызстан",
    "dep_ecology": "экология горнодобыча OR хвостохранилище Кыргызстан",
    "dep_medical": "эпидемия OR вспышка заболевания Кыргызстан",
}


def gn_range(query: str, start: date, end: date) -> str:
    """Ссылка Google News RSS на новости между датами start и end."""
    q = quote(f"{query} after:{start.isoformat()} before:{end.isoformat()}")
    return f"https://news.google.com/rss/search?q={q}&hl=ru&gl=KG&ceid=KG:ru"


def load_done() -> set:
    if not os.path.exists(DONE_FILE):
        return set()
    with open(DONE_FILE, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def mark_done(key: str):
    with open(DONE_FILE, "a", encoding="utf-8") as f:
        f.write(key + "\n")


def save_rows(rows: list):
    if not rows:
        return
    write_header = not os.path.exists(CSV_FILE)
    with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if write_header:
            w.writeheader()
        w.writerows(rows)


def fetch_period(name: str, query: str, start: date, end: date, seen: set) -> int:
    entries = fetch_feed(name, gn_range(query, start, end))
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for e in entries:
        title = (e.get("title") or "").strip()
        link = e.get("link", "")
        nid = make_id(link, title)
        if not title or nid in seen or title.lower() in seen:
            continue
        seen.add(nid)
        seen.add(title.lower())
        rows.append({
            "id": nid, "source": name, "title": title,
            "summary": (e.get("summary") or "").strip(),
            "link": link, "published": to_iso(e), "collected_at": now,
        })
    save_rows(rows)
    return len(rows)


def main():
    days = 365
    if "--days" in sys.argv:
        days = int(sys.argv[sys.argv.index("--days") + 1])

    today = date.today()
    first = today - timedelta(days=days)
    seen = load_seen_ids()
    done = load_done()
    total = 0

    # Тематические запросы по неделям
    for name, query in WEEKLY.items():
        d = first
        while d < today:
            end = min(d + timedelta(days=7), today)
            key = f"{name}|{d}"
            if key not in done:
                n = fetch_period(name, query, d, end, seen)
                total += n
                mark_done(key)
                print(f"{name:12} {d} … {end}: +{n}")
                time.sleep(PAUSE_SEC)
            d = end

    # Широкие ленты по дням
    for name, query in DAILY.items():
        d = first
        while d < today:
            end = d + timedelta(days=1)
            key = f"{name}|{d}"
            if key not in done:
                n = fetch_period(name, query, d, end, seen)
                total += n
                mark_done(key)
                print(f"{name:12} {d}: +{n}")
                time.sleep(PAUSE_SEC)
            d = end

    print(f"\nГотово. Добавлено новостей: {total}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nОстановлено. При следующем запуске продолжу с этого места.")
