"""
Сборщик новостей для кейса «Альянс Алтын».

Что делает:
  - каждые N минут обходит RSS-ленты;
  - новые новости дописывает в news.csv;
  - дубли пропускает (по ссылке и по заголовку);
  - если какой-то источник упал, пишет ошибку и идёт дальше.

Запуск:
  pip install feedparser requests pandas
  python collector.py          # работает постоянно, пока не нажмёшь Ctrl+C
  python collector.py --once   # один проход и выход (удобно для Планировщика задач)
"""

import csv
import hashlib
import os
import sys
import time
from datetime import datetime, timezone

import feedparser
import requests

# ---------- НАСТРОЙКИ ----------

CSV_FILE = "news.csv"
INTERVAL_MINUTES = 15          # как часто проверять ленты

# Google News RSS: стабильно работает и умеет фильтровать по сайту и словам.
GN = "https://news.google.com/rss/search?q={q}&hl=ru&gl=KG&ceid=KG:ru"

FEEDS = {
    # Кыргызские СМИ (через Google News, фильтр по сайту)
    "24.kg":        GN.format(q="site:24.kg"),
    "kaktus.media": GN.format(q="site:kaktus.media"),
    "akipress":     GN.format(q="site:akipress.org"),
    "kabar.kg":     GN.format(q="site:kabar.kg"),
    # Тематические запросы — то, что важно для золотодобычи
    "gn_gold_kg":   GN.format(q="золото+Кыргызстан"),
    "gn_jerooy":    GN.format(q="Джеруй+OR+Талас+рудник"),
    "gn_energy":    GN.format(q="электроэнергия+Кыргызстан+отключения"),
    "gn_pass":      GN.format(q="перевал+Тоо-Ашуу+OR+Отмок"),
    "gn_gold_world": "https://news.google.com/rss/search?q=gold+price&hl=en&gl=US&ceid=US:en",
    # Прямые RSS сайтов можно добавить сюда, когда проверишь адрес в браузере:
    # "24.kg_rss": "https://24.kg/rss/",
}

COLUMNS = ["id", "source", "title", "summary", "link", "published", "collected_at"]

HEADERS = {"User-Agent": "Mozilla/5.0 (news-collector for student project)"}

# ---------- ФУНКЦИИ ----------


def make_id(link: str, title: str) -> str:
    """Короткий уникальный ключ новости — чтобы не записать её дважды."""
    return hashlib.md5((link or title).encode("utf-8")).hexdigest()[:16]


def load_seen_ids() -> set:
    """Читаем id уже сохранённых новостей из CSV."""
    seen = set()
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                seen.add(row["id"])
                seen.add(row["title"].strip().lower())  # дубль по заголовку
    return seen


def to_iso(entry) -> str:
    """Дата публикации в одном формате (UTC)."""
    t = entry.get("published_parsed") or entry.get("updated_parsed")
    if t:
        return datetime(*t[:6], tzinfo=timezone.utc).isoformat()
    return ""


def fetch_feed(name: str, url: str) -> list:
    """Скачиваем одну ленту. При ошибке возвращаем пустой список."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        feed = feedparser.parse(r.content)
        return feed.entries
    except Exception as e:
        print(f"  [!] {name}: ошибка — {e}")
        return []


def collect_once(seen: set) -> int:
    """Один проход по всем лентам. Возвращает число новых новостей."""
    new_rows = []
    now = datetime.now(timezone.utc).isoformat()

    for name, url in FEEDS.items():
        entries = fetch_feed(name, url)
        for e in entries:
            title = (e.get("title") or "").strip()
            link = e.get("link", "")
            nid = make_id(link, title)
            if not title or nid in seen or title.lower() in seen:
                continue
            seen.add(nid)
            seen.add(title.lower())
            new_rows.append({
                "id": nid,
                "source": name,
                "title": title,
                "summary": (e.get("summary") or "").strip(),
                "link": link,
                "published": to_iso(e),
                "collected_at": now,
            })

    if new_rows:
        write_header = not os.path.exists(CSV_FILE)
        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if write_header:
                w.writeheader()
            w.writerows(new_rows)
    return len(new_rows)


def main():
    once = "--once" in sys.argv
    seen = load_seen_ids()
    print(f"В базе уже {len(seen) // 2} новостей. Старт сбора.")

    while True:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        n = collect_once(seen)
        print(f"[{stamp}] новых новостей: {n}")
        if once:
            break
        time.sleep(INTERVAL_MINUTES * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nОстановлено.")
