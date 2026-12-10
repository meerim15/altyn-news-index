"""
Сборщик новостей для кейса «Альянс Алтын».

Что делает:
  - обходит RSS-ленты Google News (запросы по категориям риска,
    подразделениям, мировым темам + широкие ленты сайтов);
  - новые новости дописывает в news.csv;
  - дубли пропускает (по ссылке и по заголовку);
  - новости старше 30 дней пропускает (историю докачивает backfill.py);
  - если какой-то источник упал, пишет ошибку и идёт дальше.

Запуск:
  python collector.py          # работает постоянно, пока не нажмёшь Ctrl+C
  python collector.py --once   # один проход и выход (так запускает GitHub Actions)
"""

import csv
import hashlib
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import feedparser
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(HERE, "news.csv")
INTERVAL_MINUTES = 15          # как часто проверять ленты в режиме без --once
MAX_AGE_DAYS = 30              # новости старше этого не собираем


def gn(query, lang="ru", days=2):
    """Ссылка на Google News RSS по запросу, только свежие новости."""
    q = quote(f"{query} when:{days}d")
    if lang == "en":
        return f"https://news.google.com/rss/search?q={q}&hl=en&gl=US&ceid=US:en"
    return f"https://news.google.com/rss/search?q={q}&hl=ru&gl=KG&ceid=KG:ru"


FEEDS = {
    # --- Сама компания ---
    "company":        gn('"Альянс Алтын" OR Джеруй'),
    "company_en":     gn("Jerooy gold", lang="en", days=7),

    # --- Экономический ---
    "eco_gold":       gn('"цена золота" OR "золото подорожало" OR "золото подешевело"'),
    "eco_rate":       gn('Нацбанк "учетная ставка" OR "курс доллара" Кыргызстан'),
    "eco_fuel":       gn("дизельное топливо цены Кыргызстан"),
    "eco_duty":       gn("пошлина ввоз оборудования Кыргызстан OR ЕАЭС"),

    # --- Политический ---
    "pol_subsoil":    gn("недропользование OR недра закон Кыргызстан"),
    "pol_license":    gn("лицензия месторождение Кыргызстан"),
    "pol_mining":     gn("горнодобывающая отрасль Кыргызстан"),

    # --- Социальный ---
    "soc_talas":      gn("Талас жители рудник OR месторождение"),
    "soc_protest":    gn("митинг OR протест рудник Кыргызстан"),

    # --- Технологический ---
    "tech_power":     gn("отключения электроэнергии Кыргызстан"),
    "tech_pass":      gn('"Тоо-Ашуу" OR "перевал Отмок" OR "Бишкек — Талас"'),
    "tech_cyber":     gn("кибератака Кыргызстан"),

    # --- Природный ---
    "nat_quake":      gn("землетрясение Кыргызстан OR Талас"),
    "nat_hazard":     gn("сель OR лавина OR паводок Таласская область"),
    "nat_water":      gn("маловодье ГЭС Кыргызстан"),

    # --- Подразделения, не покрытые категориями ---
    "dep_hr":         gn("зарплаты горняков OR вахтовый метод OR отток специалистов Кыргызстан"),
    "dep_safety":     gn("несчастный случай рудник OR авария шахта Кыргызстан"),
    "dep_ecology":    gn("экология горнодобыча OR хвостохранилище Кыргызстан"),
    "dep_security":   gn("хищение золота OR охрана месторождения Кыргызстан"),
    "dep_it":         gn("связь интернет сбой Кыргызстан OR цифровизация горнодобычи"),
    "dep_medical":    gn("эпидемия OR вспышка заболевания Кыргызстан"),
    "dep_build":      gn("строительство дороги Талас OR ремонт трассы Бишкек Талас"),
    "dep_tech":       gn("новая технология извлечения золота", days=7),

    # --- Мировые новости ---
    "w_gold":         gn("gold price OR central banks gold buying", lang="en"),
    "w_fed":          gn("Federal Reserve interest rate decision", lang="en"),
    "w_dollar":       gn("US dollar index", lang="en"),
    "w_oil":          gn("oil price Brent", lang="en"),
    "w_mining":       gn("gold mining industry news", lang="en"),
    "w_sanctions":    gn("санкции Россия Китай поставки оборудования"),
    "w_centasia":     gn("Central Asia mining OR Kyrgyzstan economy", lang="en", days=7),
    "w_tech":         gn("gold mining technology cyanide OR heap leaching", lang="en", days=7),
    "w_ru_gold":      gn('"мировые цены на золото" OR "золото на бирже"'),

    # --- Широкие ленты: чтобы не пропустить неожиданное и для нулевых новостей ---
    "24.kg":          gn("site:24.kg", days=1),
    "kaktus.media":   gn("site:kaktus.media", days=1),
    "akipress":       gn("site:akipress.org", days=1),
    "kabar.kg":       gn("site:kabar.kg", days=1),
    "rss_24kg":     "https://24.kg/rss/",
    "rss_kabar":    "https://www.kabar.kg/rss/",
    "rss_knews":    "https://knews.kg/feed/",
    "rss_kloop":    "https://kloop.kg/feed/",
    "rss_vesti":    "https://vesti.kg/?format=feed&type=rss",
    "rss_vb":       "https://www.vb.kg/?rss",

        "economist.kg": gn("site:economist.kg", days=1),
    "vb.kg":        gn("site:vb.kg", days=1),
    "knews.kg":     gn("site:knews.kg", days=1),
    "kloop.kg":     gn("site:kloop.kg", days=1),
    "sputnik.kg":   gn("site:ru.sputnik.kg", days=1),
    "azattyk":      gn("site:rus.azattyk.org", days=1),
}

COLUMNS = ["id", "source", "title", "summary", "link", "published", "collected_at"]

HEADERS = {"User-Agent": "Mozilla/5.0 (news-collector for student project)"}

# ---------- ФУНКЦИИ ----------


def make_id(link: str, title: str) -> str:
    """Короткий уникальный ключ новости — чтобы не записать её дважды."""
    return hashlib.md5((link or title).encode("utf-8")).hexdigest()[:16]


def load_seen_ids() -> set:
    """Читаем id и заголовки уже сохранённых новостей из CSV."""
    seen = set()
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                seen.add(row["id"])
                seen.add(row["title"].strip().lower())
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
    now = datetime.now(timezone.utc)
    oldest = now - timedelta(days=MAX_AGE_DAYS)

    for name, url in FEEDS.items():
        for e in fetch_feed(name, url):
            title = (e.get("title") or "").strip()
            link = e.get("link", "")
            nid = make_id(link, title)
            if not title or nid in seen or title.lower() in seen:
                continue
            pub = to_iso(e)
            if pub and datetime.fromisoformat(pub) < oldest:
                continue
            seen.add(nid)
            seen.add(title.lower())
            new_rows.append({
                "id": nid,
                "source": name,
                "title": title,
                "summary": (e.get("summary") or "").strip(),
                "link": link,
                "published": pub,
                "collected_at": now.isoformat(),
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
