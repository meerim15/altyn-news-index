"""
Дайджест для руководителя и срочные оповещения в Telegram.

  python digest.py daily    # утренняя сводка -> digests/ГГГГ-ММ-ДД.md (+ Telegram)
  python digest.py urgent   # события с оценкой -4 и ниже, о которых ещё не сообщали

Telegram включается, когда заданы переменные окружения TELEGRAM_BOT_TOKEN и
TELEGRAM_CHAT_ID (на GitHub: Settings -> Secrets and variables -> Actions).
Получателей можно несколько через запятую: 111111111,222222222,-1001234567890,@altyn_digest.
Без них сводка просто сохраняется в архив и печатается.
DASHBOARD_URL (необязательно) — ссылка на экран руководителя в конце сообщения.
"""

import html
import json
import os
import sys
from datetime import timedelta, timezone

import pandas as pd
import requests

from dedup import norm, similar

HERE = os.path.dirname(os.path.abspath(__file__))
BISHKEK = timezone(timedelta(hours=6))
URGENT_AT = -4            # с какой оценки событие считается срочным
URGENT_WINDOW_H = 24      # о событиях старше суток срочно не пишем
SENT_FILE = os.path.join(HERE, "alerts_sent.txt")


def zone(v: float) -> str:
    if v >= 1:
        return "🟢 благоприятно"
    if v >= -1:
        return "🟡 нейтрально"
    if v >= -2.5:
        return "🟠 требует внимания"
    return "🔴 риск, нужна реакция руководства"


def recipients():
    """TELEGRAM_CHAT_ID может содержать несколько получателей через запятую:
    личные id, id группы (с минусом) или @имя_канала."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chats = [c.strip() for c in os.environ.get("TELEGRAM_CHAT_ID", "").split(",") if c.strip()]
    return token, chats


def send(text: str) -> bool:
    token, chats = recipients()
    if not token or not chats:
        print("[telegram] не настроен, сообщение не отправлено")
        return False
    ok_any = False
    for chat in chats:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=20,
                          json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                                "disable_web_page_preview": True})
        if r.ok:
            ok_any = True
        else:   # один получатель не нажал Start — остальным всё равно отправляем
            print(f"[telegram] ошибка для {chat[:4]}…:", r.status_code, r.text[:200])
    return ok_any


def send_photo(path: str, caption: str = "") -> bool:
    token, chats = recipients()
    if not token or not chats or not os.path.exists(path):
        return False
    ok_any = False
    for chat in chats:
        with open(path, "rb") as f:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto", timeout=30,
                              data={"chat_id": chat, "caption": caption, "parse_mode": "HTML"},
                              files={"photo": f})
        if r.ok:
            ok_any = True
        else:
            print(f"[telegram] ошибка фото для {chat[:4]}…:", r.status_code, r.text[:200])
    return ok_any


def forecast_line() -> str:
    p = os.path.join(HERE, "forecast.json")
    if not os.path.exists(p):
        return ""
    f = json.load(open(p, encoding="utf-8"))
    if f.get("status") != "ok" or len(f.get("forecast", [])) < 7:
        return ""
    w = f["forecast"][6]
    return f"Прогноз на неделю: {w['value']:+.1f} (от {w['low']:+.1f} до {w['high']:+.1f})"


def load_scored() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(HERE, "scored.csv"), dtype=str).fillna("")
    df["impact"] = pd.to_numeric(df["impact"], errors="coerce").fillna(0).astype(int)
    df["t"] = pd.to_datetime(df["published"], utc=True, errors="coerce")
    return df[(df["relevant"] == "True") & df["t"].notna()]


def unique_events(df: pd.DataFrame, also_seen=()) -> pd.DataFrame:
    """Оставляет по одной новости на событие: похожие заголовки считаются одним событием."""
    kept, keys = [], [norm(t) for t in also_seen]
    for idx, title in df["title"].items():
        k = norm(title)
        if any(similar(k, other) for other in keys):
            continue
        keys.append(k)
        kept.append(idx)
    return df.loc[kept]


def short_title(t: str, n: int = 110) -> str:
    t = t.rsplit(" - ", 1)[0] if " - " in t[-45:] else t
    return t if len(t) <= n else t[: n - 1] + "…"


def depts(s: str, k: int = 2) -> str:
    parts = [p.split(" (")[0] for p in s.split("; ") if p][:k]
    return ", ".join(parts)


def indicators_line() -> str:
    p = os.path.join(HERE, "indicators.csv")
    if not os.path.exists(p):
        return ""
    ind = pd.read_csv(p)
    ind["ts"] = pd.to_datetime(ind["ts"], utc=True, errors="coerce")
    ind = ind.dropna(subset=["ts"]).sort_values("ts")
    if ind.empty:
        return ""
    last = ind.iloc[-1]
    day_ago = ind[ind["ts"] <= last["ts"] - pd.Timedelta(hours=20)]
    out = []
    g = pd.to_numeric(last.get("gold_usd"), errors="coerce")
    if pd.notna(g):
        txt = f"золото ${g:,.0f}".replace(",", " ")
        g0 = pd.to_numeric(day_ago.iloc[-1]["gold_usd"], errors="coerce") if len(day_ago) else None
        if g0 and pd.notna(g0):
            txt += f" ({(g / g0 - 1) * 100:+.1f}% за сутки)"
        out.append(txt)
    u = pd.to_numeric(last.get("usd_kgs"), errors="coerce")
    if pd.notna(u):
        out.append(f"USD/KGS {u:.2f}")
    t = pd.to_numeric(last.get("temp_c"), errors="coerce")
    w = pd.to_numeric(last.get("wind_ms"), errors="coerce")
    if pd.notna(t):
        out.append(f"Джеруй {t:+.0f}°C" + (f", ветер {w:.0f} м/с" if pd.notna(w) else ""))
    return " · ".join(out)


def daily():
    now_json = json.load(open(os.path.join(HERE, "index_now.json"), encoding="utf-8"))
    hist = pd.read_csv(os.path.join(HERE, "index_history.csv"))
    hist["ts"] = pd.to_datetime(hist["ts"], utc=True)
    value = float(now_json["index"])
    day_ago = hist[hist["ts"] <= hist["ts"].max() - pd.Timedelta(hours=24)]
    delta = f" ({value - day_ago.iloc[-1]['index']:+.2f} за сутки)" if len(day_ago) else ""

    df = load_scored()
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=24)
    day = df[df["t"] >= since].copy()
    day = unique_events(day.reindex(day["impact"].abs().sort_values(ascending=False).index))
    neg = day[day["impact"] < 0].sort_values("impact").head(3)
    pos = day[day["impact"] > 0].sort_values("impact", ascending=False).head(2)

    local = pd.Timestamp.now(tz=BISHKEK)
    lines = [f"<b>Альянс Алтын · дайджест {local:%d.%m.%Y}</b>",
             f"Индекс внешней среды: <b>{value:+.1f}</b>{delta}",
             zone(value)]
    if forecast_line():
        lines.append(forecast_line())
    lines.append("")
    if len(neg) or len(pos):
        lines.append("<b>Главное за сутки</b>")
        for r in pd.concat([neg, pos]).itertuples():
            d = depts(r.departments)
            lines.append(f"{'🔻' if r.impact < 0 else '🔺'} {r.impact:+d} {html.escape(short_title(r.title))}"
                         + (f" — <i>{html.escape(d)}</i>" if d else ""))
    else:
        lines.append("За сутки событий с влиянием на компанию не было.")
    ind = indicators_line()
    if ind:
        lines += ["", "Показатели: " + html.escape(ind)]
    if os.environ.get("DASHBOARD_URL"):
        lines += ["", f"Подробнее: {os.environ['DASHBOARD_URL']}"]
    text = "\n".join(lines)

    os.makedirs(os.path.join(HERE, "digests"), exist_ok=True)
    path = os.path.join(HERE, "digests", f"{local:%Y-%m-%d}.md")
    md = (text.replace("<b>", "**").replace("</b>", "**").replace("<i>", "_").replace("</i>", "_"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html.unescape(md).replace("\n", "  \n") + "\n")
    print(text)
    print(f"\nСохранено в архив: digests/{local:%Y-%m-%d}.md")
    send(text)


def urgent():
    sent = set(open(SENT_FILE, encoding="utf-8").read().split()) if os.path.exists(SENT_FILE) else set()
    df = load_scored()
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=URGENT_WINDOW_H)
    hot = df[(df["impact"] <= URGENT_AT) & (df["t"] >= since) & ~df["id"].isin(sent)].copy()
    hot = unique_events(hot.sort_values("t"), also_seen=df[df["id"].isin(sent)]["title"])
    print(f"Срочных событий: {len(hot)}")
    newly = []
    for r in hot.itertuples():
        d = depts(r.departments, 3)
        text = (f"🚨 <b>Срочно · оценка {r.impact:+d}</b>\n{html.escape(short_title(r.title, 200))}"
                + (f"\nЗатронуты: {html.escape(d)}" if d else "")
                + (f"\n<a href=\"{html.escape(r.link)}\">Источник</a>" if r.link else ""))
        print(text, "\n")
        if send(text):
            newly.append(r.id)
    with open(SENT_FILE, "a", encoding="utf-8") as f:   # файл есть всегда, даже пустой
        for i in newly:
            f.write(i + "\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "daily"
    {"daily": daily, "urgent": urgent}[mode]()
