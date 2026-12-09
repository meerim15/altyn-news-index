import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import pytest

import scorer

scorer._models_tried = True  # тесты только на правилах, без загрузки моделей


@pytest.mark.parametrize("title,check", [
    ("\"Джеруй\". Пожар продолжается, рудник остановлен до стабилизации ситуации", lambda r: r["impact"] <= -4),
    ("Рудник Джеруй остановлен", lambda r: r["relevant"] and r["impact"] <= -4),
    ("На месторождении Джеруй при обрушении горной породы погиб рабочий", lambda r: r["impact"] <= -4),
    ("Масштабное отключение электричества в Таласской области", lambda r: r["impact"] < 0),
    ("Осторожно, снег! На перевале Тоо-Ашуу ухудшилась погода", lambda r: r["impact"] <= 0),
    ("На перевалах Отмок и Тоо-Ашуу идет снег – дороги открыты", lambda r: r["impact"] == 0),
    ("Цена золота обновила исторический максимум - 24.KG", lambda r: r["impact"] > 0),
    ("Минздрав приостановил действие лицензии лаборатории «Аквалаб»", lambda r: not r["relevant"]),
    ("Сборная Кыргызстана выиграла товарищеский матч", lambda r: not r["relevant"]),
    ("Казахстан сократил производство золота на 11% несмотря на рост добычи руды", lambda r: r["impact"] < 0),
])
def test_scoring(title, check):
    assert check(scorer.score_news(title))


def test_publisher_split():
    t, p = scorer.split_publisher("Цена золота выросла - 24.KG")
    assert t == "Цена золота выросла" and p == "24.KG"
    t, p = scorer.split_publisher("Снег идёт – дороги открыты")
    assert p == "" and "открыты" in t


def test_geo_and_trust():
    assert scorer.geo_level("перевал тоо-ашуу") == "talas"
    assert scorer.publisher_trust("Reuters") > scorer.publisher_trust("неизвестный блог")


def test_dedup_and_index():
    import build_index as bi
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for i, src in enumerate(["24.KG", "Kaktus", "АКИpress"]):
        rows.append({"id": str(i), "published": (now - pd.Timedelta(hours=3)).isoformat(),
                     "title": f"На руднике Джеруй остановлены работы после аварии - {src}",
                     "impact": "-4", "relevant": "True", "trust": "0.9", "geo": "talas",
                     "economic": "0", "political": "0", "social": "0", "technological": "4", "natural": "0"})
    df = bi.prepare(pd.DataFrame(rows))
    assert len(df) == 1 and df.iloc[0]["n_sources"] == 3  # три издания = одно событие
    s, _ = bi.news_score(df, now)
    assert -5 <= s <= -2  # тяжёлое свежее событие не «растворяется»
