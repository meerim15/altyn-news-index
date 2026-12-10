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


@pytest.mark.parametrize("title,check", [
    # «сотрудников» содержит «рудник», «внедрение» — «недр»: это не новости о добыче
    ("Из-за гибели сотрудников «Тазалык» депутат потребовал заменить людей спецтехникой",
     lambda r: r["impact"] > -4 and "Рудник" not in r["departments"]),
    ("В школах Бишкека началось внедрение электронных журналов", lambda r: not r["relevant"]),
    # сводки-списки землетрясений и стихия в других странах
    ("Последние землетрясения в Кыргызстане за последние 24 часа, Wednesday, 9 December 2026",
     lambda r: not r["relevant"]),
    ("Последние землетрясения в Гусарский район, Азербайджан, с 2026 года", lambda r: not r["relevant"]),
    ("Сильное землетрясение магнитудой 7 произошло в Японии", lambda r: not r["relevant"]),
    # а настоящие события у нас по-прежнему риск
    ("Умеренное землетрясение маг. 4.2 - 37 km к югу от Талас, Киргизия, Monday 7 Dec 2026 - Volcano Discovery",
     lambda r: r["impact"] <= -3),
    ("В Таласской области произошло землетрясение магнитудой 5", lambda r: r["impact"] <= -3),
    ("Землетрясение в Джалал-Абадской области ощутили жители", lambda r: r["impact"] < 0),
    # горное происшествие за рубежом — косвенно, не сильнее −2
    ("Канадская компания приостанавливает разработку месторождения в Пакистане после гибели иностранцев",
     lambda r: -2 <= r["impact"] < 0),
    # цена золота в мире — прямая выручка, ограничение не действует
    ("Gold price hits record high as Fed signals rate cut", lambda r: r["impact"] >= 3),
])
def test_false_positives(title, check):
    r = scorer.score_news(title)
    assert check(r), r["explanation"]


def test_forecast_mean_reversion():
    import numpy as np
    import forecast as fc
    rng = np.random.default_rng(0)
    x, vals = 0.0, []
    for _ in range(200):                      # ряд вокруг −1 с «памятью» 0,8
        x = 0.8 * x + rng.normal(0, 0.3)
        vals.append(-1 + x)
    vals[-1] = 1.5                            # сегодня резкий скачок вверх
    y = pd.Series(vals, index=pd.date_range("2026-01-01", periods=200, freq="D", tz="UTC"))
    p = fc.fit(y)
    assert 0.6 < p["rho"] < 0.95
    f = fc.predict(p, 14)
    assert f["value"].iloc[0] > f["value"].iloc[-1] > -1.6   # возвращается к среднему
    assert (f["high"] - f["low"]).iloc[-1] > (f["high"] - f["low"]).iloc[0]  # неопределённость растёт
    bt = fc.backtest(y)
    assert bt["origins"] > 0 and bt["mae_model"] <= bt["mae_naive"] * 1.1
