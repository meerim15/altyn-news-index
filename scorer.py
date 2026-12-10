"""
Оценка одной новости для «Альянс Алтын» (уровень 1 кейса).

Логика гибридная:
  1. ПРАВИЛА (наше ядро): ключевые слова -> категории риска 0..5,
     фразы-сигналы -> знак влияния, словарь -> подразделения.
  2. МОДЕЛИ HUGGING FACE (помощник):
     - тональность, русский:     cointegrated/rubert-tiny-sentiment-balanced
     - тональность, английский:  ProsusAI/finbert
     - эмбеддинги:               cointegrated/rubert-tiny2 (подразделение по смыслу)
  Если модели не загрузились (нет интернета, нет torch) — работают только правила.

Проверка: python scorer.py
"""

import re
from functools import lru_cache




# Меняйте при правке словарей и правил: score_news.py сам переоценит строки старой версии
VERSION = "2026-12-10"

CATEGORIES = ["economic", "political", "social", "technological", "natural"]
CAT_RU = {
    "economic": "экономический",
    "political": "политический",
    "social": "социальный",
    "technological": "технологический",
    "natural": "природный",
}

# Ключевые слова (корни, в нижнем регистре) и их вес для категории.
KEYWORDS = {
    "economic": {
        "золот": 2, "gold": 2, "курс доллар": 2, "курс валют": 2, "нацбанк": 2,
        "учетн": 1, "учётн": 1, "ставк": 1, "налог": 2,
        "на ввоз": 3, "пошлин на импорт": 3, "ввозн": 2, "таможен": 2, "тариф": 2,
        "дизел": 2, "топлив": 2, "гсм": 2, "инфляц": 1, "экспорт": 1, "импорт": 1,
        "federal reserve": 2, "interest rate": 1, "dollar": 1, "oil price": 2,
        "brent": 2, "central bank": 1,
    },
    "political": {
        "недр": 3, "лиценз": 3, "недропольз": 3, "закон": 2, "поправк": 2,
        "постановлени": 1, "министр": 1, "жогорку кенеш": 2, "кабмин": 2,
        "правительств": 1, "санкци": 2, "еаэс": 1, "госкомпромэнерго": 2,
        "национализ": 3, "указ": 1,
        "sanction": 2, "tariff": 2, "kyrgyz": 2, "central asia": 1,
    },
    "social": {
        "жител": 2, "митинг": 3, "протест": 3, "профсоюз": 2,
        "зарплат": 1, "трудов": 1, "миграц": 1, "сельчан": 2, "активист": 2,
        "забастов": 3, "вакансии": 1, "колледж": 1, "вахтов": 2,
    },
    "technological": {
        "электроэнерг": 2, "электричеств": 2, "энергодефицит": 3,
        "отключени": 2, "веерн": 3, "энергосистем": 2,
        "перевал": 3, "дорог": 1, "трасс": 1, "оборудован": 2, "запчаст": 2,
        "кибератак": 3, "хакер": 3, "технолог": 1, "цианид": 2,
        "тоо-ашуу": 3, "отмок": 3, "гэс": 2,
        "mining technolog": 2, "cyanide": 2, "leaching": 2,
    },
    "natural": {
        "землетрясени": 3, "селев": 3, "сель ": 3, "оползн": 3, "паводк": 3,
        "лавин": 3, "снегопад": 2, "мороз": 2, "засух": 2, "маловод": 3,
        "штормов": 2, "эпидеми": 2, "вспышк": 1, "наводнени": 3,
        "earthquake": 3,
    },
}

# Ловушки: если рядом с ключевым словом есть такие слова — это слово не считаем.
# Пример: «золотая медаль», «ресторан Золотой дракон».
TRAPS = {
    "золот": ["медал", "чемпион", "олимпи", "ресторан", "свадьб", "юбиле",
              "кубок", "турнир", "золотой век", "золотые руки", "golden"],
    "gold": ["medal", "golden globe", "goldman"],
    "дорог": ["дорогой", "дорогие", "дорогая", "дорого "],
    "закон": ["законн", "закономер"],
    "землетрясени": ["последние землетрясения"],   # сводки-списки Volcano Discovery, не события
    "earthquake": ["latest earthquakes"],
    "лиценз": ["лаборатор", "аптек", "медицинск", "водительск", "такси", "клиник", "школ", "перевозчик", "банк "],
}

# Географические/корпоративные усилители: новость ближе к компании -> сильнее.
GEO_BOOST = {
    "альянс алтын": 2, "alliance altyn": 2, "джеруй": 2, "jerooy": 2,
    "талас": 1, "тоо-ашуу": 1, "отмок": 1,
    "кыргызстан": 0.5, "kyrgyz": 1, "бишкек": 0.3,
}

# Слова «тяжести» — поднимают категорию на 1.
SEVERITY = ["останов", "авари", "закрыт", "запрет", "приостанов", "погиб",
            "чрезвычайн", "рекорд", "максимум", "резко", "обрушен"]



# Запрос, по которому пришла новость, подсказывает категорию (eco_gold -> экономика)
SOURCE_HINT = {"eco": "economic", "pol": "political", "soc": "social",
               "tech": "technological", "nat": "natural"}

# Пока только планы или обсуждение — влияние слабее
SOFT_WORDS = ["планиру", "может ", "могут ", "предлага", "законопроект", "обсужда",
              "рассматрива", "прогноз", "возможн", "may ", "could ", "plans "]
# Уже случилось или вступило в силу — полная сила
HARD_WORDS = ["принят", "вступ", "подписал", "утвердил", "введен", "введён", "произошл"]
# Большой масштаб события
SCALE_WORDS = ["по всей стране", "по всей республике", "веерн", "массов",
               "на неделю", "на несколько дней", "до весны", "nationwide"]


def extra_features(low: str, source: str) -> dict:
    """Дополнительные признаки новости: числа, масштаб, определённость, источник."""
    f = {"hint": None, "bonus": 0, "mult": 1.0, "notes": []}

    prefix = (source or "").split("_")[0]
    if prefix in SOURCE_HINT:
        f["hint"] = SOURCE_HINT[prefix]

    # Сила землетрясения: «магнитудой 5,5», «6 баллов»
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*балл|магнитуд\w*\s*(\d+(?:[.,]\d+)?)", low)
    if m:
        v = float((m.group(1) or m.group(2)).replace(",", "."))
        if v >= 5:
            f["bonus"] += 2 if v >= 7 else 1
            f["notes"].append(f"сила {v:g}")

    # Большое изменение в процентах: «подорожало на 7%»
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*%", low)
    if m and float(m.group(1).replace(",", ".")) >= 5:
        f["bonus"] += 1
        f["notes"].append(f"изменение {m.group(1)}%")

    # Сильный мороз: «до -30 градусов», «−25°»
    m = re.search(r"[-−–]\s?(\d{2})\s*(°|градус)", low)
    if m and int(m.group(1)) >= 25:
        f["bonus"] += 1
        f["notes"].append(f"мороз −{m.group(1)}°")

    # Масштаб события
    scale = [w for w in SCALE_WORDS if w in low]
    if scale:
        f["bonus"] += 1
        f["notes"].append(f"масштаб «{scale[0].strip()}»")

    # Определённость: планы слабее свершившегося
    if any(w in low for w in SOFT_WORDS) and not any(w in low for w in HARD_WORDS):
        f["mult"] = 0.6
        f["notes"].append("пока только планы → ×0.6")

    return f

# Фразы-сигналы знака влияния (регулярные выражения) и их вес.
# + возможность для компании, - риск.
SIGN_RULES = [
    (r"золот\w*.{0,40}(подорож|вырос|рост|рекорд|максимум|дорожа)", +3),
    (r"(цен\w* на золото|стоимост\w* золота).{0,30}(вырос|рост|рекорд|максимум)", +3),
    (r"gold.{0,30}(record|rise|rises|rally|high|surge)", +3),
    (r"золот\w*.{0,40}(подешев|снизил|упал|падени)", -3),
    (r"gold.{0,30}(fall|falls|drop|slump|decline)", -3),
    (r"курс\w* доллар\w*.{0,20}(вырос|укрепил)", +1),
    (r"(закрыт|перекрыт)\w*.{0,30}перевал|перевал.{0,30}(закрыт|перекрыт)", -3),
    (r"отключени\w* (электр|света)|веерн\w* отключ", -3),
    (r"(не хватает|нехватк|дефицит)\w*.{0,25}(электр|энерг)", -2),
    (r"землетрясени", -3),
    (r"(сель |селев|оползн|лавин|паводк|наводнени)", -3),
    (r"(митинг|протест|забастов)", -2),
    (r"(повыш|увелич|ввел|ввод)\w*.{0,30}(налог|пошлин|тариф)", -2),
    (r"(снизил|снижени|отмен)\w*.{0,30}(налог|пошлин\w* на ввоз)", +2),
    (r"(дизел|топлив|гсм).{0,30}(подорож|вырос)", -2),
    (r"(кибератак|хакер)", -2),
    (r"(санкци|sanction)", -2),
    (r"(инвестиц|новая технология|соглашени|меморандум)", +1),
    (r"(маловод|засух)", -2),
    (r"(сильн\w* мороз|аномальн\w* холод)", -2),
    (r"(rate cut|cuts rates|lower rates)", +1),
    (r"(rate hike|raises rates|higher rates)", -1),
    (r"(oil|brent).{0,30}(rise|rises|surge|jump)", -1),
    # --- новое: перевалы и дороги ---
    (r"(перевал|тоо-ашуу|отмок).{0,60}(открыт|возобнов|восстановл)|(открыт|возобнов|восстановл)\w*.{0,30}(перевал|движени)|дорог\w* открыт", +1),
    (r"(снег|гололед|гололёд|туман|метел|непогод|ухудшил\w* погод).{0,60}(перевал|тоо-ашуу|отмок)|(перевал|тоо-ашуу|отмок).{0,60}(снег|гололед|гололёд|туман|метел)", -1),
    (r"огранич\w*.{0,30}(движени|проезд|перевал)", -2),
    (r"(масштабн|массов)\w*.{0,20}отключени", -1),
    # --- новое: жизнь компании и региона ---
    (r"(субботник|стипенд|благотворител|экомониторинг|помощь жител)", +1),
]

# Правила, которые работают только если новость про добычу / рудник / компанию.
# Так «пожар» или «погиб» в обычной городской новости не считаются событием для компании.
CONTEXT_RULES = [
    (r"(останов|приостанов)\w*.{0,50}(рудник|добыч|работ|месторожден|джеруй|производств)|(рудник|месторожден|джеруй).{0,50}(останов|приостанов)", -4),
    (r"(погиб|гибел|несчастн\w+ случа|обрушен|пожар)", -4),
    (r"нападени", -3),
    (r"(отзыв|приостанов|аннулир)\w*.{0,30}лиценз", -4),
    (r"(получил\w*|выдан\w*|продлил\w*).{0,20}лиценз", +2),
    (r"(сократ|снизил|снижени|упал|падени|уменьшил)\w*.{0,40}(производств|добыч)", -4),
    (r"(?<!на )(увеличил\w*|нарастил\w*|рост)\w*.{0,20}добыч", +2),
]

COMPANY_TERMS = ["альянс алтын", "alliance altyn", "джеруй", "jerooy", "jeroy"]
MINING_CTX = ["рудник", "месторожден", "шахт", "карьер", "горняк", "горнодоб", "золотодоб", "добыч", "недр", "недропольз"]
# Происшествия: считаются только в контексте добычи (см. mining_ctx в score_news)
INCIDENT = {"погиб": 3, "гибел": 3, "пожар": 3, "обрушени": 3, "остановлен": 3, "приостановлен": 3,
            "несчастн": 3, "авари": 3, "нападени": 3}
INCIDENT_CAT = {"нападени": "social"}      # остальные → technological

GEO_LEVELS = [
    ("talas", ["талас", "джеруй", "jerooy", "тоо-ашуу", "отмок", "суусамыр", "альянс алтын", "alliance altyn"]),
    ("kg", ["кыргыз", "киргиз", "бишкек", "kyrgyz", "жогорку", "нацбанк", "нбкр", "кабмин", "иссык", "чуй",
            "джалал-абад", "нарын", "баткен", "ошск", "ош ", "жк "]),
    ("region", ["центральной ази", "центральная ази", "центральную ази", "алматы", "ташкент", "казахст", "узбекист", "таджикист", "китай", "росси", "еаэс", "central asia", "kazakh", "uzbek", "china"]),
]

PUBLISHER_TRUST = [
    ("мчс", 1.0), ("министерство", 1.0), ("нбкр", 1.0), ("нацбанк", 1.0), ("egov", 1.0),
    ("kitco", 0.95), ("reuters", 0.95), ("bloomberg", 0.95), ("mining.com", 0.9),
    ("кабар", 0.9), ("kabar", 0.9), ("24.kg", 0.9), ("акипресс", 0.9), ("akipress", 0.9),
    ("кактус", 0.85), ("kaktus", 0.85), ("kloop", 0.85), ("economist.kg", 0.85), ("tazabek", 0.85),
    ("tengri", 0.8), ("вечерний бишкек", 0.8), ("вести", 0.8), ("open.kg", 0.75),
    ("спутник", 0.7), ("sputnik", 0.7),
]

# Подразделения (Приложение 1, все 18) и слова, по которым их узнаём.
DEPARTMENTS = {
    "Рудник (карьер и подземная добыча)": ["рудник", "карьер", "добыч", "буровзрыв", "горн"],
    "Золотоизвлекательная фабрика (ЗИФ)": ["фабрик", "извлечени", "цианид", "реагент", "переработк", "cyanide", "leaching"],
    "Энергетика и ГЭС": ["электроэнерг", "электричеств", "отключени", "гэс", "энергосистем", "маловод", "энергодефицит"],
    "Дирекция по техническому состоянию активов": ["оборудован", "запчаст", "ремонт"],
    "Геотехническая служба": ["землетрясени", "оползн", "хвостохранил", "селев", "сель ", "earthquake"],
    "Управление капитального строительства": ["строительств", "инфраструктур"],
    "Закупки и логистика": ["на ввоз", "импорт", "поставк", "перевал", "трасс", "дизел", "топлив", "логистик", "oil price", "brent"],
    "Финансы и экономика": ["золот", "gold", "курс доллар", "курс валют", "налог", "ставк", "нацбанк", "инфляц", "federal reserve", "dollar"],
    "Управление персоналом (HR)": ["зарплат", "вакансии", "кадр", "миграц", "профсоюз", "трудов", "вахтов"],
    "Охрана труда и промышленная безопасность": ["авари", "погиб", "травм", "несчастн", "обрушен", "пожар"],
    "Экология": ["эколог", "загрязнен", "выброс", "рекультивац"],
    "Связи с государством и общественностью (GR и PR)": ["жител", "митинг", "протест", "сельчан", "активист", "депутат", "закон", "недр", "лиценз", "кабмин"],
    "Служба безопасности": ["хищени", "кража", "охран"],
    "Управление по ИТ и АСУ": ["кибератак", "хакер", "связь", "интернет"],
    "Управление дата-аналитики, инноваций и методологии": ["искусственн", "цифров", "технолог"],
    "Медицинская служба": ["эпидеми", "вспышк", "грипп", "заболеван"],
    "Вахтовый посёлок и административно-хозяйственная часть": ["перевал", "мороз", "снегопад", "транспорт", "вахтов"],
    "Руководство компании": ["национализ", "отзыв лиценз", "акционер", "sanction", "санкци"],
}

# Описания подразделений (Приложение 1) — для поиска по смыслу (эмбеддинги).
DEPT_DESCRIPTIONS = {
    "Рудник (карьер и подземная добыча)": "добыча руды открытым и подземным способом, буровзрывные работы, горная техника",
    "Золотоизвлекательная фабрика (ЗИФ)": "переработка руды, извлечение золота, выпуск готовой продукции, реагенты",
    "Энергетика и ГЭС": "электроснабжение рудника и фабрики, малая ГЭС, энергосистема страны, отключения электричества",
    "Дирекция по техническому состоянию активов": "обслуживание и ремонт оборудования, запчасти, плановые остановки",
    "Геотехническая служба": "устойчивость бортов карьера, хвостохранилища, оползни, землетрясения, геологический контроль",
    "Управление капитального строительства": "строительство новых объектов, дороги, инфраструктура рудника",
    "Закупки и логистика": "закупка оборудования и материалов, пошлины, доставка грузов на рудник через перевалы",
    "Финансы и экономика": "бюджет, налоги, отчётность, продажа золота, цена золота, курс валют",
    "Управление персоналом (HR)": "найм сотрудников, вахтовые графики, обучение, зарплаты, рынок труда",
    "Охрана труда и промышленная безопасность": "безопасность сотрудников, проверки, несчастные случаи, аварии, расследование происшествий",
    "Экология": "экологические нормы, мониторинг воды и воздуха, загрязнение, рекультивация",
    "Связи с государством и общественностью (GR и PR)": "отношения с правительством, местными властями, жителями Таласской области, СМИ",
    "Служба безопасности": "охрана объектов, пропускной режим, защита от хищений",
    "Управление по ИТ и АСУ": "корпоративные системы, связь, интернет, автоматизация, кибербезопасность",
    "Управление дата-аналитики, инноваций и методологии": "аналитика, цифровые проекты, новые технологии, искусственный интеллект",
    "Медицинская служба": "здоровье сотрудников на вахте, медосмотры, эпидемии, первая помощь",
    "Вахтовый посёлок и административно-хозяйственная часть": "жильё, питание, транспорт сотрудников между Бишкеком, Таласом и рудником",
    "Руководство компании": "стратегия, крупные решения, лицензии, отношения с акционерами",
}

# ---------------------------------------------------------------------------
# 2. МОДЕЛИ HUGGING FACE (загружаются один раз, при ошибке — None)
# ---------------------------------------------------------------------------

SENTIMENT_MODEL = "cointegrated/rubert-tiny-sentiment-balanced"
EN_SENTIMENT_MODEL = "ProsusAI/finbert"
EMBED_MODEL = "cointegrated/rubert-tiny2"

_sentiment = None
_sentiment_en = None
_embedder = None
_dept_vectors = None
_models_tried = False
MODEL_ERRORS = []  # почему модели не загрузились (показывается на экране)
# Модели всегда считают на процессоре: на ZeroGPU видеокарта доступна только внутри @spaces.GPU


def load_models():
    """Пробуем загрузить модели. Если не вышло — система работает на правилах."""
    global _sentiment, _sentiment_en, _embedder, _dept_vectors, _models_tried
    if _models_tried:
        return
    _models_tried = True
    try:
        from transformers import pipeline
        _sentiment = pipeline("text-classification", model=SENTIMENT_MODEL, top_k=None, device="cpu")
        print("[model] русская тональность загружена")
    except Exception as e:
        MODEL_ERRORS.append(f"тональность (рус): {type(e).__name__}: {e}")
        print(f"[model] русская тональность недоступна, только правила: {e}")
    try:
        from transformers import pipeline
        _sentiment_en = pipeline("text-classification", model=EN_SENTIMENT_MODEL, top_k=None, device="cpu")
        print("[model] английская тональность загружена")
    except Exception as e:
        MODEL_ERRORS.append(f"тональность (англ): {type(e).__name__}: {e}")
        print(f"[model] английская тональность недоступна: {e}")
    try:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
        names = list(DEPT_DESCRIPTIONS)
        _dept_vectors = (names, _embedder.encode(list(DEPT_DESCRIPTIONS.values()),
                                                 normalize_embeddings=True))
        print("[model] эмбеддинги загружены")
    except Exception as e:
        MODEL_ERRORS.append(f"эмбеддинги: {type(e).__name__}: {e}")
        print(f"[model] эмбеддинги недоступны: {e}")


def is_english(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(c.isascii() for c in letters) > len(letters) * 0.5


def model_tone(text: str):
    """Тональность от -1 (негатив) до +1 (позитив) или None, если модели нет."""
    model = _sentiment_en if is_english(text) else _sentiment
    if model is None:
        return None
    try:
        scores = model(text[:512])[0]
        p = {s["label"].lower(): s["score"] for s in scores}
        return p.get("positive", 0) - p.get("negative", 0)
    except Exception:
        return None


def model_department(text: str):
    """Ближайшее по смыслу подразделение (или None)."""
    if _embedder is None or is_english(text):
        return None
    try:
        v = _embedder.encode([text[:512]], normalize_embeddings=True)[0]
        names, mat = _dept_vectors
        sims = mat @ v
        i = int(sims.argmax())
        return names[i] if sims[i] > 0.35 else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 3. ОЦЕНКА НОВОСТИ
# ---------------------------------------------------------------------------

def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = text.replace("&nbsp;", " ")
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=None)
def _word_start(w: str):
    return re.compile(r"(?<![0-9a-zа-яё])" + re.escape(w))


def has(w: str, low: str) -> bool:
    """Слово начинается с w. Так «сотрудник» не находит «рудник», «внедрение» — «недр»."""
    return bool(_word_start(w).search(low))


def keyword_found(k: str, low: str) -> bool:
    """Есть ли ключевое слово в тексте, с учётом ловушек."""
    if not has(k, low):
        return False
    for trap in TRAPS.get(k, []):
        if trap in low:
            return False
    return True


GEO_RU = {"talas": "Талас", "kg": "Кыргызстан", "region": "регион", "world": "мир"}


def split_publisher(title: str):
    """«Заголовок - 24.KG» -> («Заголовок», «24.KG»)."""
    m = re.search(r"\s[-–—]\s([^-–—]{2,40})$", title or "")
    # издание пишется с заглавной буквы/цифры («- 24.KG»); «– дороги открыты» это часть заголовка
    if m and m.group(1).strip()[:1].isupper() or (m and m.group(1).strip()[:1].isdigit()):
        return title[:m.start()].strip(), m.group(1).strip()
    return (title or "").strip(), ""


def publisher_trust(name: str) -> float:
    """Надёжность издания 0..1 (официальные источники выше, агрегаторы ниже)."""
    low = (name or "").lower()
    for key, v in PUBLISHER_TRUST:
        if key in low:
            return v
    return 0.6


def geo_level(text: str) -> str:
    """talas / kg / region / world: чем ближе к руднику, тем сильнее новость в индексе."""
    low = (text or "").lower()
    for level, words in GEO_LEVELS:
        if any(has(w, low) for w in words):
            return level
    return "world"


def _magnitude(base: float, rule_w: int) -> float:
    """Сила влияния зависит от того, насколько уверенно сработало правило знака.
    Раньше итог делился на 5 и усреднялся с моделью, поэтому шкала не выходила за ±3."""
    w = abs(rule_w)
    if w >= 4:
        return min(5.0, base + 1)
    if w == 3:
        return base
    if w == 2:
        return base * 0.7
    return base * 0.4


def _zero(publisher: str, geo_name: str) -> dict:
    return {"tone": "нейтральная", "impact": 0, **{c: 0 for c in CATEGORIES},
            "departments": "", "explanation": "Не касается компании.",
            "model_used": False, "relevant": False, "publisher": publisher,
            "geo": geo_name, "trust": publisher_trust(publisher), "sign_source": "none"}


def score_news(title: str, summary: str = "", source: str = "") -> dict:
    load_models()
    title, publisher = split_publisher(title)
    summary = clean(summary)
    # В Google News summary часто просто повторяет заголовок — тогда не дублируем
    text = title if title.lower() in summary.lower() else f"{title}. {summary}"
    text = clean(text)
    low = text.lower() + " "

    company = any(t in low for t in COMPANY_TERMS)
    mining_ctx = company or any(has(w, low) for w in MINING_CTX)
    geo_name = geo_level(low)
    feats = extra_features(low, source)

    # --- категории 0..5 ---
    geo = sum(w for k, w in GEO_BOOST.items() if has(k, low))
    severe = any(s in low for s in SEVERITY)
    cats, hits = {}, []
    for cat, words in KEYWORDS.items():
        found = [k for k in words if keyword_found(k, low)]
        base = min(3, sum(words[k] for k in found))
        if base == 0:
            cats[cat] = 0
            continue
        hits += found
        val = base + min(geo, 2) + (1 if severe else 0)
        cats[cat] = int(max(1, min(5, round(val))))

    # Происшествия («погиб», «пожар», «остановлен») считаем, только если речь о добыче или компании
    if mining_ctx:
        for k, wt in INCIDENT.items():
            if has(k, low):
                cat = INCIDENT_CAT.get(k, "technological")
                hits.append(k)
                cats[cat] = max(cats[cat], int(min(5, round(wt + min(geo, 2) + (1 if severe else 0)))))

    # Стихия в другой стране руднику не угрожает (землетрясение в Японии, сель в Азербайджане)
    if geo_name == "world" and not company and not has("пандеми", low):
        cats["natural"] = 0

    strength = max(cats.values())
    # Новость про саму компанию всегда касается её (раньше «рудник остановлен» считался нулевой)
    if company and strength == 0:
        cats["social"] = 2
        strength = 2
        hits.append("упоминание компании")
    if strength == 0 or (strength < 2 and geo == 0):
        return _zero(publisher, geo_name)
    if feats["hint"] and cats[feats["hint"]] == 0:
        cats[feats["hint"]] = 1

    # --- знак по правилам ---
    rule_sign, matched = 0, []
    for pattern, w in SIGN_RULES + (CONTEXT_RULES if mining_ctx else []):
        mt = re.search(pattern, low)
        if mt:
            rule_sign += w
            matched.append(mt.group(0).strip()[:40])
    rule_sign = max(-5, min(5, rule_sign))

    # --- модель тональности ---
    m = model_tone(text)
    base = min(5.0, strength + feats["bonus"])
    sign, sign_src, note, mag = 0, "none", "", 0.0
    if rule_sign != 0:
        sign = 1 if rule_sign > 0 else -1
        sign_src = "rule"
        mag = _magnitude(base, rule_sign)
        if m is not None and m * sign < -0.6:
            mag *= 0.7
            note = "модель тональности не согласна, сила ×0.7"
    elif m is not None and abs(m) >= 0.6 and strength >= 3 and (geo > 0 or company):
        # правил нет: модели верим только когда она уверена и новость близка к компании
        sign = 1 if m > 0 else -1
        sign_src = "model"
        mag = _magnitude(base, 1)
    mag *= feats["mult"]
    impact = sign * int(round(min(5.0, mag)))
    if sign != 0 and impact == 0:
        impact = sign
    # Мировое событие без связи с Кыргызстаном влияет косвенно — кроме цены золота (это выручка)
    if geo_name == "world" and not company and not any(h in ("золот", "gold") for h in hits):
        impact = max(-2, min(2, impact))
    tone = "положительная" if impact > 0 else "отрицательная" if impact < 0 else "нейтральная"

    # --- подразделения ---
    depts = [d for d, words in DEPARTMENTS.items() if any(has(w, low) for w in words)]
    md = model_department(text)
    if md and md not in depts:
        depts.append(md)
    if abs(impact) >= 4 and "Руководство компании" not in depts:
        depts.append("Руководство компании")

    # --- объяснение ---
    cat_txt = ", ".join(f"{CAT_RU[c]} {v}" for c, v in cats.items() if v > 0)
    parts = [f"{tone.capitalize()} ({impact:+d}).", f"Категории: {cat_txt}."]
    if matched:
        parts.append("Сработали правила: " + ", ".join(f"«{x}»" for x in matched[:3]) + ".")
    elif sign_src == "model":
        parts.append("Знак по модели тональности (правил нет).")
    else:
        parts.append("Явного знака нет.")
    if hits:
        parts.append("Признаки: " + ", ".join(f"«{h.strip()}»" for h in sorted(set(hits))[:5]) + ".")
    if feats["notes"]:
        parts.append("Уточнения: " + "; ".join(feats["notes"]) + ".")
    if note:
        parts.append(note + ".")
    if m is not None:
        parts.append(f"Модель тональности: {m:+.2f}.")
    parts.append(f"География: {GEO_RU[geo_name]}.")
    if depts:
        parts.append("Затронуты: " + ", ".join(depts[:4]) + ".")

    return {"tone": tone, "impact": impact, **cats,
            "departments": "; ".join(depts), "explanation": " ".join(parts),
            "model_used": m is not None, "relevant": True, "publisher": publisher,
            "geo": geo_name, "trust": publisher_trust(publisher), "sign_source": sign_src}


if __name__ == "__main__":
    tests = [
        "Цена золота обновила исторический максимум - 24.KG",
        "Перевал Тоо-Ашуу закрыт из-за снегопада",
        "В Таласской области произошло землетрясение магнитудой 5",
        "Почему Кыргызстану не хватает электричества - 24.KG",
        "Кабмин ввел пошлину на ввоз горного оборудования",
        "Gold price hits record high as Fed signals rate cut",
        "\"Джеруй\". Пожар продолжается, рудник остановлен до стабилизации ситуации",
        "На месторождении Джеруй при обрушении горной породы погиб рабочий",
        "Осторожно, снег! На перевале Тоо-Ашуу ухудшилась погода",
        "На перевалах Отмок и Тоо-Ашуу идет снег – дороги открыты",
        # --- должны быть 0 ---
        "Сборная Кыргызстана выиграла товарищеский матч",
        "Кыргызстанский борец завоевал золотую медаль чемпионата Азии",
        "Минздрав приостановил действие лицензии лаборатории «Аквалаб»",
        "В ЕАЭС вводятся новые требования к маркировке пищевой продукции",
    ]
    for t in tests:
        r = score_news(t)
        print(f"{r['impact']:+d}  {t}\n     {r['explanation']}\n")
