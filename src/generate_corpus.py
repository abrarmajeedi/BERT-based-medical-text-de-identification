# Скрипт, который программно создает фейковые медицинские записи
# Нужно, чтобы у нас был размеченный датасет без использования реальных персональных данных

import random
import json
import yaml
from pathlib import Path
from collections import Counter
from schema import ENTITY_TYPES

SEED = 42
NUM_POSITIVE = 160
NUM_NEGATIVE = 40
NUM_GROUPS = 50

FIRST_NAMES_M = ["Иван", "Пётр", "Алексей", "Дмитрий", "Сергей"]
FIRST_NAMES_F = ["Мария", "Анна", "Елена", "Ольга", "Татьяна"]
LAST_NAMES_M = ["Иванов", "Петров", "Смирнов", "Кузнецов", "Попов", "Соколов"]
LAST_NAMES_F = ["Иванова", "Петрова", "Смирнова", "Кузнецова", "Попова", "Соколова"]

MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня",
          "июля", "августа", "сентября", "октября", "ноября", "декабря"]

def gen_name(rng):
    g = rng.choice(["m", "f"])
    first = rng.choice(FIRST_NAMES_M if g == "m" else FIRST_NAMES_F)
    last = rng.choice(LAST_NAMES_M if g == "m" else LAST_NAMES_F)
    fmt = rng.choice([0, 1, 2])
    if fmt == 0:
        return f"{last} {first}"
    if fmt == 1:
        return f"{first} {last}"
    return f"{last} {first[0]}. {rng.choice(['А', 'И', 'П'])}."

def gen_date(rng):
    d = rng.randint(1, 28)
    m = rng.randint(1, 12)
    y = rng.randint(1950, 2025)
    fmt = rng.choice([0, 1, 2, 3])
    if fmt == 0:
        return f"{d:02d}.{m:02d}.{y}"
    if fmt == 1:
        return f"{d:02d}/{m:02d}/{y}"
    if fmt == 2:
        return f"{y}-{m:02d}-{d:02d}"
    return f"{d} {MONTHS[m-1]} {y}"

def gen_phone(rng):
    fmt = rng.choice([0, 1, 2])
    if fmt == 0:
        return f"+7 {rng.randint(900,999)} {rng.randint(100,999)}-{rng.randint(10,99)}-{rng.randint(10,99)}"
    if fmt == 1:
        return f"8({rng.randint(900,999)}){rng.randint(100,999)}-{rng.randint(10,99)}-{rng.randint(10,99)}"
    return f"+7{rng.randint(900,999)}{rng.randint(100,999)}{rng.randint(1000,9999)}"

def gen_email(rng):
    domains = ["mail.ru", "example.org", "yandex.ru"]
    return f"user{rng.randint(1,999)}@{rng.choice(domains)}"

def gen_id(rng):
    fmt = rng.choice([0, 1, 2])
    if fmt == 0:
        return f"полис {rng.randint(1000,9999)} {rng.randint(100000,999999)}"
    if fmt == 1:
        return f"СНИЛС {rng.randint(100,999)}-{rng.randint(100,999)}-{rng.randint(100,999)} {rng.randint(10,99)}"
    return f"номер истории {rng.randint(100000,999999)}"

def gen_loc(rng):
    return rng.choice([
        "г. Петрозаводск", "Санкт-Петербург", "г. Москва", "г. Тверь",
        "ул. Ленина, д. 5", "пр. Мира, д. 12", "ул. Садовая, д. 3",
    ])

def gen_org(rng):
    return rng.choice([
        "ГБУЗ «Учебная больница»",
        "Городская поликлиника №3",
        "ООО «Медика»",
    ])

def gen_age(rng):
    n = rng.randint(1, 95)
    return rng.choice([f"{n} лет", f"{n}-летний", f"{n} г."])

GEN = {
    "NAME": gen_name, "DATE": gen_date, "PHONE": gen_phone,
    "EMAIL": gen_email, "ID": gen_id, "LOC": gen_loc,
    "ORG": gen_org, "AGE": gen_age,
}

NEGATIVE_TEXTS = [
    "Температура 37.5 °C, давление 120/80.",
    "Дозировка 500 мг 2 раза в день.",
    "Анализ крови без отклонений.",
    "Рентген грудной клетки: норма.",
    "Жалобы на головную боль.",
    "Аллергия на пенициллин.",
    "Назначен постельный режим.",
    "Пульс 72 удара в минуту.",
    "Сахар 5.5 ммоль/л.",
    "Осмотр окулиста: без патологии.",
]

def build_positive(rng):
    types = rng.choices(ENTITY_TYPES, k=rng.randint(1, 3))
    text = rng.choice(["Пациент ", "Больной ", "Обратился ", ""])
    entities = []
    for i, t in enumerate(types):
        if i > 0:
            text += rng.choice([", ", " и ", "; "])
        elif text and not text.endswith(" "):
            text += " "
        val = GEN[t](rng)
        start = len(text)
        text += val
        entities.append({"start": start, "end": len(text), "label": t})
    return text + ".", entities

def build_negative(rng):
    return rng.choice(NEGATIVE_TEXTS), []

def main():
    rng = random.Random(SEED)
    records = []

    for _ in range(NUM_POSITIVE):
        text, ents = build_positive(rng)
        records.append({"text": text, "entities": ents})
    for _ in range(NUM_NEGATIVE):
        text, ents = build_negative(rng)
        records.append({"text": text, "entities": ents})

    for i, rec in enumerate(records):
        rec["id"] = f"rec_{i:04d}"
        rec["group"] = f"patient_{rng.randrange(NUM_GROUPS):02d}"

    groups = sorted({r["group"] for r in records})
    rng.shuffle(groups)
    n = len(groups)
    train_g = set(groups[: int(0.7 * n)])
    val_g = set(groups[int(0.7 * n): int(0.85 * n)])
    test_g = set(groups[int(0.85 * n):])

    splits = {"train": [], "val": [], "test": []}
    for rec in records:
        if rec["group"] in train_g:
            splits["train"].append(rec)
        elif rec["group"] in val_g:
            splits["val"].append(rec)
        else:
            splits["test"].append(rec)

    out_dir = Path("data/synthetic")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, recs in splits.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cfg_dir = Path("configs")
    cfg_dir.mkdir(exist_ok=True)
    cfg = {
        "seed": SEED,
        "num_positive": NUM_POSITIVE,
        "num_negative": NUM_NEGATIVE,
        "num_groups": NUM_GROUPS,
        "split_groups": {"train": len(train_g), "val": len(val_g), "test": len(test_g)},
        "split_records": {k: len(v) for k, v in splits.items()},
    }
    with open(cfg_dir / "corpus.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True)

    all_ents = [e["label"] for r in records for e in r["entities"]]
    counts = Counter(all_ents)
    print("Всего записей:", len(records))
    print("По классам:", dict(counts))
    print("По сплитам:", {k: len(v) for k, v in splits.items()})
    if any(counts.get(t, 0) < 25 for t in ENTITY_TYPES):
        print("ВНИМАНИЕ: некоторые классы имеют меньше 25 сущностей")

if __name__ == "__main__":
    main()