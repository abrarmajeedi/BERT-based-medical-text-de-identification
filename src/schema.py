# Словарь разметки 17 меток "О" (Вне сущности) и по две (B - начало, I - продолжение)
# Дальше все скрипты будут импортировать отсюда, чтобы не было расхождений

LABELS = [
    "O",
    "B-NAME", "I-NAME",
    "B-DATE", "I-DATE",
    "B-PHONE", "I-PHONE",
    "B-EMAIL", "I-EMAIL",
    "B-ID", "I-ID",
    "B-LOC", "I-LOC",
    "B-ORG", "I-ORG",
    "B-AGE", "I-AGE",
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
ENTITY_TYPES = ["NAME", "DATE", "PHONE", "EMAIL", "ID", "LOC", "ORG", "AGE"]