# Общий словарь разметки. 
# Содержит список меток (O, B-NAME, I-NAME и т.д.), соответствие меток и чисел (LABEL2ID, ID2LABEL) и список классов ENTITY_TYPES. 
# Генератор берет отсюда классы, валидатор проверяет, что метка из этого списка, обучение использует числовые ID.
# Один источник правды, чтобы нигде не разошлись названия.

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