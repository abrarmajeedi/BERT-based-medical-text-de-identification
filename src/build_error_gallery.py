import json
import sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, BertForTokenClassification

sys.path.append(str(Path(__file__).parent))
from schema import LABELS, ID2LABEL
from mask_text import mask_entities
from regex_baseline import extract_entities as regex_extract
from evaluate_rubert import extract_entities_from_predictions

MODEL_NAME = "DeepPavlov/rubert-base-cased"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 128

def ent(text, sub, label):
    start = text.index(sub)
    return {"start": start, "end": start + len(sub), "label": label}

def predict(text, tokenizer, model):
    inputs = tokenizer(text, max_length=MAX_LEN, padding="max_length",
                       truncation=True, return_offsets_mapping=True, return_tensors="pt")
    offsets = inputs.pop("offset_mapping")[0].tolist()
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        preds = torch.argmax(model(**inputs).logits, dim=-1)[0].cpu().tolist()
    return extract_entities_from_predictions(preds, offsets, ID2LABEL)

CLINICAL_CANDIDATES = [
    "Анализ № 123456: гемоглобин 140 г/л.",
    "Клинический анализ крови № 456789: лейкоциты 6.5 × 10^9/л.",
    "Анализ мочи: лейкоциты 5-6 в п/з, белок 0.033 г/л.",
    "Анализ мочи: лейкоциты 4-9 × 10^9/л.",
    "ЭКГ: ЧСС 75 уд/мин, PQ 0.16 с, QRS 0.08 с.",
    "АД 120/80 мм рт. ст., пульс 72 уд/мин, ЧДД 16.",
    "АЧТВ 28-35 с, МНО 1.1.",
    "Дозировка 250 мг 2 раза в день, курс 10 дней.",
    "Температура 37.5 °C, давление 120/80.",
    "Сахар 5.5 ммоль/л, холестерин 4.2 ммоль/л.",
    "Рентген грудной клетки № 7890 от 14.04: без патологии.",
    "Консультация кардиолога, ЭКГ № 1234-56.",
]

def find_negative_fp(tokenizer, model):
    with open("data/synthetic/test.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if not rec["entities"]:
                pred = predict(rec["text"], tokenizer, model)
                if pred:
                    return rec["text"], pred
    for text in CLINICAL_CANDIDATES:
        pred = predict(text, tokenizer, model)
        print(f"[case8] {text!r} -> {pred}")
        if pred:
            return text, pred
    return CLINICAL_CANDIDATES[0], []

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = BertForTokenClassification.from_pretrained(MODEL_NAME, num_labels=len(LABELS))
    model.load_state_dict(torch.load("runs/rubert_ner.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    long_filler = "Пациент жалуется на слабость и головную боль в течение недели. " * 18
    long_text = long_filler + "Телефон +7 900 000-00-00."

    t1 = "Обратился 10 г.."
    t2 = "полис 2832 480612."
    t3 = "Городская поликлиника №3."
    t4 = "Пациент из г. Петрозаводск, СНИЛС 949-383-145 10."
    t5 = "Обратился 17-летний, 27.09.1988."
    t6 = "Больной +7 929 492-98-29; полис 2052 535020."
    t8, pred8 = find_negative_fp(tokenizer, model)
    t9 = "Обратился 03/04/1989, Иванов Иван и номер истории 991014."
    t10 = "Больной СНИЛС 546-597-129 59 и номер истории 812131 и 24/03/2009."
    t11 = "Больной г. Тверь; СНИЛС 885-477-271 87."
    t12 = "Больной user727@mail.ru и Кузнецов Сергей, ул. Садовая, д. 3."

    cases = [
        ("1. Пропуск сущности (FN)", t1, [ent(t1, "10 г.", "AGE")]),
        ("2. Неверный тип", t2, [ent(t2, "полис 2832 480612", "ID")]),
        ("3. Неполная граница", t3, [ent(t3, "Городская поликлиника №3", "ORG")]),
        ("4. Разбиение редкого слова на подтокены", t4, [
            ent(t4, "г. Петрозаводск", "LOC"),
            ent(t4, "СНИЛС 949-383-145 10", "ID"),
        ]),
        ("5. Неоднозначное число", t5, [
            ent(t5, "17-летний", "AGE"),
            ent(t5, "27.09.1988", "DATE"),
        ]),
        ("6. Конфликт регулярки и модели", t6, [
            ent(t6, "+7 929 492-98-29", "PHONE"),
            ent(t6, "полис 2052 535020", "ID"),
        ]),
        ("7. Текст длиннее окна (128 токенов)", long_text, [
            ent(long_text, "+7 900 000-00-00", "PHONE"),
        ]),
        ("8. Ложное срабатывание на клиническом термине", t8, []),
                ("9. Пропуск имени и части идентификатора", t9, [
            ent(t9, "03/04/1989", "DATE"),
            ent(t9, "Иванов Иван", "NAME"),
            ent(t9, "номер истории 991014", "ID"),
        ]),
        ("10. Дробление СНИЛС и даты на куски", t10, [
            ent(t10, "СНИЛС 546-597-129 59", "ID"),
            ent(t10, "номер истории 812131", "ID"),
            ent(t10, "24/03/2009", "DATE"),
        ]),
        ("11. Путаница СНИЛС с телефоном", t11, [
            ent(t11, "г. Тверь", "LOC"),
            ent(t11, "СНИЛС 885-477-271 87", "ID"),
        ]),
        ("12. Пропуск имени в середине текста", t12, [
            ent(t12, "user727@mail.ru", "EMAIL"),
            ent(t12, "Кузнецов Сергей", "NAME"),
            ent(t12, "ул. Садовая, д. 3", "LOC"),
        ]),
    ]

    lines = ["# Галерея ошибок и маскирования (синтетика)\n"]
    for idx, (title, text, gold) in enumerate(cases):
        pred = pred8 if idx == 7 else predict(text, tokenizer, model)
        regex_pred = regex_extract(text)

        lines.append(f"## {title}\n")
        lines.append(f"**Текст (синтетика):** `{text}`\n")
        lines.append(f"**Эталон:** `{gold}`\n")
        lines.append(f"**Предсказание RuBERT:** `{pred}`\n")
        lines.append(f"**Предсказание Regex:** `{regex_pred}`\n")
        lines.append(f"**После маскирования (по предсказанию модели):** `{mask_entities(text, pred)}`\n")
        lines.append(f"**После маскирования (по эталону):** `{mask_entities(text, gold)}`\n")

    Path("reports/error_gallery.md").write_text("\n".join(lines), encoding="utf-8")
    print("Сохранено в reports/error_gallery.md")

if __name__ == "__main__":
    main()