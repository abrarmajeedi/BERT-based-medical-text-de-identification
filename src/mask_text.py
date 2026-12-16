def mask_entities(text, entities):
    if not entities:
        return text

    sorted_by_start = sorted(entities, key=lambda x: (x["start"], x["end"]))
    merged = []
    for ent in sorted_by_start:
        if not merged:
            merged.append(dict(ent))
        else:
            last = merged[-1]
            if ent["start"] <= last["end"]:
                last["end"] = max(last["end"], ent["end"])
                if ent["label"] not in last["label"].split("+"):
                    last["label"] = f"{last['label']}+{ent['label']}"
            else:
                merged.append(dict(ent))

    masked_text = text
    for ent in reversed(merged):
        start, end, label = ent["start"], ent["end"], ent["label"]
        masked_text = masked_text[:start] + f"[{label}]" + masked_text[end:]
    return masked_text

def main():
    # Тестируем на паре сложных примеров из нашего датасета
    test_cases = [
        {
            "text": "Пациент ГБУЗ «Учебная больница»; СНИЛС 949-383-145 10 и +7 981 368-30-66.",
            "entities": [
                {"start": 8, "end": 31, "label": "ORG"},
                {"start": 33, "end": 53, "label": "ID"},
                {"start": 56, "end": 72, "label": "PHONE"}
            ]
        },
        {
            "text": "Больной user727@mail.ru и Кузнецов Сергей, ул. Садовая, д. 3.",
            "entities": [
                {"start": 8, "end": 23, "label": "EMAIL"},
                {"start": 26, "end": 41, "label": "NAME"},
                {"start": 43, "end": 60, "label": "LOC"}
            ]
        }
    ]
    
    print("=== ТЕСТ МАСКИРОВАНИЯ ===")
    for i, case in enumerate(test_cases, 1):
        print(f"\nПример {i}:")
        print("До:   ", case["text"])
        masked = mask_entities(case["text"], case["entities"])
        print("После:", masked)
        
        # Проверка (минимальный тест из лабы): исходных данных не должно остаться
        for ent in case["entities"]:
            orig_val = case["text"][ent["start"]:ent["end"]]
            if orig_val in masked:
                print(f"  ОШИБКА: фрагмент '{orig_val}' остался в тексте!")
                return
        print("  Тест пройден: исходные данные удалены.")

if __name__ == "__main__":
    main()