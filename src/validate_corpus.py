import json
from pathlib import Path
from schema import ENTITY_TYPES

def check_record(rec):
    assert "text" in rec and "entities" in rec, "Нет ключей text/entities"
    text = rec["text"]
    prev_end = -1
    
    for e in rec["entities"]:
        assert e["label"] in ENTITY_TYPES, f"Неизвестный класс {e['label']}"
        assert 0 <= e["start"] < e["end"] <= len(text), f"Неверные границы: {e}"
        assert e["start"] >= prev_end, f"Сущности пересекаются: {e}"
        
        # Проверка, что позиции указывают на реальный текст
        substring = text[e["start"]:e["end"]]
        assert len(substring) > 0, f"Пустая сущность: {e}"
        
        prev_end = e["end"]

def main():
    data_dir = Path("data/synthetic")
    for split in ["train", "val", "test"]:
        filepath = data_dir / f"{split}.jsonl"
        assert filepath.exists(), f"Нет файла {filepath}"
        
        count = 0
        with open(filepath, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                rec = json.loads(line)
                try:
                    check_record(rec)
                except AssertionError as err:
                    print(f"ОШИБКА в {split}.jsonl, строка {line_num} (id={rec.get('id')}): {err}")
                    raise
                count += 1
        print(f"{split}.jsonl: проверено {count} записей, ошибок нет.")

if __name__ == "__main__":
    main()