import re
import json
from pathlib import Path
from collections import Counter

# Регулярные выражения для поиска
REGEX_PATTERNS = {
    "EMAIL": re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'),
    "PHONE": re.compile(r'(?:\+7|8)[\s\(]*\d{3}[\)\s]*\d{3}[-\s]?\d{2}[-\s]?\d{2}'),
    "ID": re.compile(r'СНИЛС\s+\d{3}-\d{3}-\d{3}\s+\d{2}')
}

def extract_entities(text):
    """Возвращает список найденных сущностей: (start, end, label)"""
    entities = []
    for label, pattern in REGEX_PATTERNS.items():
        for match in pattern.finditer(text):
            entities.append({
                "start": match.start(),
                "end": match.end(),
                "label": label
            })
    # Сортируем по началу, чтобы было удобнее
    return sorted(entities, key=lambda x: x["start"])

def evaluate(gold_entities, pred_entities):
    """
    Строгая оценка: совпадают и тип, и start, и end.
    Считает TP, FP, FN.
    """
    tp, fp, fn = 0, 0, 0
    
    gold_set = {(e["start"], e["end"], e["label"]) for e in gold_entities}
    pred_set = {(e["start"], e["end"], e["label"]) for e in pred_entities}
    
    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return tp, fp, fn, precision, recall, f1

def main():
    # Оцениваем только на тех классах, которые умеют искать регулярки
    target_classes = set(REGEX_PATTERNS.keys())
    
    total_tp, total_fp, total_fn = 0, 0, 0
    class_stats = {c: {"tp": 0, "fp": 0, "fn": 0} for c in target_classes}
    
    test_file = Path("data/synthetic/test.jsonl")
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            text = rec["text"]
            
            # Берем только те истинные сущности, которые наши регулярки в принципе ищут
            gold_ents = [e for e in rec["entities"] if e["label"] in target_classes]
            pred_ents = extract_entities(text)
            
            # Фильтруем предсказания, чтобы оставить только нужные классы (вдруг регулярка что-то зацепила)
            pred_ents = [e for e in pred_ents if e["label"] in target_classes]
            
            # Считаем метрики для конкретной записи
            tp, fp, fn, _, _, _ = evaluate(gold_ents, pred_ents)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            
            # Считаем по классам (упрощенно, через пересечение множеств)
            gold_set = {(e["start"], e["end"], e["label"]) for e in gold_ents}
            pred_set = {(e["start"], e["end"], e["label"]) for e in pred_ents}
            
            for e in pred_set:
                if e in gold_set:
                    class_stats[e[2]]["tp"] += 1
                else:
                    class_stats[e[2]]["fp"] += 1
            for e in gold_set:
                if e not in pred_set:
                    class_stats[e[2]]["fn"] += 1

    print("=== ОЦЕНКА РЕГУЛЯРНЫХ ВЫРАЖЕНИЙ (классы EMAIL, PHONE, ID) ===")
    p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    print(f"Micro: P={p:.4f}, R={r:.4f}, F1={f1:.4f} (TP={total_tp}, FP={total_fp}, FN={total_fn})")
    print()
    
    for c in target_classes:
        tp, fp, fn = class_stats[c]["tp"], class_stats[c]["fp"], class_stats[c]["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        print(f"{c}: P={p:.4f}, R={r:.4f}, F1={f1:.4f} (TP={tp}, FP={fp}, FN={fn})")

if __name__ == "__main__":
    main()