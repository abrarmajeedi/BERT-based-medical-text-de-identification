import json
import torch
from transformers import AutoTokenizer, BertForTokenClassification
from pathlib import Path
from schema import LABELS, ID2LABEL
from torch.utils.data import DataLoader
import numpy as np

MODEL_NAME = "DeepPavlov/rubert-base-cased"
MAX_LEN = 128
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def extract_entities_from_predictions(preds, offsets, id2label):
    """Собирает BIO-метки обратно в сущности с границами (start, end, label)"""
    entities = []
    current_ent = None
    
    for pred_id, (tok_start, tok_end) in zip(preds, offsets):
        if tok_start == tok_end:  # Специальные токены [CLS], [SEP], [PAD]
            continue
            
        label = id2label[pred_id]
        
        if label.startswith("B-"):
            if current_ent:
                entities.append(current_ent)
            current_ent = {"start": tok_start, "end": tok_end, "label": label[2:]}
        elif label.startswith("I-"):
            if current_ent and current_ent["label"] == label[2:]:
                current_ent["end"] = tok_end
            else:
                # Если I- идет без B-, считаем это началом новой (ошибочной) сущности
                if current_ent:
                    entities.append(current_ent)
                current_ent = {"start": tok_start, "end": tok_end, "label": label[2:]}
        else:  # O
            if current_ent:
                entities.append(current_ent)
                current_ent = None
                
    if current_ent:
        entities.append(current_ent)
    return entities

def get_metrics(gold_ents, pred_ents):
    """Строгая оценка: точное совпадение начала, конца и типа"""
    gold_set = {(e["start"], e["end"], e["label"]) for e in gold_ents}
    pred_set = {(e["start"], e["end"], e["label"]) for e in pred_ents}
    
    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    
    return tp, fp, fn

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = BertForTokenClassification.from_pretrained(MODEL_NAME, num_labels=len(LABELS))
    model.load_state_dict(torch.load("runs/rubert_ner.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    test_file = Path("data/synthetic/test.jsonl")
    
    overall_tp, overall_fp, overall_fn = 0, 0, 0
    class_stats = {label: {"tp": 0, "fp": 0, "fn": 0} for label in set(l.split("-")[-1] for l in LABELS if l != "O")}

    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            text = rec["text"]
            gold_ents = rec["entities"]
            
            # Токенизация
            inputs = tokenizer(text, max_length=MAX_LEN, padding="max_length", truncation=True, return_offsets_mapping=True, return_tensors="pt")
            offsets = inputs.pop("offset_mapping")[0].tolist()
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
                preds = torch.argmax(outputs.logits, dim=-1)[0].cpu().tolist()
            
            pred_ents = extract_entities_from_predictions(preds, offsets, ID2LABEL)
            
            # Считаем ошибки
            tp, fp, fn = get_metrics(gold_ents, pred_ents)
            overall_tp += tp
            overall_fp += fp
            overall_fn += fn
            
            # Детализация по классам
            gold_set = {(e["start"], e["end"], e["label"]) for e in gold_ents}
            pred_set = {(e["start"], e["end"], e["label"]) for e in pred_ents}
            
            for e in pred_set:
                if e in gold_set: class_stats[e[2]]["tp"] += 1
                else: class_stats[e[2]]["fp"] += 1
            for e in gold_set:
                if e not in pred_set: class_stats[e[2]]["fn"] += 1

    # Вывод общих метрик
    precision = overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) > 0 else 0
    recall = overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print("=== ОЦЕНКА RuBERT НА ТЕСТОВОЙ ВЫБОРКЕ (Micro) ===")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"Всего верных (TP): {overall_tp}, лишних (FP): {overall_fp}, пропущено (FN): {overall_fn}")
    
    print("\n=== ПО КЛАССАМ ===")
    for c, stats in class_stats.items():
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        print(f"{c:8} | P: {p:.2f} | R: {r:.2f} | F1: {f:.2f} | (TP={tp}, FP={fp}, FN={fn})")

if __name__ == "__main__":
    main()