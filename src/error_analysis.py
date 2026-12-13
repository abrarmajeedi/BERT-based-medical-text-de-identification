import json
import torch
from transformers import AutoTokenizer, BertForTokenClassification
from pathlib import Path
from schema import LABELS, ID2LABEL

MODEL_NAME = "DeepPavlov/rubert-base-cased"
MAX_LEN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def extract_entities(preds, offsets, id2label):
    entities = []
    current_ent = None
    for pred_id, (tok_start, tok_end) in zip(preds, offsets):
        if tok_start == tok_end: continue
        label = id2label[pred_id]
        if label.startswith("B-"):
            if current_ent: entities.append(current_ent)
            current_ent = {"start": tok_start, "end": tok_end, "label": label[2:]}
        elif label.startswith("I-"):
            if current_ent and current_ent["label"] == label[2:]:
                current_ent["end"] = tok_end
            else:
                if current_ent: entities.append(current_ent)
                current_ent = {"start": tok_start, "end": tok_end, "label": label[2:]}
        else:
            if current_ent: entities.append(current_ent)
            current_ent = None
    if current_ent: entities.append(current_ent)
    return entities

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = BertForTokenClassification.from_pretrained(MODEL_NAME, num_labels=len(LABELS))
    model.load_state_dict(torch.load("runs/rubert_ner.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    test_file = Path("data/synthetic/test.jsonl")
    errors_found = []
    
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            text = rec["text"]
            gold_ents = rec["entities"]
            
            inputs = tokenizer(text, max_length=MAX_LEN, padding="max_length", truncation=True, return_offsets_mapping=True, return_tensors="pt")
            offsets = inputs.pop("offset_mapping")[0].tolist()
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
                preds = torch.argmax(outputs.logits, dim=-1)[0].cpu().tolist()
            
            pred_ents = extract_entities(preds, offsets, ID2LABEL)
            
            gold_set = {(e["start"], e["end"], e["label"]) for e in gold_ents}
            pred_set = {(e["start"], e["end"], e["label"]) for e in pred_ents}
            
            fn = list(gold_set - pred_set)
            fp = list(pred_set - gold_set)
            
            if not fn and not fp:
                continue
                
            err = {"id": rec["id"], "text": text, "gold": gold_ents, "pred": pred_ents, "types": set()}
            
            for g in fn:
                match_found = False
                for p in fp:
                    # Если есть пересечение позиций, но не полное совпадение
                    if g[0] < p[1] and g[1] > p[0]:
                        match_found = True
                        if g[2] == p[2]:
                            err["types"].add("Неверные границы")
                        else:
                            err["types"].add("Неверный тип")
                if not match_found:
                    err["types"].add("Пропуск (FN)")
                    
            if not err["types"] and fp:
                err["types"].add("Лишняя сущность (FP)")
                
            errors_found.append(err)

    print(f"Найдено записей с ошибками: {len(errors_found)}")
    for i, e in enumerate(errors_found[:12], 1):
        print(f"\n--- Ошибка {i}: {e['id']} ({', '.join(e['types'])}) ---")
        print(f"Текст: {e['text']}")
        print("Эталон:")
        for ent in e['gold']:
            print(f"  [{ent['start']}:{ent['end']}] {ent['label']} -> '{e['text'][ent['start']:ent['end']]}'")
        print("Предсказание:")
        for ent in e['pred']:
            print(f"  [{ent['start']}:{ent['end']}] {ent['label']} -> '{e['text'][ent['start']:ent['end']]}'")

if __name__ == "__main__":
    main()