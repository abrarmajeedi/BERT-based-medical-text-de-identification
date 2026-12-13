import json
import torch
from transformers import AutoTokenizer, BertForTokenClassification
from pathlib import Path
from schema import LABELS, ID2LABEL

MODEL_NAME = "allenai/scibert_scivocab_uncased"
MAX_LEN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def extract_entities(preds, offsets, id2label):
    entities, current_ent = [], None
    for pred_id, (tok_start, tok_end) in zip(preds, offsets):
        if tok_start == tok_end: continue
        label = id2label[pred_id]
        if label.startswith("B-"):
            if current_ent: entities.append(current_ent)
            current_ent = {"start": tok_start, "end": tok_end, "label": label[2:]}
        elif label.startswith("I-"):
            if current_ent and current_ent["label"] == label[2:]: current_ent["end"] = tok_end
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
    model.load_state_dict(torch.load("runs/scibert_ner.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    overall_tp, overall_fp, overall_fn = 0, 0, 0

    for line in open("data/synthetic/test.jsonl", "r", encoding="utf-8"):
        rec = json.loads(line)
        inputs = tokenizer(rec["text"], max_length=MAX_LEN, padding="max_length", truncation=True, return_offsets_mapping=True, return_tensors="pt")
        offsets = inputs.pop("offset_mapping")[0].tolist()
        
        with torch.no_grad():
            outputs = model(**{k: v.to(DEVICE) for k, v in inputs.items()})
            preds = torch.argmax(outputs.logits, dim=-1)[0].cpu().tolist()
            
        pred_ents = extract_entities(preds, offsets, ID2LABEL)
        
        gold_set = {(e["start"], e["end"], e["label"]) for e in rec["entities"]}
        pred_set = {(e["start"], e["end"], e["label"]) for e in pred_ents}
        
        overall_tp += len(gold_set & pred_set)
        overall_fp += len(pred_set - gold_set)
        overall_fn += len(gold_set - pred_set)

    p = overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) > 0 else 0
    r = overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    
    print("=== ОЦЕНКА SciBERT (Micro) ===")
    print(f"Precision: {p:.4f}, Recall: {r:.4f}, F1-score: {f1:.4f}")
    print(f"TP: {overall_tp}, FP: {overall_fp}, FN: {overall_fn}")

if __name__ == "__main__":
    main()