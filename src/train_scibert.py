import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, BertForTokenClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from pathlib import Path
from schema import LABELS, LABEL2ID, ID2LABEL
import random

SEED = 42
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LR = 3e-5
MODEL_NAME = "allenai/scibert_scivocab_uncased" # <--- Меняем модель на SciBERT

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class NERDataset(Dataset):
    def __init__(self, filepath, tokenizer):
        self.tokenizer = tokenizer
        self.data = [json.loads(line) for line in open(filepath, "r", encoding="utf-8")]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        rec = self.data[idx]
        encoding = self.tokenizer(rec["text"], max_length=MAX_LEN, padding="max_length", truncation=True, return_offsets_mapping=True, return_tensors="pt")
        labels = [-100] * MAX_LEN
        offsets = encoding["offset_mapping"][0].tolist()
        
        for i, (tok_start, tok_end) in enumerate(offsets):
            if tok_start != tok_end:
                labels[i] = LABEL2ID["O"]

        for ent in rec["entities"]:
            is_first = True
            for i, (tok_start, tok_end) in enumerate(offsets):
                if tok_start == tok_end: continue
                if tok_start >= ent["start"] and tok_end <= ent["end"]:
                    if is_first:
                        labels[i] = LABEL2ID[f"B-{ent['label']}"]
                        is_first = False
                    else:
                        labels[i] = LABEL2ID[f"I-{ent['label']}"]
                        
        return {
            "input_ids": encoding["input_ids"][0],
            "attention_mask": encoding["attention_mask"][0],
            "labels": torch.tensor(labels, dtype=torch.long)
        }

def train():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = DataLoader(NERDataset("data/synthetic/train.jsonl", tokenizer), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(NERDataset("data/synthetic/val.jsonl", tokenizer), batch_size=BATCH_SIZE)
    
    model = BertForTokenClassification.from_pretrained(MODEL_NAME, num_labels=len(LABELS)).to(device)
    optimizer = AdamW(model.parameters(), lr=LR)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, len(train_loader) * EPOCHS)
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device), labels=batch["labels"].to(device))
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        print(f"Эпоха {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
        
    Path("runs").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "runs/scibert_ner.pth")
    print("Модель SciBERT сохранена в runs/scibert_ner.pth")

if __name__ == "__main__":
    train()