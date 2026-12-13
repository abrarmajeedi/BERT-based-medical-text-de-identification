import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, BertForTokenClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from pathlib import Path
from schema import LABELS, LABEL2ID, ID2LABEL
import random

# Гиперпараметры
SEED = 42
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LR = 3e-5
MODEL_NAME = "DeepPavlov/rubert-base-cased"

# Фиксируем seed
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Устройство: {device}")

class NERDataset(Dataset):
    def __init__(self, filepath, tokenizer):
        self.tokenizer = tokenizer
        self.data = []
        
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                self.data.append(rec)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        rec = self.data[idx]
        text = rec["text"]
        entities = rec["entities"]
        
        # Токенизируем с offset_mapping (символьные границы подтокенов)
        encoding = self.tokenizer(
            text,
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_offsets_mapping=True,
            return_tensors="pt"
        )
        
        labels = [-100] * MAX_LEN
        offsets = encoding["offset_mapping"][0].tolist()

        o_label_id = LABEL2ID["O"]
        for i, (tok_start, tok_end) in enumerate(offsets):
            if tok_start != tok_end:  # Пропускаем [CLS], [SEP], [PAD]
                labels[i] = o_label_id
        
        # Проходим по сущностям и размечаем токены
        for ent in entities:
            ent_start, ent_end = ent["start"], ent["end"]
            ent_label = ent["label"]
            b_label_id = LABEL2ID[f"B-{ent_label}"]
            i_label_id = LABEL2ID[f"I-{ent_label}"]
            
            is_first_token = True
            for i, (tok_start, tok_end) in enumerate(offsets):
                # Пропускаем служебные токены
                if tok_start == tok_end:
                    continue
                # Если токен попадает в границы сущности
                if tok_start >= ent_start and tok_end <= ent_end:
                    if is_first_token:
                        labels[i] = b_label_id
                        is_first_token = False
                    else:
                        labels[i] = i_label_id
        
        # Возвращаем словарь, очищенный от offset_mapping для модели
        return {
            "input_ids": encoding["input_ids"][0],
            "attention_mask": encoding["attention_mask"][0],
            "labels": torch.tensor(labels, dtype=torch.long)
        }

def train():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    print("Загрузка данных...")
    train_dataset = NERDataset(Path("data/synthetic/train.jsonl"), tokenizer)
    val_dataset = NERDataset(Path("data/synthetic/val.jsonl"), tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    model = BertForTokenClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID
    ).to(device)
    
    optimizer = AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    
    for epoch in range(EPOCHS):
        print(f"\n--- Эпоха {epoch+1}/{EPOCHS} ---")
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            model.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
        avg_train_loss = total_loss / len(train_loader)
        print(f"Train Loss: {avg_train_loss:.4f}")
        
        # Валидация
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                val_loss += outputs.loss.item()
                
                # Считаем точность по токенам (только там, где не -100)
                preds = torch.argmax(outputs.logits, dim=-1)
                mask = labels != -100
                correct += (preds[mask] == labels[mask]).sum().item()
                total += mask.sum().item()
                
        avg_val_loss = val_loss / len(val_loader)
        acc = correct / total
        print(f"Val Loss: {avg_val_loss:.4f}, Token Acc: {acc:.4f}")
        
    # Сохраняем модель
    Path("runs").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "runs/rubert_ner.pth")
    print("\nМодель сохранена в runs/rubert_ner.pth")

if __name__ == "__main__":
    train()