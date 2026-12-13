import json
from pathlib import Path
from transformers import AutoTokenizer
from schema import LABEL2ID

def align_labels(word_labels, word_ids):
    """
    Преобразует метки слов в метки подтокенов.
    word_labels: список строк (например, ['B-LOC', 'O'])
    word_ids: список от токенизатора (какому слову принадлежит подтокен)
    """
    result = []
    previous_word_idx = None
    for word_idx in word_ids:
        # 1. Специальные токены (CLS, SEP, PAD) не имеют word_id (None)
        if word_idx is None:
            result.append(-100)
        # 2. Первый подтокен нового слова получает исходную метку
        elif word_idx != previous_word_idx:
            result.append(LABEL2ID[word_labels[word_idx]])
        # 3. Остальные подтокены того же слова получают -100
        else:
            result.append(-100)
        previous_word_idx = word_idx
    return result

def text_to_words_and_labels(text, entities):
    """
    Разбивает текст на слова и присваивает им BIO-метки на основе сущностей.
    """
    words = []
    labels = []
    
    # Простой алгоритм: идем по тексту посимвольно, собираем слова.
    # Так как у нас синтетика, символы разделители - пробелы и знаки препинания.
    import re
    # Находим все слова (буквы, цифры и внутренние дефисы/точки)
    for match in re.finditer(r'\S+', text):
        word = match.group()
        start, end = match.start(), match.end()
        
        # Ищем, попадает ли это слово в какую-то сущность
        current_label = "O"
        for ent in entities:
            # Если слово пересекается с сущностью
            if not (end <= ent["start"] or start >= ent["end"]):
                # Если слово начинается там же, где сущность, ставим B-
                if start == ent["start"]:
                    current_label = f"B-{ent['label']}"
                else:
                    current_label = f"I-{ent['label']}"
                break
        
        words.append(word)
        labels.append(current_label)
    return words, labels

def main():
    # Инициализируем токенизатор RuBERT
    model_name = "DeepPavlov/rubert-base-cased"
    print(f"Загрузка токенизатора {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Читаем одну запись для теста
    filepath = Path("data/synthetic/train.jsonl")
    with open(filepath, "r", encoding="utf-8") as f:
        line = f.readline()
        rec = json.loads(line)
    
    words, word_labels = text_to_words_and_labels(rec["text"], rec["entities"])
    
    # Токенизируем список слов (is_split_into_words=True)
    encoding = tokenizer(words, is_split_into_words=True, truncation=True, max_length=128)
    word_ids = encoding.word_ids()
    
    sub_token_labels = align_labels(word_labels, word_ids)
    
    print("\n--- ИСХОДНЫЙ ТЕКСТ ---")
    print(rec["text"])
    
    print("\n--- СЛОВА И ИХ МЕТКИ ---")
    for w, l in zip(words, word_labels):
        print(f"{w:20} | {l}")
        
    print("\n--- ПОДТОКЕНЫ И ИХ МЕТКИ (то, что увидит модель) ---")
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"])
    for t, l in zip(tokens, sub_token_labels):
        print(f"{t:20} | {l}")

if __name__ == "__main__":
    main()