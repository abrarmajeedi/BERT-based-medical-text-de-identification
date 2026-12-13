import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from mask_text import mask_entities
from regex_baseline import evaluate

def test_mask_preserves_text_and_removes_pii():
    text = "Пациент Иванов Иван, телефон +7 900 000-00-00."
    entities = [
        {"start": 8, "end": 19, "label": "NAME"},
        {"start": 30, "end": 45, "label": "PHONE"}
    ]
    masked = mask_entities(text, entities)
    assert "[NAME]" in masked
    assert "[PHONE]" in masked
    assert "Иванов Иван" not in masked
    assert "+7 900 000-00-00" not in masked
    assert masked.startswith("Пациент")
    assert masked.endswith(".")

def test_metrics_evaluation():
    gold = [{"start": 0, "end": 5, "label": "NAME"}]
    pred = [
        {"start": 0, "end": 5, "label": "NAME"},
        {"start": 10, "end": 15, "label": "DATE"}
    ]
    tp, fp, fn, p, r, f1 = evaluate(gold, pred)
    assert tp == 1
    assert fp == 1
    assert fn == 0
    assert p == 0.5
    assert r == 1.0
