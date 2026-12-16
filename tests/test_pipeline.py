import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "src"))

from mask_text import mask_entities
from regex_baseline import evaluate
from validate_corpus import check_record
from tokenize_data import align_labels
from schema import LABEL2ID


def test_char_positions_restore_substring():
    text = "Пациент Иванов Иван, телефон +7 900 000-00-00."
    name_start = text.index("Иванов Иван")
    phone_start = text.index("+7 900 000-00-00")
    entities = [
        {"start": name_start, "end": name_start + len("Иванов Иван"), "label": "NAME"},
        {"start": phone_start, "end": phone_start + len("+7 900 000-00-00"), "label": "PHONE"},
    ]
    assert text[entities[0]["start"]:entities[0]["end"]] == "Иванов Иван"
    assert text[entities[1]["start"]:entities[1]["end"]] == "+7 900 000-00-00"


def test_bounds_and_no_overlap():
    rec = {
        "id": "t1",
        "group": "patient_00",
        "text": "Иванов Иван 12.03.2026.",
        "entities": [
            {"start": 0, "end": 11, "label": "NAME"},
            {"start": 12, "end": 22, "label": "DATE"},
        ],
    }
    check_record(rec)

    bad = {
        "id": "t2",
        "group": "patient_00",
        "text": "Иванов Иван",
        "entities": [
            {"start": 0, "end": 7, "label": "NAME"},
            {"start": 5, "end": 11, "label": "NAME"},
        ],
    }
    try:
        check_record(bad)
        assert False, "Ожидалось исключение на пересечении"
    except AssertionError:
        pass


def test_label_count_matches_token_count():
    word_labels = ["B-DATE", "O"]
    word_ids = [None, 0, 0, 1, None]
    labels = align_labels(word_labels, word_ids)
    assert len(labels) == len(word_ids)


def test_special_tokens_have_ignore_index():
    word_labels = ["B-DATE"]
    word_ids = [None, 0, 0, None]
    labels = align_labels(word_labels, word_ids)
    assert labels[0] == -100
    assert labels[-1] == -100
    assert labels[1] == LABEL2ID["B-DATE"]
    assert labels[2] == -100


def test_metrics_evaluation_tp_fp_fn():
    gold = [
        {"start": 0, "end": 5, "label": "NAME"},
        {"start": 20, "end": 25, "label": "DATE"},
    ]
    pred = [
        {"start": 0, "end": 5, "label": "NAME"},
        {"start": 10, "end": 15, "label": "PHONE"},
    ]
    tp, fp, fn, p, r, f1 = evaluate(gold, pred)
    assert tp == 1
    assert fp == 1
    assert fn == 1
    assert p == 0.5
    assert r == 0.5
    assert f1 == 0.5


def test_mask_removes_pii_and_keeps_text():
    text = "Пациент Иванов Иван, телефон +7 900 000-00-00."
    name_start = text.index("Иванов Иван")
    phone_start = text.index("+7 900 000-00-00")
    entities = [
        {"start": name_start, "end": name_start + len("Иванов Иван"), "label": "NAME"},
        {"start": phone_start, "end": phone_start + len("+7 900 000-00-00"), "label": "PHONE"},
    ]
    masked = mask_entities(text, entities)
    assert masked == "Пациент [NAME], телефон [PHONE]."
    assert "Иванов Иван" not in masked
    assert "+7 900 000-00-00" not in masked
