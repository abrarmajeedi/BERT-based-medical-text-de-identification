import sys, json, random, re
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, BertForTokenClassification

sys.path.append(str(Path(__file__).parent))
from schema import LABELS, LABEL2ID, ID2LABEL, ENTITY_TYPES
from regex_baseline import REGEX_PATTERNS, extract_entities as regex_extract

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 128

def extract_entities_from_preds(preds, offsets, id2label):
    entities, current_ent = [], None
    for pred_id, (tok_start, tok_end) in zip(preds, offsets):
        if tok_start == tok_end:
            continue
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

def strict_counts(gold_ents, pred_ents):
    g = {(e["start"], e["end"], e["label"]) for e in gold_ents}
    p = {(e["start"], e["end"], e["label"]) for e in pred_ents}
    tp = len(g & p)
    fp = len(p - g)
    fn = len(g - p)
    return tp, fp, fn

def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f

def load_records():
    with open("data/synthetic/test.jsonl", "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def run_model(model_name, weights_path, records):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = BertForTokenClassification.from_pretrained(model_name, num_labels=len(LABELS))
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    all_preds, all_golds = [], []
    tok_correct, tok_total = 0, 0

    for rec in records:
        text = rec["text"]
        inputs = tokenizer(text, max_length=MAX_LEN, padding="max_length",
                           truncation=True, return_offsets_mapping=True, return_tensors="pt")
        offsets = inputs.pop("offset_mapping")[0].tolist()
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        # Эталонные метки для подсчета токен-аккураси
        gold_labels = [-100] * MAX_LEN
        for i, (ts, te) in enumerate(offsets):
            if ts != te:
                gold_labels[i] = LABEL2ID["O"]
        for ent in rec["entities"]:
            first = True
            for i, (ts, te) in enumerate(offsets):
                if ts == te: continue
                if ts >= ent["start"] and te <= ent["end"]:
                    gold_labels[i] = LABEL2ID[f"B-{ent['label']}"] if first else LABEL2ID[f"I-{ent['label']}"]
                    first = False

        with torch.no_grad():
            logits = model(**inputs).logits
            preds = torch.argmax(logits, dim=-1)[0].cpu().tolist()

        for pr, gl, (ts, te) in zip(preds, gold_labels, offsets):
            if ts != te:  # только реальные токены, без [CLS]/[SEP]/[PAD]
                tok_total += 1
                if pr == gl:
                    tok_correct += 1

        pred_ents = extract_entities_from_preds(preds, offsets, ID2LABEL)
        all_preds.append(pred_ents)
        all_golds.append(rec["entities"])

    token_acc = tok_correct / tok_total if tok_total else 0.0
    return all_golds, all_preds, token_acc

def macro_micro(golds, preds, classes):
    cls_stats = {c: {"tp": 0, "fp": 0, "fn": 0} for c in classes}
    total_tp = total_fp = total_fn = 0
    for g_list, p_list in zip(golds, preds):
        g_set = {(e["start"], e["end"], e["label"]) for e in g_list if e["label"] in classes}
        p_set = {(e["start"], e["end"], e["label"]) for e in p_list if e["label"] in classes}
        tp = len(g_set & p_set)
        fp = len(p_set - g_set)
        fn = len(g_set - p_set)
        total_tp += tp; total_fp += fp; total_fn += fn
        for e in (g_set & p_set): cls_stats[e[2]]["tp"] += 1
        for e in (p_set - g_set): cls_stats[e[2]]["fp"] += 1
        for e in (g_set - p_set): cls_stats[e[2]]["fn"] += 1

    micro = prf(total_tp, total_fp, total_fn)
    ps, rs, fs = [], [], []
    for c in classes:
        s = cls_stats[c]
        p, r, f = prf(s["tp"], s["fp"], s["fn"])
        ps.append(p); rs.append(r); fs.append(f)
    macro = (float(np.mean(ps)), float(np.mean(rs)), float(np.mean(fs)))
    return micro, macro, cls_stats, (total_tp, total_fp, total_fn)

def bootstrap_ci(golds, preds, classes, n_iter=1000, seed=42):
    rng = random.Random(seed)
    n = len(golds)
    f1s = []
    for _ in range(n_iter):
        idxs = [rng.randrange(n) for _ in range(n)]
        g_sub = [golds[i] for i in idxs]
        p_sub = [preds[i] for i in idxs]
        micro, _, _, _ = macro_micro(g_sub, p_sub, classes)
        f1s.append(micro[2])
    return float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))

def confusion_and_boundaries(golds, preds):
    """
    Матрица путаницы типов + подсчет ошибок границ.
    Сопоставляем сущности по пересечению один-к-одному (жадно по длине пересечения).
    """
    types = list(ENTITY_TYPES)
    cm = {g: {p: 0 for p in types} for g in types}
    missed = {g: 0 for g in types}
    false_pos = {p: 0 for p in types}
    boundary_errors = 0
    correct_type_wrong_boundary = 0

    for g_list, p_list in zip(golds, preds):
        g_left = [dict(e) for e in g_list]
        p_left = [dict(e) for e in p_list]
        # Сначала строгие совпадения
        g_keys = {(e["start"], e["end"], e["label"]) for e in g_left}
        p_keys = {(e["start"], e["end"], e["label"]) for e in p_left}
        exact = g_keys & p_keys
        g_left = [e for e in g_left if (e["start"], e["end"], e["label"]) not in exact]
        p_left = [e for e in p_left if (e["start"], e["end"], e["label"]) not in exact]

        # Затем пересекающиеся пары
        pairs = []
        for gi, ge in enumerate(g_left):
            for pi, pe in enumerate(p_left):
                overlap = min(ge["end"], pe["end"]) - max(ge["start"], pe["start"])
                if overlap > 0:
                    pairs.append((overlap, gi, pi))
        pairs.sort(reverse=True)
        used_g, used_p = set(), set()
        for ov, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi); used_p.add(pi)
            ge, pe = g_left[gi], p_left[pi]
            if ge["label"] == pe["label"]:
                boundary_errors += 1
                correct_type_wrong_boundary += 1
            else:
                cm[ge["label"]][pe["label"]] += 1

        for gi, ge in enumerate(g_left):
            if gi not in used_g:
                missed[ge["label"]] += 1
        for pi, pe in enumerate(p_left):
            if pi not in used_p:
                false_pos[pe["label"]] += 1

    return cm, missed, false_pos, boundary_errors

def main():
    records = load_records()
    print("Загрузка моделей...")

    golds_ru, preds_ru, tok_acc_ru = run_model("DeepPavlov/rubert-base-cased", "runs/rubert_ner.pth", records)
    golds_sci, preds_sci, tok_acc_sci = run_model("allenai/scibert_scivocab_uncased", "runs/scibert_ner.pth", records)

    # Regex предсказания
    golds_re, preds_re = [], []
    for rec in records:
        golds_re.append([e for e in rec["entities"] if e["label"] in REGEX_PATTERNS])
        preds_re.append(regex_extract(rec["text"]))

    all_classes = ENTITY_TYPES
    regex_classes = list(REGEX_PATTERNS.keys())

    micro_ru, macro_ru, cls_ru, totals_ru = macro_micro(golds_ru, preds_ru, all_classes)
    micro_sci, macro_sci, cls_sci, totals_sci = macro_micro(golds_sci, preds_sci, all_classes)
    micro_re, macro_re, cls_re, totals_re = macro_micro(golds_re, preds_re, regex_classes)

    ci_ru = bootstrap_ci(golds_ru, preds_ru, all_classes)
    ci_sci = bootstrap_ci(golds_sci, preds_sci, all_classes)
    ci_re = bootstrap_ci(golds_re, preds_re, regex_classes)

    cm, missed, fp_types, boundary_errors = confusion_and_boundaries(golds_ru, preds_ru)

    lines = []
    lines.append("\n## 4. Расширенные таблицы (раздел 6)\n")

    lines.append("### Сводное сравнение подходов\n")
    lines.append("| Подход | Классы оценки | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 | Token Acc | 95% CI F1 (Micro) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    lines.append(f"| Regex | EMAIL, PHONE, ID | {micro_re[0]:.3f} | {micro_re[1]:.3f} | {micro_re[2]:.3f} | {macro_re[0]:.3f} | {macro_re[1]:.3f} | {macro_re[2]:.3f} | n/a | [{ci_re[0]:.3f}, {ci_re[1]:.3f}] |")
    lines.append(f"| SciBERT | все 8 | {micro_sci[0]:.3f} | {micro_sci[1]:.3f} | {micro_sci[2]:.3f} | {macro_sci[0]:.3f} | {macro_sci[1]:.3f} | {macro_sci[2]:.3f} | {tok_acc_sci:.3f} | [{ci_sci[0]:.3f}, {ci_sci[1]:.3f}] |")
    lines.append(f"| RuBERT | все 8 | {micro_ru[0]:.3f} | {micro_ru[1]:.3f} | {micro_ru[2]:.3f} | {macro_ru[0]:.3f} | {macro_ru[1]:.3f} | {macro_ru[2]:.3f} | {tok_acc_ru:.3f} | [{ci_ru[0]:.3f}, {ci_ru[1]:.3f}] |")

    lines.append("\n### RuBERT: метрики по классам и пропуски (FN)\n")
    lines.append("| Класс | P | R | F1 | TP | FP | FN (пропуски) |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in all_classes:
        s = cls_ru[c]
        p, r, f = prf(s["tp"], s["fp"], s["fn"])
        lines.append(f"| {c} | {p:.3f} | {r:.3f} | {f:.3f} | {s['tp']} | {s['fp']} | {s['fn']} |")

    lines.append("\n### Матрица путаницы типов (RuBERT, пересекающиеся неверные типы)\n")
    header = "| Gold \\ Pred | " + " | ".join(all_classes) + " | Пропущено (FN) |"
    lines.append(header)
    lines.append("|---" * (len(all_classes) + 2) + "|")
    for g in all_classes:
        row = f"| {g} | " + " | ".join(str(cm[g][p]) for p in all_classes) + f" | {missed[g]} |"
        lines.append(row)

    lines.append("\n### Ошибки границ и ложные срабатывания (RuBERT)\n")
    lines.append(f"- Ошибки границ при верном типе: {boundary_errors}")
    lines.append("- Ложные срабатывания по типам (без пересечения с gold): " +
                 ", ".join(f"{k}: {v}" for k, v in fp_types.items() if v > 0))

    # Дописываем в отчет
    report_path = Path("reports/lab04-report.md")
    text = report_path.read_text(encoding="utf-8")
    marker = "<!-- EXTRA_TABLES_START -->"
    if marker in text:
        text = text.split(marker)[0].rstrip() + "\n\n" + marker + "\n" + "\n".join(lines) + "\n"
    else:
        text = text.rstrip() + "\n\n" + marker + "\n" + "\n".join(lines) + "\n"
    report_path.write_text(text, encoding="utf-8")

    print("Таблицы добавлены в reports/lab04-report.md")

if __name__ == "__main__":
    main()