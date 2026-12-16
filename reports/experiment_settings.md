# Настройки эксперимента (раздел 5.2)

## Окружение и оборудование

| Параметр            | Значение                |
| ------------------- | ----------------------- |
| ОС                  | Windows (win32, 64-bit) |
| Python              | 3.12.9                  |
| Устройство обучения | CPU (CUDA недоступна)   |
| torch               | 2.15.0                  |
| transformers        | 5.27.1                  |
| tokenizers          | 0.23.3                  |
| datasets            | 5.2.0                   |
| numpy               | 2.5.5                   |
| scikit-learn        | 1.10.0                  |
| pandas              | 3.1.2                   |
| seqeval             | 1.2.2                   |
| pytest              | 9.2.0                   |

## Контрольные точки и токенизаторы

| Модель  | Имя checkpoint                     | Токенизатор                                                         | Веса                   |
| ------- | ---------------------------------- | ------------------------------------------------------------------- | ---------------------- |
| RuBERT  | `DeepPavlov/rubert-base-cased`     | `AutoTokenizer.from_pretrained("DeepPavlov/rubert-base-cased")`     | `runs/rubert_ner.pth`  |
| SciBERT | `allenai/scibert_scivocab_uncased` | `AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")` | `runs/scibert_ner.pth` |

Ревизия (git commit) моделей на Hugging Face не закреплена; используются имена контрольных точек и версии библиотек из `requirements-course.txt`.

## Гиперпараметры обучения (одинаковые для RuBERT и SciBERT)

| Параметр                       | Значение                                                                                                          |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| SEED (`random`, `torch`)       | 42                                                                                                                |
| MAX_LEN                        | 128                                                                                                               |
| BATCH_SIZE                     | 16                                                                                                                |
| EPOCHS                         | 3                                                                                                                 |
| Learning rate                  | 3e-5                                                                                                              |
| Optimizer                      | `torch.optim.AdamW` (дефолтные `eps=1e-8`, `weight_decay=0.01`)                                                   |
| Затухание весов (weight decay) | дефолтное 0.01, явно не передан                                                                                   |
| Планировщик                    | `get_linear_schedule_with_warmup`, warmup=0, total_steps=`len(train_loader)*epochs`                               |
| Клиппинг градиентов            | 1.0 (RuBERT); для SciBERT не применялся                                                                           |
| Padding / truncation           | `max_length` / да                                                                                                 |
| Стратегия меток                | `offset_mapping`: реальные токены `O`, служебные/pad `-100`; внутри сущности первый подтокен `B-`, остальные `I-` |

## Корпус

| Параметр             | Значение                                     |
| -------------------- | -------------------------------------------- |
| Seed генератора      | 42                                           |
| Записей              | 200 (160 положительных, 40 отрицательных)    |
| Групп (`patient_XX`) | 50                                           |
| Разбиение            | по группам, 70/15/15                         |
| train / val / test   | 35 групп (147) / 7 групп (22) / 8 групп (31) |

## Выбор контрольной точки и использование выборок

- По методичке: лучшая эпоха выбирается по entity-level F1 или полноте критичных классов на `val.jsonl`.
- Фактически в коде: сохраняется последняя эпоха; на валидации логируются `Val Loss` и `Token Acc`. Выбор лучшей эпохи по сущностям не реализован.
- `test.jsonl` используется только в `evaluate_rubert.py`, `evaluate_scibert.py` и `compute_extra_metrics.py` для итоговой оценки.
- Bootstrap-интервал: 1000 итераций, seed=42, 95% ДИ.
