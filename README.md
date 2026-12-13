# Лабораторная работа №4: Обезличивание медицинских данных (NER)

## Обзор проекта

Репозиторий содержит пайплайн для обучения и оценки моделей распознавания именованных сущностей (NER) с целью обезличивания медицинских текстов. Работа выполнена на синтетическом корпусе.

## Структура

- src/ — исходный код.
- data/synthetic/ — сгенерированные данные.
- reports/ — отчет и паспорта.
- tests/ — тесты.

## Установка

python -m venv .venv
.\.venv\ScriptsActivate (Windows)
pip install -r requirements-course.txt

## Порядок запуска

1. python src/generate_corpus.py
2. python src/validate_corpus.py
3. python src/train_rubert.py
4. python src/evaluate_rubert.py
5. python src/mask_text.py

## Использование ИИ

ИИ использовался как вспомогательный инструмент для диагностики окружения, поиска опечаток в коде и структурирования текста.

## Результаты

Смотреть:
reports/lab04-report.md. F1 RuBERT = 0.608.
