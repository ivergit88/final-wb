# Прогнозирование логистических отгрузок

Production-ready пайплайн для прогнозирования отгрузок на 8 часов вперёд.

## Обзор пайплайна

1. **Feature Engineering** — извлечение признаков Physical Queues из динамики статусов маршрутов
2. **Modeling** — Direct Multi-horizon LightGBM с Poisson/MAE-бэггингом (8 отдельных моделей)
3. **Ensembling** — адаптивное взвешивание на основе локальной дисперсии
4. **Post-processing** — выравнивание Zero-Bias через Geometric Mean и Smart Integer Quantization

## Метрика

WAPE + |Relative Bias| на целочисленных счётчиках отгрузок.

## Структура репозитория

```text
.
├── README.md
├── requirements.txt
├── run_pipeline.py
└── src/
    ├── __init__.py
    ├── config.py
    ├── features.py
    ├── train.py
    ├── ensembling.py
    └── postprocess.py
```

## Требования

- Python 3.10+
- Установленные зависимости из `requirements.txt`

## Установка

```bash
pip install -r requirements.txt
```

## Запуск

```bash
python run_pipeline.py --train data/train.parquet --test data/test.parquet
```

Дополнительно:

```bash
python run_pipeline.py --train data/train.parquet --test data/test.parquet --output submission.csv
```

Результат: `submission.csv` с целочисленными прогнозами на 8 горизонтов.

## Необходимые артефакты для проверки

### 1) Код

- Репозиторий содержит полный код обучения и инференса.
- Отдельные предобученные веса не требуются: модели обучаются на переданных train-данных.

### 2) Датасеты

- Пайплайн ожидает входные parquet-файлы:
  - `--train data/train.parquet`
  - `--test data/test.parquet`

Минимально ожидаемые колонки:

- `route_id`
- `timestep`
- `s1`
- `s3`
- `s4`
- `s6`

### 3) Конфигурация

- Основные параметры пайплайна зафиксированы в `src/config.py`:
  - горизонт прогноза: 8
  - временные слоты в сутках: 48
  - лаги: `[0, 1, 2, 4]`
  - гиперпараметры LightGBM

## Быстрая проверка работоспособности

Проверка синтаксической корректности:

```bash
python -m compileall run_pipeline.py src
```

Если команда проходит без ошибок, код готов к запуску при наличии входных parquet-данных.