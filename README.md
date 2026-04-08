# Прогнозирование логистических отгрузок

Production-ready пайплайн для прогнозирования отгрузок на 8 часов вперёд.

## Обзор пайплайна

1. **Feature Engineering** – извлечение признаков Physical Queues из динамики статусов маршрутов
2. **Modeling** – Direct Multi-horizon LightGBM с Poisson/MAE бэггингом (8 отдельных моделей)
3. **Ensembling** – адаптивное взвешивание на основе локальной дисперсии
4. **Post-processing** – выравнивание Zero-Bias через Geometric Mean и Smart Integer Quantization

## Метрика

WAPE + |Relative Bias| на целочисленных счётчиках отгрузок.

## Установка

```bash
pip install -r requirements.txt
```

## Использование

```bash
python run_pipeline.py --train data/train.parquet --test data/test.parquet
```

Результат: `submission.csv` с целочисленными прогнозами на 8 горизонтов.