# Parking CV System

Веб-приложение на Streamlit для определения занятости парковочного места с помощью нейросети EfficientNet-B0.

## Запуск

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Положите файл весов `efficientnet_b0.pth` в корень проекта (уже есть в репозитории).

```bash
streamlit run app.py
```

## Структура

- `app.py` — интерфейс и инференс модели
- `Practice.ipynb` — ноутбук с обучением/экспериментами
- `efficientnet_b0.pth` — веса обученной модели
- `samples/empty/` — 5 примеров свободных мест
- `samples/occupied/` — 5 примеров занятых мест
- `requirements.txt` — зависимости Python

## Примечание

Полный датасет (`test/`) и локальная история проверок в репозиторий не включены.
