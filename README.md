# Parking CV System

Веб-приложение на Streamlit для определения занятости парковочного места с помощью нейросети EfficientNet-B0.

## Запуск

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Положите файл весов `efficientnet_b0.pth` в корень проекта (рядом с `app.py`).

```bash
streamlit run app.py
```

## Структура

- `app.py` — интерфейс и инференс модели
- `requirements.txt` — зависимости Python

## Примечание

Веса модели, тестовые фотографии и локальная история проверок в репозиторий не включены.
