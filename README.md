# 📈 Crypto Trend Predictor

Система предсказания направления движения двух криптовалют методами ML.

## Структура

```
crypto_app/
├── backend/
│   ├── app.py              # Flask REST API (порт 5000)
│   └── src/
│       ├── data_loader.py  # Загрузка данных (синтетика / Binance / CSV)
│       ├── features.py     # Технические индикаторы + целевая переменная
│       └── models.py       # ML-модели (LR, RF, GB, XGBoost, LightGBM)
├── frontend/
│   └── index.html          # Веб-интерфейс (открыть в браузере)
├── desktop/
│   └── desktop_app.py      # Десктопное приложение (tkinter)
├── run_backend.py          # Запуск бэкенда
├── run_desktop.py          # Запуск десктопа
└── requirements.txt
```

