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

## Установка

```bash
git clone https://github.com/YOUR_USERNAME/crypto_trend_predictor
cd crypto_trend_predictor
pip install -r requirements.txt
```

## Запуск

### Вариант 1 — Веб-приложение (фронт + бэк)
```bash
# Терминал 1: запустить бэкенд
python run_backend.py

# Открыть в браузере:
frontend/index.html
```

### Вариант 2 — Десктопное приложение
```bash
python run_desktop.py
```

## API эндпоинты

| Метод | URL | Описание |
|-------|-----|----------|
| GET  | `/api/status`     | Статус сервера |
| POST | `/api/load`       | Загрузить данные |
| GET  | `/api/prices`     | OHLCV для графика |
| GET  | `/api/indicators` | RSI, MACD, BB |
| POST | `/api/train`      | Запустить обучение |
| GET  | `/api/progress`   | Прогресс обучения |
| GET  | `/api/results`    | Метрики моделей |
| GET  | `/api/predict`    | Прогнозы на тест-выборке |

### Пример `/api/load`
```json
{
  "source": "synthetic",
  "n": 1500
}
```
Для Binance:
```json
{
  "source": "binance",
  "sym1": "BTCUSDT",
  "sym2": "ETHUSDT",
  "interval": "1h",
  "n": 1000
}
```

### Пример `/api/train`
```json
{
  "horizon": 4,
  "threshold": 0.0,
  "target_asset": 1,
  "train_ratio": 0.70,
  "val_ratio": 0.15,
  "models": ["Random Forest", "Gradient Boosting", "Logistic Regression"]
}
```

## Технические индикаторы (признаки)

RSI (7/14/21), MACD + гистограмма, Bollinger Bands (%B, ширина),
ATR, Stochastic %K/%D, Williams %R, CCI, OBV, VWAP, SMA/EMA (5/10/20/50),
логарифмические доходности (1/3/7/14 свечей), волатильность, объём,
временные признаки (sin/cos часа и дня), межактивные признаки.

## Подводные камни (важно для диплома)

- **Data leakage**: `RobustScaler` обучается только на train, применяется к val/test
- **Lookahead bias**: все индикаторы используют только прошлые данные
- **Разделение по времени**: никаких `shuffle` — строго хронологически
- **Несбалансированность**: `class_weight='balanced'` во всех моделях
