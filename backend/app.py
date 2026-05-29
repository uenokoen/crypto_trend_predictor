"""
Flask API — Crypto Trend Predictor Backend
==========================================
Запуск: python app.py
Порт:   5000
"""

import sys, json, threading, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, Response

from src.data_loader import generate_synthetic, fetch_binance, align_two
from src.features    import build_dataset, split_and_scale, build_features, rsi, macd, bollinger, atr_val
from src.models      import get_models

app = Flask(__name__)

# ── Глобальное состояние (простое — для одного пользователя) ──────────────
STATE = {
    "df1":      None,
    "df2":      None,
    "data":     None,
    "results":  {},
    "training": False,
    "progress": {"pct": 0, "msg": ""},
    "sym1":     "BTC",
    "sym2":     "ETH",
}


# ── CORS ──────────────────────────────────────────────────────────────────
@app.after_request
def cors(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return response

@app.route("/<path:p>", methods=["OPTIONS"])
def options(p): return "", 204


# ── Утилиты ───────────────────────────────────────────────────────────────
def ok(data=None, **kw):
    payload = {"ok": True}
    if data is not None: payload["data"] = data
    payload.update(kw)
    return jsonify(payload)

def err(msg, code=400):
    return jsonify({"ok": False, "error": msg}), code

def df_to_chart(df: pd.DataFrame, cols=None, last=300):
    """Преобразует DataFrame в список точек для фронта."""
    d = df.tail(last) if last else df
    out = []
    for i, (idx, row) in enumerate(d.iterrows()):
        point = {"i": i}
        if hasattr(idx, "isoformat"):
            point["t"] = idx.isoformat()
        else:
            point["t"] = str(idx)
        for col in (cols or d.columns):
            v = row[col]
            point[col] = None if (np.isnan(v) or np.isinf(v)) else round(float(v), 6)
        out.append(point)
    return out


# ── /api/load — загрузка данных ───────────────────────────────────────────
@app.route("/api/load", methods=["POST"])
def load_data():
    body    = request.get_json(silent=True) or {}
    source  = body.get("source", "synthetic")
    n       = int(body.get("n", 1500))
    sym1    = body.get("sym1", "BTCUSDT")
    sym2    = body.get("sym2", "ETHUSDT")
    interval= body.get("interval", "1h")

    try:
        if source == "synthetic":
            df1 = generate_synthetic(n, start_price=30000, seed=7)
            df2 = generate_synthetic(n, start_price=2000,  seed=13)
            label1, label2 = "BTC (синтетика)", "ETH (синтетика)"
        elif source == "binance":
            df1 = fetch_binance(sym1, interval, limit=min(n,1000), use_cache=False)
            df2 = fetch_binance(sym2, interval, limit=min(n,1000), use_cache=False)
            df1, df2 = align_two(df1, df2)
            label1, label2 = sym1, sym2
        else:
            return err("Неизвестный источник")

        STATE["df1"] = df1
        STATE["df2"] = df2
        STATE["results"] = {}
        STATE["data"]    = None
        STATE["sym1"]    = label1
        STATE["sym2"]    = label2

        return ok({
            "rows": len(df1),
            "label1": label1,
            "label2": label2,
            "price1_last": round(float(df1["close"].iloc[-1]), 2),
            "price2_last": round(float(df2["close"].iloc[-1]), 2),
            "price1_change": round(float(df1["close"].pct_change().iloc[-1]*100), 3),
            "price2_change": round(float(df2["close"].pct_change().iloc[-1]*100), 3),
        })
    except Exception as e:
        return err(str(e))


# ── /api/prices — OHLCV для графиков ─────────────────────────────────────
@app.route("/api/prices", methods=["GET"])
def prices():
    if STATE["df1"] is None:
        return err("Данные не загружены")
    last = int(request.args.get("last", 300))
    asset = int(request.args.get("asset", 1))
    df = STATE["df1"] if asset == 1 else STATE["df2"]
    return ok(df_to_chart(df, ["open","high","low","close","volume"], last))


# ── /api/indicators — технические индикаторы ─────────────────────────────
@app.route("/api/indicators", methods=["GET"])
def indicators():
    if STATE["df1"] is None:
        return err("Данные не загружены")
    last  = int(request.args.get("last", 200))
    asset = int(request.args.get("asset", 1))
    df    = (STATE["df1"] if asset == 1 else STATE["df2"]).tail(last)
    c, h, l = df["close"], df["high"], df["low"]

    rsi14  = rsi(c).round(2)
    ml, ms, mh = macd(c)
    _, _, _, bbpct, _ = bollinger(c)
    atv = atr_val(h, l, c)

    rows = []
    for i, (idx, _) in enumerate(df.iterrows()):
        def safe(s): v = s.iloc[i]; return None if (np.isnan(v) or np.isinf(v)) else round(float(v), 4)
        rows.append({
            "i": i,
            "t": idx.isoformat() if hasattr(idx, "isoformat") else str(i),
            "close": round(float(c.iloc[i]), 2),
            "rsi":   safe(rsi14),
            "macd":  safe(ml), "macd_sig": safe(ms), "macd_hist": safe(mh),
            "bbpct": safe(bbpct), "atr": safe(atv),
        })
    return ok(rows)


# ── /api/train — запуск обучения ──────────────────────────────────────────
@app.route("/api/train", methods=["POST"])
def train():
    if STATE["df1"] is None:
        return err("Сначала загрузите данные")
    if STATE["training"]:
        return err("Обучение уже идёт")

    body       = request.get_json(silent=True) or {}
    horizon    = int(body.get("horizon", 4))
    threshold  = float(body.get("threshold", 0.0)) / 100
    target     = int(body.get("target_asset", 1))
    train_r    = float(body.get("train_ratio", 0.70))
    val_r      = float(body.get("val_ratio", 0.15))
    sel_models = body.get("models", ["Logistic Regression","Random Forest","Gradient Boosting"])

    def worker():
        STATE["training"] = True
        STATE["results"]  = {}
        try:
            STATE["progress"] = {"pct": 2, "msg": "Вычисление признаков..."}
            X, y = build_dataset(STATE["df1"], STATE["df2"],
                                 horizon=horizon, threshold=threshold, target_asset=target)
            data = split_and_scale(X, y, train_r=train_r, val_r=val_r)
            STATE["data"] = data

            all_models = get_models()
            chosen = {n: all_models[n]() for n in sel_models if n in all_models}
            total  = len(chosen)

            for i, (name, model) in enumerate(chosen.items()):
                pct = 10 + int(i / total * 85)
                STATE["progress"] = {"pct": pct, "msg": f"Обучение: {name}..."}
                model.fit(data["X_train"], data["y_train"],
                          X_va=data["X_val"], y_va=data["y_val"])
                STATE["results"][name] = {
                    "train": model.evaluate(data["X_train"], data["y_train"]),
                    "val":   model.evaluate(data["X_val"],   data["y_val"]),
                    "test":  model.evaluate(data["X_test"],  data["y_test"]),
                    "importances": model.importances,
                    "_model": model,
                }

            STATE["progress"] = {"pct": 100, "msg": "Готово"}
        except Exception:
            STATE["progress"] = {"pct": -1, "msg": traceback.format_exc()}
        finally:
            STATE["training"] = False

    threading.Thread(target=worker, daemon=True).start()
    return ok({"msg": "Обучение запущено"})


# ── /api/progress — прогресс обучения ────────────────────────────────────
@app.route("/api/progress", methods=["GET"])
def progress():
    return ok({"training": STATE["training"], **STATE["progress"]})


# ── /api/results — метрики всех моделей ──────────────────────────────────
@app.route("/api/results", methods=["GET"])
def results():
    if not STATE["results"]:
        return ok({"models": [], "feature_names": []})

    models_out = []
    for name, res in STATE["results"].items():
        models_out.append({
            "name":  name,
            "train": res["train"],
            "val":   res["val"],
            "test":  res["test"],
        })

    feat_names = STATE["data"]["feature_names"] if STATE["data"] else []
    importances_out = {}
    for name, res in STATE["results"].items():
        imp = res.get("importances")
        if imp and feat_names:
            pairs = sorted(zip(feat_names, imp), key=lambda x: x[1], reverse=True)[:20]
            importances_out[name] = [{"feature": f, "value": round(v, 5)} for f, v in pairs]

    return ok({"models": models_out, "importances": importances_out,
               "feature_names": feat_names,
               "dataset_sizes": STATE["data"]["sizes"] if STATE["data"] else {}})


# ── /api/predict — предсказание на тестовой выборке ──────────────────────
@app.route("/api/predict", methods=["GET"])
def predict():
    if not STATE["results"] or STATE["data"] is None:
        return err("Нет обученных моделей")

    data  = STATE["data"]
    last  = int(request.args.get("last", 150))
    X_te  = data["X_test"]
    y_te  = data["y_test"]
    X_df  = data["X_test_df"]

    # Берём последние N точек
    if last < len(y_te):
        X_te = X_te[-last:]
        y_te = y_te[-last:]
        X_df = X_df.iloc[-last:]

    out = {}
    for name, res in STATE["results"].items():
        model  = res["_model"]
        preds  = model.predict(X_te).tolist()
        probas = model.predict_proba(X_te)[:, 1].tolist()
        out[name] = {
            "predictions": [int(p) for p in preds],
            "probabilities": [round(p, 4) for p in probas],
        }

    # Цена на тест-периоде
    asset = 1 if "a1_ret1" in (STATE["data"]["feature_names"][0] if STATE["data"]["feature_names"] else "") else 1
    df_price = STATE["df1"] if asset == 1 else STATE["df2"]
    n_total = len(df_price)
    n_tr    = data["sizes"]["train"] + data["sizes"]["val"]
    price_slice = df_price.iloc[n_tr:n_tr + len(data["y_test"])].tail(last)

    price_points = []
    for i, (idx, row) in enumerate(price_slice.iterrows()):
        price_points.append({
            "i": i,
            "t": idx.isoformat() if hasattr(idx, "isoformat") else str(i),
            "close": round(float(row["close"]), 2),
            "actual": int(y_te[i]),
        })

    return ok({"models": out, "price": price_points})


# ── /api/status — статус системы ─────────────────────────────────────────
@app.route("/api/status", methods=["GET"])
def status():
    return ok({
        "data_loaded": STATE["df1"] is not None,
        "rows": len(STATE["df1"]) if STATE["df1"] is not None else 0,
        "models_trained": len(STATE["results"]),
        "sym1": STATE["sym1"], "sym2": STATE["sym2"],
        "available_models": list(get_models().keys()),
    })


# ── /api/backtest — симуляция торговой стратегии ─────────────────────────
@app.route("/api/backtest", methods=["GET"])
def backtest():
    if not STATE["results"] or STATE["data"] is None:
        return err("Нет обученных моделей")

    import math
    data    = STATE["data"]
    X_te    = data["X_test"]
    y_te    = data["y_test"]
    n_tr    = data["sizes"]["train"] + data["sizes"]["val"]
    df_price = STATE["df1"]
    price_slice = df_price.iloc[n_tr : n_tr + len(y_te)]["close"].values

    out = {}
    for name, res in STATE["results"].items():
        model  = res["_model"]
        preds  = model.predict(X_te)
        n      = min(len(preds), len(price_slice))
        preds  = preds[:n]
        prices = price_slice[:n]

        capital   = 10_000.0
        equity    = [capital]
        position  = 0        # 0=flat, 1=long
        entry_px  = 0.0
        trades    = []

        for i in range(1, n):
            sig = int(preds[i - 1])
            px  = float(prices[i])

            if sig == 1 and position == 0:
                position = 1
                entry_px = px
            elif sig == 0 and position == 1:
                ret = (px - entry_px) / (entry_px + 1e-9)
                capital *= (1.0 + ret)
                trades.append(ret)
                position = 0

            equity.append(round(capital, 2))

        # Закрыть открытую позицию по последней цене
        if position == 1:
            ret = (float(prices[-1]) - entry_px) / (entry_px + 1e-9)
            capital *= (1.0 + ret)
            trades.append(ret)
            equity[-1] = round(capital, 2)

        # Метрики
        total_return = (capital - 10_000.0) / 10_000.0 * 100.0

        # Максимальная просадка
        peak   = equity[0]
        max_dd = 0.0
        for e in equity:
            if e > peak:
                peak = e
            dd = (peak - e) / (peak + 1e-9)
            if dd > max_dd:
                max_dd = dd

        # Коэффициент Шарпа (аннуализованный, риск-free=0)
        rets = [equity[i] / equity[i - 1] - 1 for i in range(1, len(equity))]
        if len(rets) > 1:
            mean_r = sum(rets) / len(rets)
            std_r  = (sum((r - mean_r) ** 2 for r in rets) / len(rets)) ** 0.5
            sharpe = (mean_r / (std_r + 1e-9)) * math.sqrt(252 * 24)  # часовые свечи
        else:
            sharpe = 0.0

        win_rate = (sum(1 for t in trades if t > 0) / len(trades) * 100) if trades else 0.0

        out[name] = {
            "equity":       equity[::max(1, len(equity)//300)],  # прореживаем для фронта
            "total_return": round(total_return, 2),
            "max_drawdown": round(max_dd * 100, 2),
            "sharpe":       round(sharpe, 3),
            "win_rate":     round(win_rate, 1),
            "n_trades":     len(trades),
        }

    return ok(out)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(">>> Backend zapushchen na http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
