"""
run_backend.py — запуск Flask API-сервера
=========================================
Запуск: python run_backend.py
API будет доступен на: http://localhost:5000
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "backend"))

if __name__ == "__main__":
    from backend.app import app
    print("=" * 50)
    print("  Crypto Trend Predictor — Backend API")
    print("  http://localhost:5000")
    print("  Фронтенд: открой frontend/index.html в браузере")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
