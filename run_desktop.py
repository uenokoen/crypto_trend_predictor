"""
run_desktop.py — запуск десктопного приложения
===============================================
Запуск: python run_desktop.py
Не требует запущенного бэкенда — всё работает локально.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "backend"))

if __name__ == "__main__":
    from desktop.desktop_app import App
    print("Запуск десктопного приложения...")
    app = App()
    app.mainloop()
