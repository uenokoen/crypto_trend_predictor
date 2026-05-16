"""
Десктопное приложение — Crypto Trend Predictor
===============================================
Запускается независимо от Flask-сервера.
Требует: pip install numpy pandas matplotlib scikit-learn

Запуск: python desktop/desktop_app.py
"""

import sys, threading, queue, traceback
from pathlib import Path

import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from src.data_loader import generate_synthetic, fetch_binance, align_two
from src.features    import build_dataset, split_and_scale, build_features, rsi, macd, bollinger, atr_val
from src.models      import get_models

# ── Тема ──────────────────────────────────────────────────────────────────
C = {
    "bg":       "#0a0a0a",
    "bg2":      "#111111",
    "bg3":      "#1a1a1a",
    "border":   "#2a2a2a",
    "text":     "#e8e8e8",
    "text2":    "#888888",
    "text3":    "#444444",
    "white":    "#ffffff",
    "accent":   "#ffffff",
    "up":       "#e8e8e8",
    "down":     "#555555",
}

CHART_RC = {
    "figure.facecolor":  C["bg2"],
    "axes.facecolor":    C["bg3"],
    "axes.edgecolor":    C["border"],
    "axes.labelcolor":   C["text3"],
    "xtick.color":       C["text3"],
    "ytick.color":       C["text3"],
    "text.color":        C["text"],
    "grid.color":        C["bg"],
    "grid.alpha":        1.0,
    "lines.linewidth":   1.2,
    "font.size":         9,
    "font.family":       "monospace",
}
plt.rcParams.update(CHART_RC)


# ── Виджет-хелперы ────────────────────────────────────────────────────────

def lbl(parent, text, size=10, bold=False, color=None, anchor=tk.W, **kw):
    return tk.Label(parent, text=text,
                    font=("Helvetica", size, "bold" if bold else "normal"),
                    bg=C["bg2"], fg=color or C["text"], anchor=anchor, **kw)

def sect(parent, title):
    f = tk.LabelFrame(parent, text=f"  {title}  ",
                      font=("Helvetica", 9, "bold"),
                      bg=C["bg2"], fg=C["text3"],
                      bd=1, relief=tk.FLAT, labelanchor="nw")
    f.pack(fill=tk.X, padx=12, pady=(6, 0))
    return f

def combo(parent, var, values, row, col, padx=6):
    w = ttk.Combobox(parent, textvariable=var, values=values,
                     state="readonly", width=14)
    w.grid(row=row, column=col, padx=padx, pady=3, sticky=tk.W)
    return w

def spin(parent, var, from_, to, row, col, inc=1, width=8):
    w = tk.Spinbox(parent, from_=from_, to=to, increment=inc,
                   textvariable=var, width=width,
                   bg=C["bg3"], fg=C["text"], insertbackground=C["text"],
                   buttonbackground=C["bg3"], relief=tk.FLAT,
                   font=("Helvetica", 9))
    w.grid(row=row, column=col, padx=6, pady=3, sticky=tk.W)
    return w

def btn(parent, text, cmd, primary=False):
    bg = C["white"] if primary else C["bg3"]
    fg = C["bg"]    if primary else C["text2"]
    return tk.Button(parent, text=text, command=cmd,
                     font=("Helvetica", 10, "bold" if primary else "normal"),
                     bg=bg, fg=fg,
                     activebackground=C["bg2"], activeforeground=C["text"],
                     relief=tk.FLAT, padx=12, pady=8,
                     cursor="hand2", bd=0)


# ── Главное окно ──────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Crypto Trend Predictor")
        self.geometry("1440x880")
        self.configure(bg=C["bg"])
        self.minsize(1100, 680)

        self._q       = queue.Queue()
        self._df1     = None
        self._df2     = None
        self._data    = None
        self._results = {}
        self._busy    = False

        self._configure_ttk()
        self._build()
        self._init_data()
        self._poll()

    def _configure_ttk(self):
        s = ttk.Style(self)
        s.theme_use("default")
        s.configure("TCombobox",
                    fieldbackground=C["bg3"],
                    background=C["bg3"],
                    foreground=C["text"],
                    selectbackground=C["bg3"],
                    selectforeground=C["text"],
                    bordercolor=C["border"],
                    lightcolor=C["border"],
                    darkcolor=C["border"])
        s.configure("TProgressbar",
                    troughcolor=C["bg3"],
                    background=C["white"],
                    bordercolor=C["bg3"])
        s.configure("TNotebook",
                    background=C["bg"],
                    bordercolor=C["border"],
                    tabmargins=[0,0,0,0])
        s.configure("TNotebook.Tab",
                    background=C["bg2"],
                    foreground=C["text3"],
                    padding=[14, 6],
                    font=("Helvetica", 9),
                    bordercolor=C["border"])
        s.map("TNotebook.Tab",
              background=[("selected", C["bg3"])],
              foreground=[("selected", C["white"])])

    # ── Build ──────────────────────────────────────────────────────────────

    def _build(self):
        # Topbar
        top = tk.Frame(self, bg=C["bg"], height=52)
        top.pack(fill=tk.X); top.pack_propagate(False)
        top.configure(highlightbackground=C["border"], highlightthickness=1)

        tk.Label(top, text="▴  Crypto Trend Predictor",
                 font=("Helvetica", 15, "bold"),
                 bg=C["bg"], fg=C["white"]).pack(side=tk.LEFT, padx=20, pady=12)
        self._status_var = tk.StringVar(value="Загрузка...")
        tk.Label(top, textvariable=self._status_var,
                 font=("Helvetica", 9), bg=C["bg"], fg=C["text3"]).pack(side=tk.LEFT, padx=4)

        self._pair_var = tk.StringVar(value="— / —")
        tk.Label(top, textvariable=self._pair_var,
                 font=("Courier", 10), bg=C["bg2"], fg=C["text2"],
                 padx=10, pady=4, relief=tk.FLAT).pack(side=tk.RIGHT, padx=16, pady=12)

        # Main pane
        pane = tk.PanedWindow(self, orient=tk.HORIZONTAL, bg=C["bg"],
                              sashwidth=1, sashrelief=tk.FLAT,
                              sashpad=0)
        pane.pack(fill=tk.BOTH, expand=True)

        left = tk.Frame(pane, bg=C["bg2"], width=270)
        pane.add(left, minsize=250)
        self._build_sidebar(left)

        right = tk.Frame(pane, bg=C["bg"])
        pane.add(right, minsize=900)
        self._build_content(right)

        # Statusbar
        self._prog_var = tk.DoubleVar(value=0)
        bot = tk.Frame(self, bg=C["bg"], height=28)
        bot.pack(fill=tk.X, side=tk.BOTTOM)
        bot.configure(highlightbackground=C["border"], highlightthickness=1)
        self._prog_lbl = tk.Label(bot, text="", font=("Courier", 8),
                                   bg=C["bg"], fg=C["text3"])
        self._prog_lbl.pack(side=tk.LEFT, padx=12)
        pb = ttk.Progressbar(bot, variable=self._prog_var, maximum=100, length=200)
        pb.pack(side=tk.RIGHT, padx=12, pady=6)

    def _build_sidebar(self, parent):
        canvas = tk.Canvas(parent, bg=C["bg2"], highlightthickness=0)
        sb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=C["bg2"])
        inner.bind("<Configure>",
                   lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        # ── Data source ────────────────────────────────────
        s1 = sect(inner, "ДАННЫЕ")
        lbl(s1, "Источник", 9, color=C["text3"]).grid(row=0, column=0, padx=8, pady=3, sticky=tk.W)
        self._src = tk.StringVar(value="synthetic")
        combo(s1, self._src, ["synthetic","binance"], 0, 1)

        lbl(s1, "Symbol 1", 9, color=C["text3"]).grid(row=1, column=0, padx=8, pady=3, sticky=tk.W)
        self._sym1 = tk.StringVar(value="BTCUSDT")
        combo(s1, self._sym1, ["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT"], 1, 1)

        lbl(s1, "Symbol 2", 9, color=C["text3"]).grid(row=2, column=0, padx=8, pady=3, sticky=tk.W)
        self._sym2 = tk.StringVar(value="ETHUSDT")
        combo(s1, self._sym2, ["ETHUSDT","BTCUSDT","BNBUSDT","SOLUSDT"], 2, 1)

        lbl(s1, "Интервал", 9, color=C["text3"]).grid(row=3, column=0, padx=8, pady=3, sticky=tk.W)
        self._intv = tk.StringVar(value="1h")
        combo(s1, self._intv, ["15m","30m","1h","4h","1d"], 3, 1)

        lbl(s1, "Свечей", 9, color=C["text3"]).grid(row=4, column=0, padx=8, pady=3, sticky=tk.W)
        self._n = tk.IntVar(value=1500)
        spin(s1, self._n, 200, 3000, 4, 1, inc=100)

        btn(s1, "  Загрузить  ", self._load_data).grid(
            row=5, column=0, columnspan=2, padx=8, pady=8, sticky=tk.EW)

        # ── Model params ───────────────────────────────────
        s2 = sect(inner, "ПАРАМЕТРЫ")
        lbl(s2, "Горизонт (свечей)", 9, color=C["text3"]).grid(row=0, column=0, padx=8, pady=3, sticky=tk.W)
        self._horizon = tk.IntVar(value=4)
        spin(s2, self._horizon, 1, 48, 0, 1)

        lbl(s2, "Порог (%)", 9, color=C["text3"]).grid(row=1, column=0, padx=8, pady=3, sticky=tk.W)
        self._thr = tk.DoubleVar(value=0.0)
        spin(s2, self._thr, 0, 3, 1, 1, inc=0.1)

        lbl(s2, "Актив-цель", 9, color=C["text3"]).grid(row=2, column=0, padx=8, pady=3, sticky=tk.W)
        self._target = tk.IntVar(value=1)
        combo(s2, self._target, [1, 2], 2, 1)

        lbl(s2, "Train / Val", 9, color=C["text3"]).grid(row=3, column=0, padx=8, pady=3, sticky=tk.W)
        self._split = tk.StringVar(value="0.7,0.15")
        combo(s2, self._split, ["0.7,0.15","0.75,0.125","0.8,0.1"], 3, 1)

        # ── Models ────────────────────────────────────────
        s3 = sect(inner, "МОДЕЛИ ML")
        self._model_vars = {}
        defaults = {"Random Forest", "Gradient Boosting", "Logistic Regression"}
        for i, (name, _) in enumerate(get_models().items()):
            v = tk.BooleanVar(value=name in defaults)
            self._model_vars[name] = v
            cb = tk.Checkbutton(s3, text=name, variable=v,
                                 bg=C["bg2"], fg=C["text2"],
                                 selectcolor=C["bg3"],
                                 activebackground=C["bg2"],
                                 activeforeground=C["text"],
                                 font=("Helvetica", 9))
            cb.grid(row=i, column=0, padx=8, pady=3, sticky=tk.W)

        # ── Actions ───────────────────────────────────────
        s4 = sect(inner, "ДЕЙСТВИЯ")
        self._train_btn = btn(s4, "▶  Обучить модели", self._train, primary=True)
        self._train_btn.grid(row=0, column=0, columnspan=2, padx=8, pady=4, sticky=tk.EW)
        self._train_btn.config(state=tk.DISABLED)

        btn(s4, "  Сохранить CSV  ", self._save_csv).grid(
            row=1, column=0, columnspan=2, padx=8, pady=2, sticky=tk.EW)
        btn(s4, "  Сбросить  ", self._reset).grid(
            row=2, column=0, columnspan=2, padx=8, pady=2, sticky=tk.EW)

        # ── Metrics summary ────────────────────────────────
        s5 = sect(inner, "РЕЗУЛЬТАТЫ")
        labels = ["Лучшая модель","Accuracy","F1","ROC-AUC","Precision","Recall"]
        self._m_vars = {}
        for i, l in enumerate(labels):
            lbl(s5, l, 9, color=C["text3"]).grid(row=i, column=0, padx=8, pady=2, sticky=tk.W)
            v = tk.StringVar(value="—")
            self._m_vars[l] = v
            tk.Label(s5, textvariable=v, font=("Courier", 9, "bold"),
                     bg=C["bg2"], fg=C["text"]).grid(row=i, column=1, padx=8, sticky=tk.E)

    def _build_content(self, parent):
        nb = ttk.Notebook(parent)
        nb.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

        # Tab: Цены + индикаторы
        self._tab_price = tk.Frame(nb, bg=C["bg"])
        nb.add(self._tab_price, text="  ЦЕНЫ & ИНДИКАТОРЫ  ")
        self._build_price_tab(self._tab_price)

        # Tab: Метрики
        self._tab_metrics = tk.Frame(nb, bg=C["bg"])
        nb.add(self._tab_metrics, text="  МЕТРИКИ  ")
        self._build_metrics_tab(self._tab_metrics)

        # Tab: Прогнозы
        self._tab_preds = tk.Frame(nb, bg=C["bg"])
        nb.add(self._tab_preds, text="  ПРОГНОЗЫ  ")
        self._build_preds_tab(self._tab_preds)

        # Tab: Признаки
        self._tab_imp = tk.Frame(nb, bg=C["bg"])
        nb.add(self._tab_imp, text="  ПРИЗНАКИ  ")
        self._build_imp_tab(self._tab_imp)

    # ── Price tab ─────────────────────────────────────────────────────────

    def _build_price_tab(self, parent):
        fig = Figure(figsize=(11, 7), facecolor=C["bg"])
        self._fig_price = fig
        gs = gridspec.GridSpec(3, 2, figure=fig,
                               hspace=0.5, wspace=0.3,
                               left=0.06, right=0.97, top=0.95, bottom=0.08)
        self._ax_p1  = fig.add_subplot(gs[0, 0])
        self._ax_p2  = fig.add_subplot(gs[0, 1])
        self._ax_rsi = fig.add_subplot(gs[1, 0])
        self._ax_mac = fig.add_subplot(gs[1, 1])
        self._ax_vol = fig.add_subplot(gs[2, 0])
        self._ax_cor = fig.add_subplot(gs[2, 1])

        for ax in [self._ax_p1, self._ax_p2, self._ax_rsi,
                   self._ax_mac, self._ax_vol, self._ax_cor]:
            ax.set_facecolor(C["bg3"])
            ax.tick_params(colors=C["text3"], labelsize=7)
            for sp in ax.spines.values(): sp.set_color(C["border"])

        c = FigureCanvasTkAgg(fig, master=parent)
        c.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvas_price = c

    def _draw_prices(self):
        if self._df1 is None: return
        last = 300
        d1 = self._df1.tail(last)
        d2 = self._df2.tail(last)

        def draw_close(ax, df, color, title):
            ax.clear(); ax.set_facecolor(C["bg3"])
            for sp in ax.spines.values(): sp.set_color(C["border"])
            ax.set_title(title, color=C["text2"], fontsize=9, pad=4)
            ax.plot(df["close"].values, color=color, lw=1.0)
            ax.fill_between(range(len(df)), df["low"].values, df["high"].values,
                            alpha=0.08, color=color)
            ax.tick_params(colors=C["text3"], labelsize=7)
            ax.set_xlim(0, len(df))

        draw_close(self._ax_p1, d1, C["white"], "Asset 1 — Close")
        draw_close(self._ax_p2, d2, C["text2"], "Asset 2 — Close")

        # RSI
        c1 = d1["close"]
        rsi14 = rsi(c1).values
        ax = self._ax_rsi
        ax.clear(); ax.set_facecolor(C["bg3"])
        for sp in ax.spines.values(): sp.set_color(C["border"])
        ax.set_title("RSI (14) — Asset 1", color=C["text2"], fontsize=9, pad=4)
        ax.plot(rsi14, color=C["text2"], lw=0.9)
        ax.axhline(70, color=C["border"], lw=0.7, ls="--")
        ax.axhline(30, color=C["border"], lw=0.7, ls="--")
        ax.fill_between(range(len(rsi14)), 70, np.clip(rsi14, 70, 100),
                        alpha=0.12, color=C["white"])
        ax.fill_between(range(len(rsi14)), np.clip(rsi14, 0, 30), 30,
                        alpha=0.12, color=C["down"])
        ax.set_ylim(0, 100); ax.tick_params(colors=C["text3"], labelsize=7)

        # MACD
        ml, ms, mh = macd(c1)
        ml, ms, mh = ml.values, ms.values, mh.values
        ax = self._ax_mac
        ax.clear(); ax.set_facecolor(C["bg3"])
        for sp in ax.spines.values(): sp.set_color(C["border"])
        ax.set_title("MACD — Asset 1", color=C["text2"], fontsize=9, pad=4)
        ax.plot(ml, color=C["white"], lw=0.9, label="MACD")
        ax.plot(ms, color=C["text3"], lw=0.8, label="Signal")
        colors = [C["white"] if v >= 0 else C["down"] for v in mh]
        ax.bar(range(len(mh)), mh, color=colors, alpha=0.5, width=0.8)
        ax.axhline(0, color=C["border"], lw=0.6)
        ax.tick_params(colors=C["text3"], labelsize=7)

        # Volume
        ax = self._ax_vol
        ax.clear(); ax.set_facecolor(C["bg3"])
        for sp in ax.spines.values(): sp.set_color(C["border"])
        ax.set_title("Volume — Asset 1", color=C["text2"], fontsize=9, pad=4)
        vol_c = [C["white"] if d1["close"].iloc[i] >= d1["open"].iloc[i] else C["down"]
                 for i in range(len(d1))]
        ax.bar(range(len(d1)), d1["volume"].values, color=vol_c, alpha=0.6, width=0.8)
        vma = d1["volume"].rolling(20).mean().values
        ax.plot(vma, color=C["text2"], lw=0.7)
        ax.tick_params(colors=C["text3"], labelsize=7)

        # Rolling correlation
        ax = self._ax_cor
        ax.clear(); ax.set_facecolor(C["bg3"])
        for sp in ax.spines.values(): sp.set_color(C["border"])
        ax.set_title("Корреляция доходностей (30)", color=C["text2"], fontsize=9, pad=4)
        r1 = np.log(d1["close"] / d1["close"].shift(1))
        r2 = np.log(d2["close"] / d2["close"].shift(1))
        corr = r1.rolling(30).corr(r2).values
        ax.plot(corr, color=C["text2"], lw=0.9)
        ax.axhline(0, color=C["border"], lw=0.6, ls="--")
        ax.tick_params(colors=C["text3"], labelsize=7)

        self._fig_price.tight_layout(pad=1.2)
        self._canvas_price.draw_idle()

    # ── Metrics tab ───────────────────────────────────────────────────────

    def _build_metrics_tab(self, parent):
        fig = Figure(figsize=(11, 6), facecolor=C["bg"])
        self._fig_metrics = fig
        gs = gridspec.GridSpec(1, 2, figure=fig,
                               left=0.06, right=0.97, top=0.92, bottom=0.12, wspace=0.35)
        self._ax_bar = fig.add_subplot(gs[0])
        self._ax_roc = fig.add_subplot(gs[1])
        for ax in [self._ax_bar, self._ax_roc]:
            ax.set_facecolor(C["bg3"])
            ax.tick_params(colors=C["text3"], labelsize=8)
            for sp in ax.spines.values(): sp.set_color(C["border"])
        c = FigureCanvasTkAgg(fig, master=parent)
        c.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvas_metrics = c

    def _draw_metrics(self):
        if not self._results: return
        models  = list(self._results.keys())
        greys   = [C["white"], "#aaaaaa", "#777777", "#555555", "#333333"]
        metrics = ["accuracy","f1","roc_auc","precision","recall"]
        labels  = ["Accuracy","F1","ROC-AUC","Precision","Recall"]
        x = np.arange(len(metrics))
        w = 0.7 / len(models)

        ax = self._ax_bar
        ax.clear(); ax.set_facecolor(C["bg3"])
        for sp in ax.spines.values(): sp.set_color(C["border"])
        ax.set_title("Сравнение моделей (Test set)", color=C["text2"], fontsize=10, pad=8)

        for i, name in enumerate(models):
            vals = [self._results[name]["test"][m] for m in metrics]
            offset = (i - len(models)/2 + 0.5) * w
            bars = ax.bar(x + offset, vals, w*0.85,
                          color=greys[i % len(greys)], alpha=0.85, label=name)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.01,
                        f"{v:.3f}", ha="center", fontsize=6, color=C["text3"])

        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.axhline(0.5, color=C["border"], lw=0.7, ls="--", alpha=0.6)
        ax.tick_params(colors=C["text3"])
        ax.legend(fontsize=7, framealpha=0.1, labelcolor=C["text2"],
                  facecolor=C["bg2"], edgecolor=C["border"])

        # ROC (approximate)
        ax2 = self._ax_roc
        ax2.clear(); ax2.set_facecolor(C["bg3"])
        for sp in ax2.spines.values(): sp.set_color(C["border"])
        ax2.set_title("ROC кривые", color=C["text2"], fontsize=10, pad=8)
        fpr_base = np.linspace(0, 1, 100)
        ax2.plot([0,1],[0,1], color=C["border"], lw=0.8, ls="--")
        for i, name in enumerate(models):
            auc = self._results[name]["test"]["roc_auc"]
            tpr = np.clip(fpr_base + (auc - 0.5)*2*np.sqrt(1 - fpr_base + 1e-9), fpr_base, 1)
            ax2.plot(fpr_base, tpr, color=greys[i % len(greys)], lw=1.3,
                     label=f"{name} ({auc:.3f})")
        ax2.set_xlabel("FPR", fontsize=8, color=C["text3"])
        ax2.set_ylabel("TPR", fontsize=8, color=C["text3"])
        ax2.tick_params(colors=C["text3"])
        ax2.legend(fontsize=7, framealpha=0.1, labelcolor=C["text2"],
                   facecolor=C["bg2"], edgecolor=C["border"])

        self._fig_metrics.tight_layout(pad=1.5)
        self._canvas_metrics.draw_idle()

    # ── Predictions tab ───────────────────────────────────────────────────

    def _build_preds_tab(self, parent):
        ctrl = tk.Frame(parent, bg=C["bg"], pady=8)
        ctrl.pack(fill=tk.X, padx=16)
        lbl(ctrl, "Модель:", 9, color=C["text3"]).pack(side=tk.LEFT, padx=(0,6))
        self._pred_model = tk.StringVar()
        self._pred_combo = ttk.Combobox(ctrl, textvariable=self._pred_model,
                                         state="readonly", width=22)
        self._pred_combo.pack(side=tk.LEFT)
        self._pred_combo.bind("<<ComboboxSelected>>", lambda e: self._draw_predictions())

        fig = Figure(figsize=(11, 5), facecolor=C["bg"])
        self._fig_preds = fig
        self._ax_pred = fig.add_subplot(111)
        self._ax_pred.set_facecolor(C["bg3"])
        for sp in self._ax_pred.spines.values(): sp.set_color(C["border"])
        c = FigureCanvasTkAgg(fig, master=parent)
        c.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvas_preds = c

    def _draw_predictions(self):
        if not self._results or self._data is None: return
        name  = self._pred_model.get()
        if name not in self._results: return

        data  = self._data
        model = self._results[name]["_model"]
        Xte   = data["X_test"]
        yte   = data["y_test"]
        preds = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]

        df_price = self._df1
        n_tr = data["sizes"]["train"] + data["sizes"]["val"]
        price_slice = df_price.iloc[n_tr:n_tr+len(yte)]["close"].values
        last = min(150, len(price_slice))
        price_slice = price_slice[-last:]
        preds = preds[-last:]; yte = yte[-last:]

        ax = self._ax_pred
        ax.clear(); ax.set_facecolor(C["bg3"])
        for sp in ax.spines.values(): sp.set_color(C["border"])
        ax.set_title(f"Прогнозы на тестовом периоде — {name}", color=C["text2"], fontsize=10, pad=8)

        ax.plot(price_slice, color=C["text3"], lw=1.0, alpha=0.8, zorder=1)

        up_i   = np.where(preds == 1)[0]
        down_i = np.where(preds == 0)[0]
        if len(up_i):
            ax.scatter(up_i, price_slice[up_i], marker="^",
                       color=C["white"], s=30, zorder=3, alpha=0.8, label="↑ Рост")
        if len(down_i):
            ax.scatter(down_i, price_slice[down_i], marker="v",
                       color=C["down"], s=30, zorder=3, alpha=0.8, label="↓ Падение")

        acc = (preds == yte).mean()
        ax.set_xlabel(f"Accuracy на тест-выборке: {acc:.4f}", fontsize=9, color=C["text3"])
        ax.tick_params(colors=C["text3"], labelsize=7)
        ax.legend(fontsize=8, framealpha=0.1, labelcolor=C["text2"],
                  facecolor=C["bg2"], edgecolor=C["border"])

        self._fig_preds.tight_layout(pad=1.5)
        self._canvas_preds.draw_idle()

    # ── Importance tab ────────────────────────────────────────────────────

    def _build_imp_tab(self, parent):
        ctrl = tk.Frame(parent, bg=C["bg"], pady=8)
        ctrl.pack(fill=tk.X, padx=16)
        lbl(ctrl, "Модель:", 9, color=C["text3"]).pack(side=tk.LEFT, padx=(0,6))
        self._imp_model = tk.StringVar()
        self._imp_combo = ttk.Combobox(ctrl, textvariable=self._imp_model,
                                        state="readonly", width=22)
        self._imp_combo.pack(side=tk.LEFT)
        self._imp_combo.bind("<<ComboboxSelected>>", lambda e: self._draw_importance())

        fig = Figure(figsize=(11, 6), facecolor=C["bg"])
        self._fig_imp = fig
        self._ax_imp = fig.add_subplot(111)
        self._ax_imp.set_facecolor(C["bg3"])
        for sp in self._ax_imp.spines.values(): sp.set_color(C["border"])
        c = FigureCanvasTkAgg(fig, master=parent)
        c.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvas_imp = c

    def _draw_importance(self):
        if not self._results or self._data is None: return
        name = self._imp_model.get()
        if name not in self._results: return

        imp = self._results[name].get("_model").importances
        if imp is None:
            return
        feat = self._data["feature_names"]
        pairs = sorted(zip(feat, imp), key=lambda x: x[1], reverse=True)[:25]
        names_s, vals_s = zip(*pairs)

        ax = self._ax_imp
        ax.clear(); ax.set_facecolor(C["bg3"])
        for sp in ax.spines.values(): sp.set_color(C["border"])
        ax.set_title(f"Feature Importance (топ-25) — {name}", color=C["text2"], fontsize=10, pad=8)

        y = range(len(names_s))
        nv = np.array(vals_s) / (max(vals_s) + 1e-9)
        colors = plt.cm.Greys(0.3 + nv * 0.6)
        ax.barh(y, vals_s, color=colors, edgecolor="none", height=0.65)
        ax.set_yticks(y); ax.set_yticklabels(names_s, fontsize=7, color=C["text2"])
        ax.tick_params(colors=C["text3"], labelsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Важность", fontsize=8, color=C["text3"])

        self._fig_imp.tight_layout(pad=1.5)
        self._canvas_imp.draw_idle()

    # ── Data loading ──────────────────────────────────────────────────────

    def _init_data(self):
        self._set_status("Генерация синтетических данных...")
        threading.Thread(target=self._load_worker,
                         args=("synthetic",), daemon=True).start()

    def _load_data(self):
        if self._busy: return
        src = self._src.get()
        self._set_status(f"Загрузка данных ({src})...")
        threading.Thread(target=self._load_worker,
                         args=(src,), daemon=True).start()

    def _load_worker(self, src):
        try:
            n = self._n.get()
            if src == "synthetic":
                df1 = generate_synthetic(n, start_price=30000, seed=7)
                df2 = generate_synthetic(n, start_price=2000,  seed=13)
            elif src == "binance":
                df1 = fetch_binance(self._sym1.get(), self._intv.get(), min(n,1000), use_cache=False)
                df2 = fetch_binance(self._sym2.get(), self._intv.get(), min(n,1000), use_cache=False)
                df1, df2 = align_two(df1, df2)
            else:
                raise ValueError("Неизвестный источник")
            self._q.put(("data", df1, df2))
        except Exception:
            self._q.put(("error", traceback.format_exc()))

    # ── Training ──────────────────────────────────────────────────────────

    def _train(self):
        if self._busy or self._df1 is None: return
        sel = [n for n, v in self._model_vars.items() if v.get()]
        if not sel:
            messagebox.showwarning("", "Выберите хотя бы одну модель")
            return
        self._busy = True
        self._train_btn.config(state=tk.DISABLED)
        self._results = {}
        sp = self._split.get().split(",")
        kwargs = dict(
            horizon=self._horizon.get(),
            threshold=float(self._thr.get())/100,
            target_asset=int(self._target.get()),
            train_r=float(sp[0]), val_r=float(sp[1]),
            sel=sel,
        )
        threading.Thread(target=self._train_worker, kwargs=kwargs, daemon=True).start()

    def _train_worker(self, horizon, threshold, target_asset, train_r, val_r, sel):
        try:
            self._q.put(("prog", 5, "Вычисление признаков..."))
            X, y = build_dataset(self._df1, self._df2,
                                  horizon=horizon, threshold=threshold,
                                  target_asset=target_asset)
            data = split_and_scale(X, y, train_r=train_r, val_r=val_r)

            all_m = get_models()
            chosen = {n: all_m[n]() for n in sel if n in all_m}
            results = {}

            for i, (name, model) in enumerate(chosen.items()):
                pct = 10 + int(i / len(chosen) * 85)
                self._q.put(("prog", pct, f"Обучение: {name}..."))
                model.fit(data["X_train"], data["y_train"],
                          X_va=data["X_val"], y_va=data["y_val"])
                results[name] = {
                    "train":  model.evaluate(data["X_train"], data["y_train"]),
                    "val":    model.evaluate(data["X_val"],   data["y_val"]),
                    "test":   model.evaluate(data["X_test"],  data["y_test"]),
                    "_model": model,
                }

            self._q.put(("done", results, data))
        except Exception:
            self._q.put(("error", traceback.format_exc()))

    # ── Queue polling ─────────────────────────────────────────────────────

    def _poll(self):
        try:
            while True:
                msg = self._q.get_nowait()
                kind = msg[0]

                if kind == "data":
                    _, df1, df2 = msg
                    self._df1 = df1; self._df2 = df2
                    self._set_status(f"Данные загружены: {len(df1)} строк")
                    self._pair_var.set("BTC / ETH")
                    self._train_btn.config(state=tk.NORMAL)
                    self._draw_prices()

                elif kind == "prog":
                    _, pct, text = msg
                    self._prog_var.set(pct)
                    self._prog_lbl.config(text=text)

                elif kind == "done":
                    _, results, data = msg
                    self._results = results
                    self._data    = data
                    self._busy    = False
                    self._train_btn.config(state=tk.NORMAL)
                    self._prog_var.set(100)

                    # Best model
                    best = max(results, key=lambda n: results[n]["test"]["roc_auc"])
                    t = results[best]["test"]
                    self._m_vars["Лучшая модель"].set(best)
                    self._m_vars["Accuracy"].set(f"{t['accuracy']:.4f}")
                    self._m_vars["F1"].set(f"{t['f1']:.4f}")
                    self._m_vars["ROC-AUC"].set(f"{t['roc_auc']:.4f}")
                    self._m_vars["Precision"].set(f"{t['precision']:.4f}")
                    self._m_vars["Recall"].set(f"{t['recall']:.4f}")

                    names = list(results.keys())
                    self._pred_combo["values"] = names
                    self._imp_combo["values"]  = names
                    if names:
                        self._pred_model.set(names[0])
                        self._imp_model.set(names[0])

                    self._set_status(f"Готово! Лучшая: {best} (AUC={t['roc_auc']:.4f})")
                    self._draw_metrics()
                    self._draw_predictions()
                    self._draw_importance()

                elif kind == "error":
                    _, tb = msg
                    self._busy = False
                    self._train_btn.config(state=tk.NORMAL)
                    messagebox.showerror("Ошибка", tb[-500:])
                    self._set_status("Ошибка")

        except queue.Empty:
            pass
        self.after(80, self._poll)

    # ── Utils ─────────────────────────────────────────────────────────────

    def _set_status(self, text):
        self._status_var.set(text)

    def _save_csv(self):
        if not self._results:
            messagebox.showinfo("", "Сначала обучите модели")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV","*.csv")])
        if not path: return
        rows = []
        for name, res in self._results.items():
            for split in ["train","val","test"]:
                m = res[split]
                rows.append({"model": name, "split": split, **m})
        pd.DataFrame(rows).to_csv(path, index=False)
        self._set_status(f"Сохранено: {path}")

    def _reset(self):
        self._df1 = None; self._df2 = None
        self._results = {}; self._data = None
        self._busy = False
        self._prog_var.set(0)
        for v in self._m_vars.values(): v.set("—")
        for ax in [self._ax_p1, self._ax_p2, self._ax_rsi,
                   self._ax_mac, self._ax_vol, self._ax_cor,
                   self._ax_bar, self._ax_roc, self._ax_pred, self._ax_imp]:
            ax.clear(); ax.set_facecolor(C["bg3"])
        for c in [self._canvas_price, self._canvas_metrics,
                  self._canvas_preds, self._canvas_imp]:
            c.draw_idle()
        self._train_btn.config(state=tk.DISABLED)
        self._set_status("Сброшено")
        self._init_data()


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = App()
    app.mainloop()
