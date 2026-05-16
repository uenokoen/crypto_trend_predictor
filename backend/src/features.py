import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler


def _ema(s, n): return s.ewm(span=n, adjust=False).mean()
def _sma(s, n): return s.rolling(n).mean()

def rsi(s, n=14):
    d = s.diff()
    g = d.clip(lower=0).rolling(n).mean()
    l = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + g / (l + 1e-9))

def macd(s, fast=12, slow=26, sig=9):
    m = _ema(s, fast) - _ema(s, slow)
    sg = _ema(m, sig)
    return m, sg, m - sg

def bollinger(s, n=20, k=2.0):
    mid = _sma(s, n); std = s.rolling(n).std()
    up, lo = mid + k*std, mid - k*std
    return up, mid, lo, (s-lo)/(up-lo+1e-9), (up-lo)/(mid+1e-9)

def atr_val(h, l, c, n=14):
    prev = c.shift(1)
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def stoch(h, l, c, k=14, d=3):
    K = 100*(c - l.rolling(k).min())/(h.rolling(k).max() - l.rolling(k).min() + 1e-9)
    return K, K.rolling(d).mean()

def cci(h, l, c, n=20):
    tp = (h+l+c)/3; ma = tp.rolling(n).mean()
    md = tp.rolling(n).apply(lambda x: np.mean(np.abs(x - x.mean())))
    return (tp-ma)/(0.015*md+1e-9)

def williams_r(h, l, c, n=14):
    return -100*(h.rolling(n).max()-c)/(h.rolling(n).max()-l.rolling(n).min()+1e-9)


def build_features(df: pd.DataFrame, prefix="") -> pd.DataFrame:
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    p = prefix
    F = pd.DataFrame(index=df.index)

    for lag in [1, 3, 7, 14]:
        F[f"{p}ret{lag}"] = np.log(c / c.shift(lag))
    F[f"{p}body"]  = (c-o)/(o+1e-9)
    F[f"{p}upper"] = (h - c.clip(lower=o))/(o+1e-9)
    F[f"{p}lower"] = (c.clip(upper=o) - l)/(o+1e-9)

    for w in [5, 10, 20, 50]:
        sm = _sma(c, w); em = _ema(c, w)
        F[f"{p}sma{w}"] = (c-sm)/(sm+1e-9)
        F[f"{p}ema{w}"] = (c-em)/(em+1e-9)
    F[f"{p}smacross"]  = _sma(c,5)  - _sma(c,20)
    F[f"{p}smacross2"] = _sma(c,10) - _sma(c,50)

    for n in [7, 14, 21]:
        F[f"{p}rsi{n}"] = rsi(c, n)
    F[f"{p}rsi14d"] = F[f"{p}rsi14"].diff()

    ml, ms, mh = macd(c)
    F[f"{p}macd"] = ml; F[f"{p}macdsig"] = ms
    F[f"{p}macdhist"] = mh; F[f"{p}macdhistd"] = mh.diff()

    _, _, _, pct, bw = bollinger(c)
    F[f"{p}bbpct"] = pct; F[f"{p}bbbw"] = bw

    F[f"{p}atr"]    = atr_val(h, l, c)
    F[f"{p}atrpct"] = F[f"{p}atr"]/(c+1e-9)

    K, D = stoch(h, l, c)
    F[f"{p}stochk"] = K; F[f"{p}stochd"] = D; F[f"{p}stochkd"] = K-D
    F[f"{p}willr"] = williams_r(h, l, c)
    F[f"{p}cci"]   = cci(h, l, c)

    vma = v.rolling(20).mean()
    F[f"{p}volratio"] = v/(vma+1e-9)
    F[f"{p}obv"]      = (np.sign(c.diff()).fillna(0)*v).cumsum().diff().rolling(10).mean()
    F[f"{p}hvol7"]    = F[f"{p}ret1"].rolling(7).std()
    F[f"{p}hvol14"]   = F[f"{p}ret1"].rolling(14).std()

    if hasattr(df.index, "hour"):
        F[f"{p}hsin"] = np.sin(2*np.pi*df.index.hour/24)
        F[f"{p}hcos"] = np.cos(2*np.pi*df.index.hour/24)
        F[f"{p}dsin"] = np.sin(2*np.pi*df.index.dayofweek/7)
        F[f"{p}dcos"] = np.cos(2*np.pi*df.index.dayofweek/7)
    else:
        for col in [f"{p}hsin",f"{p}hcos",f"{p}dsin",f"{p}dcos"]:
            F[col] = 0.0
    return F


def make_target(df, horizon=4, threshold=0.0):
    fut = df["close"].shift(-horizon)/df["close"] - 1
    if threshold > 0:
        y = pd.Series(np.nan, index=df.index)
        y[fut >  threshold] = 1
        y[fut < -threshold] = 0
    else:
        y = (fut > 0).astype(float)
    y.name = "target"
    return y


def build_dataset(df1, df2, horizon=4, threshold=0.0, target_asset=1):
    d1 = df1.copy().reset_index(drop=True)
    d2 = df2.copy().reset_index(drop=True)
    n = min(len(d1), len(d2))
    d1, d2 = d1.iloc[:n], d2.iloc[:n]

    F1 = build_features(d1, "a1_")
    F2 = build_features(d2, "a2_")
    r1 = np.log(d1["close"]/d1["close"].shift(1))
    r2 = np.log(d2["close"]/d2["close"].shift(1))
    cross = pd.DataFrame({
        "cx_ret":    r1/(r2.replace(0, 1e-9)),
        "cx_corr10": r1.rolling(10).corr(r2),
        "cx_corr30": r1.rolling(30).corr(r2),
        "cx_price":  d1["close"]/(d2["close"]+1e-9),
        "cx_vol":    d1["volume"]/(d2["volume"]+1e-9),
    })

    td = d1 if target_asset == 1 else d2
    y = make_target(td, horizon=horizon, threshold=threshold)
    X = pd.concat([F1, F2, cross], axis=1).replace([np.inf, -np.inf], np.nan)
    mask = X.notna().all(axis=1) & y.notna()
    X = X[mask].dropna()
    y = y[X.index]
    return X, y


def split_and_scale(X, y, train_r=0.70, val_r=0.15):
    n = len(X)
    n_tr = int(n*train_r); n_va = int(n*val_r)
    Xtr, Xva, Xte = X.iloc[:n_tr], X.iloc[n_tr:n_tr+n_va], X.iloc[n_tr+n_va:]
    ytr, yva, yte = y.iloc[:n_tr], y.iloc[n_tr:n_tr+n_va], y.iloc[n_tr+n_va:]
    sc = RobustScaler()
    return {
        "X_train": sc.fit_transform(Xtr), "X_val": sc.transform(Xva), "X_test": sc.transform(Xte),
        "y_train": ytr.values, "y_val": yva.values, "y_test": yte.values,
        "X_train_df": Xtr, "X_val_df": Xva, "X_test_df": Xte,
        "y_train_s": ytr, "y_val_s": yva, "y_test_s": yte,
        "scaler": sc, "feature_names": list(X.columns),
        "sizes": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
    }
