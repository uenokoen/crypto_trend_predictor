import numpy as np
import pandas as pd
from pathlib import Path
try:
    import requests
    REQUESTS_OK = True
except ImportError:
    REQUESTS_OK = False

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)
BINANCE = "https://api.binance.com/api/v3"


def generate_synthetic(n=1500, start_price=30000.0, volatility=0.018, trend=0.00003, seed=42):
    rng = np.random.default_rng(seed)
    closes = [start_price]
    for _ in range(n - 1):
        shock = rng.normal(0, volatility * 4) if rng.random() < 0.015 else 0.0
        closes.append(max(closes[-1] * (1 + rng.normal(trend, volatility) + shock), 1.0))
    closes = np.array(closes)
    spread  = np.abs(rng.normal(0, volatility * 0.5, n))
    highs   = closes * (1 + spread)
    lows    = closes * (1 - spread)
    opens   = np.concatenate([[start_price], closes[:-1]])
    volumes = rng.lognormal(10, 1, n) * (1 + 3 * np.abs(closes - opens) / (opens + 1e-9))
    end   = pd.Timestamp.now().floor("h")
    dates = pd.date_range(end=end, periods=n, freq="1h")
    df = pd.DataFrame({"open": opens, "high": highs, "low": lows,
                       "close": closes, "volume": volumes}, index=dates)
    df.index.name = "timestamp"
    return df


def fetch_binance(symbol="BTCUSDT", interval="1h", limit=1000, use_cache=True):
    if not REQUESTS_OK:
        raise ImportError("pip install requests")
    cache = DATA_DIR / f"{symbol}_{interval}.csv"
    if use_cache and cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        df.index.name = "timestamp"
        return df
    cols = ["timestamp","open","high","low","close","volume","ct","qv","nt","tbbv","tbqv","ignore"]
    r = requests.get(f"{BINANCE}/klines", params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=10)
    r.raise_for_status()
    df = pd.DataFrame(r.json(), columns=cols)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    df = df[["open","high","low","close","volume"]]
    df.to_csv(cache)
    return df


def align_two(df1, df2):
    common = df1.index.intersection(df2.index)
    if len(common) < 50:
        n = min(len(df1), len(df2))
        return df1.iloc[-n:].reset_index(drop=True), df2.iloc[-n:].reset_index(drop=True)
    return df1.loc[common].copy(), df2.loc[common].copy()
