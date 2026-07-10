#!/usr/bin/env python3
"""
SMC Multi-Timeframe Feature Engineering Pipeline
================================================================
Loads ETHUSDT & BTCUSDT data from /Users/darrenfan/Desktop/SMC数据/
Computes features per TF, aligns to unified 5min base, saves to predictor/data/
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import warnings

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_DIR = Path("/Users/darrenfan/Desktop/SMC数据")
OUT_DIR = Path("/Users/darrenfan/Desktop/期权/predictor/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = ["ETHUSDT", "BTCUSDT"]
TFs = ["1min", "5min", "15min", "1H", "4H"]
# 有的asset可能缺某些TF（如BTC缺1min）
TF_MAP = {
    "1min": "1min", "5min": "5min", "15min": "15min", "1H": "1H", "4H": "4H"
}
TF_INTERVALS = {"1min": "1min", "5min": "5min", "15min": "15min", "1H": "1h", "4H": "4h"}
FEATURE_REGISTRY = {}  # will be built progressively


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: Data Loading & Cleaning
# ═══════════════════════════════════════════════════════════════════════════════

def load_ohlcv(asset, tf):
    """Load OHLCV data for a given asset and timeframe."""
    filename = f"{asset}_{tf}.csv"
    path = DATA_DIR / filename
    if not path.exists():
        print(f"  ⚠  Missing: {filename}")
        return None

    df = pd.read_csv(path)
    # Normalize column names and line endings
    df.columns = df.columns.str.strip().str.lower()

    # Rename 'vol' -> 'volume' in 15min files
    if "vol" in df.columns and "volume" not in df.columns:
        df = df.rename(columns={"vol": "volume"})

    # Standardize timestamp column
    time_col = None
    for col in ["time", "open_time", "timestamp"]:
        if col in df.columns:
            time_col = col
            break
    if time_col is None:
        raise ValueError(f"No timestamp column found in {filename}. Columns: {df.columns.tolist()}")

    df[time_col] = pd.to_datetime(df[time_col])
    df = df.set_index(time_col).sort_index()

    # Keep only OHLCV + any extra cols (delta, cvd for 5min)
    needed_cols = ["open", "high", "low", "close"]
    extra_cols = [c for c in df.columns if c in ["volume", "delta", "cvd"]]
    cols = [c for c in needed_cols + extra_cols if c in df.columns]
    df = df[cols]

    # Ensure numeric
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Drop duplicates on index
    df = df[~df.index.duplicated(keep="first")]

    print(f"  ✓ {asset} {tf}: {len(df):,} rows, {df.index[0]} → {df.index[-1]}")
    return df


def load_oi(asset):
    """Load Open Interest data."""
    path = DATA_DIR / f"{asset}_OI.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    time_col = [c for c in ["time", "timestamp"] if c in df.columns][0]
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.set_index(time_col).sort_index()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[~df.index.duplicated(keep="first")]
    print(f"  ✓ {asset} OI: {len(df):,} rows, {df.index[0]} → {df.index[-1]}")
    return df


def load_funding(asset):
    """Load funding rate data."""
    path = DATA_DIR / f"{asset}_funding.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    time_col = [c for c in ["time", "timestamp"] if c in df.columns][0]
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.set_index(time_col).sort_index()
    # Keep only funding_rate
    if "funding_rate" in df.columns:
        df = df[["funding_rate"]]
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[~df.index.duplicated(keep="first")]
    print(f"  ✓ {asset} funding: {len(df):,} rows")
    return df


def load_metrics(asset):
    """Load metrics (taker_vol_ratio, ls_ratio, top_ls_ratio)."""
    path = DATA_DIR / f"{asset}_metrics.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    time_col = [c for c in ["time", "timestamp"] if c in df.columns][0]
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.set_index(time_col).sort_index()
    # Keep metrics cols
    metric_cols = [c for c in df.columns if c in ["oi_value", "taker_vol_ratio", "ls_ratio", "top_ls_ratio"]]
    df = df[metric_cols]
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[~df.index.duplicated(keep="first")]
    print(f"  ✓ {asset} metrics: {len(df):,} rows")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: Feature Engineering (computed per TF independently)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_rsi(close, period=14):
    """Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(close, fast=12, slow=26, signal=9):
    """MACD: returns (macd_line, signal_line, histogram)."""
    ema_fast = close.ewm(span=fast, min_periods=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, min_periods=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, min_periods=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger(close, period=20, nbdev=2):
    """Bollinger Bands."""
    sma = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std()
    upper = sma + nbdev * std
    lower = sma - nbdev * std
    bandwidth = (upper - lower) / sma  # %B width
    pct_b = (close - lower) / (upper - lower)  # %B position
    return sma, upper, lower, bandwidth, pct_b


def compute_atr(high, low, close, period=14):
    """Average True Range."""
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    return atr


def compute_adx(high, low, close, period=14):
    """Average Directional Index."""
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)

    plus_di = 100 * plus_dm.ewm(alpha=1/period, min_periods=period, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1/period, min_periods=period, adjust=False).mean() / atr

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx = dx.ewm(alpha=1/period, min_periods=period, adjust=False).mean()

    return adx, plus_di, minus_di


def detect_order_blocks(open_, high, low, close, lookback=20):
    """
    Detect Order Blocks: the last opposite candle before a strong impulse move.
    Bullish OB: last bearish candle before a strong bullish breakout.
    Bearish OB: last bullish candle before a strong bearish breakdown.
    Returns OB flag and OB price zone (midpoint).
    """
    n = len(open_)
    ob_type = pd.Series(0, index=open_.index)  # 0=none, 1=bullish, -1=bearish
    ob_price = pd.Series(np.nan, index=open_.index)

    body = close - open_
    candle_dir = np.sign(body)

    for i in range(lookback + 2, n):
        # Check for bullish impulse: 3+ consecutive bullish candles with large move
        if all(candle_dir.iloc[i-2:i+1] > 0):
            move = (close.iloc[i] - close.iloc[i-3]) / close.iloc[i-3]
            avg_body = body.iloc[i-2:i+1].abs().mean()
            if move > 0.01 and body.iloc[i] > avg_body * 1.5:
                # Find last bearish candle before the move
                for j in range(i-3, max(i-lookback-5, 0), -1):
                    if candle_dir.iloc[j] < 0:
                        ob_type.iloc[j] = 1
                        ob_price.iloc[j] = (high.iloc[j] + low.iloc[j]) / 2
                        break

        # Bearish impulse
        if all(candle_dir.iloc[i-2:i+1] < 0):
            move = (close.iloc[i-3] - close.iloc[i]) / close.iloc[i-3]
            avg_body = body.iloc[i-2:i+1].abs().mean()
            if move > 0.01 and abs(body.iloc[i]) > avg_body * 1.5:
                for j in range(i-3, max(i-lookback-5, 0), -1):
                    if candle_dir.iloc[j] > 0:
                        ob_type.iloc[j] = -1
                        ob_price.iloc[j] = (high.iloc[j] + low.iloc[j]) / 2
                        break

    return ob_type, ob_price


def detect_fvg(open_, high, low, close):
    """
    Detect Fair Value Gaps: a 3-candle pattern where there's a gap
    between candle 1 and candle 3's wicks, not filled by candle 2.
    Bullish FVG: low[0] > high[2]  (gap up not filled)
    Bearish FVG: high[0] < low[2]  (gap down not filled)
    """
    n = len(open_)
    fvg_type = pd.Series(0, index=open_.index)  # 0=none, 1=bullish, -1=bearish
    fvg_top = pd.Series(np.nan, index=open_.index)
    fvg_bottom = pd.Series(np.nan, index=open_.index)
    fvg_size = pd.Series(np.nan, index=open_.index)

    for i in range(2, n):
        # Bullish FVG: gap up → low of candle i-2 > high of candle i
        if low.iloc[i-2] > high.iloc[i]:
            fvg_type.iloc[i] = 1
            fvg_bottom.iloc[i] = high.iloc[i]
            fvg_top.iloc[i] = low.iloc[i-2]
            fvg_size.iloc[i] = low.iloc[i-2] - high.iloc[i]

        # Bearish FVG: gap down → high of candle i-2 < low of candle i
        elif high.iloc[i-2] < low.iloc[i]:
            fvg_type.iloc[i] = -1
            fvg_top.iloc[i] = low.iloc[i]
            fvg_bottom.iloc[i] = high.iloc[i-2]
            fvg_size.iloc[i] = low.iloc[i] - high.iloc[i-2]

    return fvg_type, fvg_top, fvg_bottom, fvg_size


def detect_liquidity_sweep(open_, high, low, close, lookback=20):
    """
    Detect Liquidity Sweeps (stop hunts):
    - A candle wicks above the recent high and closes below → bearish sweep
    - A candle wicks below the recent low and closes above → bullish sweep
    """
    n = len(high)
    sweep = pd.Series(0, index=high.index)  # 0=none, 1=bullish sweep, -1=bearish sweep

    for i in range(lookback + 1, n):
        recent_high = high.iloc[i-lookback:i].max()
        recent_low = low.iloc[i-lookback:i].min()

        # Bearish sweep: wicks above recent high, closes below
        if high.iloc[i] > recent_high and close.iloc[i] < open_.iloc[i]:
            if close.iloc[i] < recent_high:
                sweep.iloc[i] = -1

        # Bullish sweep: wicks below recent low, closes above
        if low.iloc[i] < recent_low and close.iloc[i] > open_.iloc[i]:
            if close.iloc[i] > recent_low:
                sweep.iloc[i] = 1

    return sweep


def compute_parkinson(high, low, period=20):
    """Parkinson volatility estimator (uses H-L range)."""
    ln_hl = np.log(high / low)
    k = 1.0 / (4.0 * np.log(2.0))
    sigma2 = k * ln_hl ** 2
    parkinson_vol = np.sqrt(sigma2.rolling(window=period, min_periods=period).mean() * 365 * 1440)  # annualized
    # For daily-equivalent: scale by sqrt of periods per day
    return parkinson_vol


def compute_garman_klass(open_, high, low, close, period=20):
    """Garman-Klass volatility estimator (uses OHLC)."""
    ln_co = np.log(close / open_)
    ln_hl = np.log(high / low)
    ln_ho = np.log(high / open_)
    ln_lo = np.log(low / open_)

    sigma2 = 0.5 * ln_hl ** 2 - (2 * np.log(2) - 1) * ln_co ** 2
    gk_vol = np.sqrt(sigma2.rolling(window=period, min_periods=period).mean())
    return gk_vol


def compute_roc(close, period=10):
    """Rate of Change."""
    return (close / close.shift(period) - 1) * 100


def compute_mfi(high, low, close, volume, period=14):
    """Money Flow Index."""
    typical_price = (high + low + close) / 3
    money_flow = typical_price * volume
    tp_diff = typical_price.diff()

    pos_flow = money_flow.where(tp_diff > 0, 0)
    neg_flow = (-money_flow).where(tp_diff < 0, 0)

    pos_sum = pos_flow.rolling(window=period, min_periods=period).sum()
    neg_sum = neg_flow.rolling(window=period, min_periods=period).sum()

    mfi = 100 - (100 / (1 + pos_sum / neg_sum.replace(0, np.nan)))
    return mfi


def compute_cmf(high, low, close, volume, period=20):
    """Chaikin Money Flow."""
    mfm = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    mfv = mfm * volume
    cmf = mfv.rolling(window=period, min_periods=period).sum() / \
          volume.rolling(window=period, min_periods=period).sum()
    return cmf


def compute_vwap(high, low, close, volume, window="1D"):
    """Volume Weighted Average Price (rolling daily)."""
    typical_price = (high + low + close) / 3
    vwap_series = typical_price.copy()

    if window == "1D":
        # Compute cumulative within each day
        cum_pv = (typical_price * volume).groupby(vwap_series.index.date).cumsum()
        cum_vol = volume.groupby(vwap_series.index.date).cumsum()
        vwap_val = cum_pv / cum_vol.replace(0, np.nan)
    else:
        # Rolling window
        pv = typical_price * volume
        cum_pv = pv.rolling(window=window, min_periods=1).sum()
        cum_vol = volume.rolling(window=window, min_periods=1).sum()
        vwap_val = cum_pv / cum_vol.replace(0, np.nan)

    vwap_deviation = (close - vwap_val) / vwap_val * 100  # % deviation from VWAP
    return vwap_val, vwap_deviation


def compute_skewness(series, period=20):
    """Rolling skewness."""
    return series.rolling(window=period, min_periods=period).skew()


def compute_kurtosis(series, period=20):
    """Rolling excess kurtosis."""
    return series.rolling(window=period, min_periods=period).kurt()


def compute_hurst(series, period=20, min_lags=2):
    """
    Approximate Hurst exponent using R/S analysis on a rolling window.
    H ~ 0.5: random walk; H > 0.5: trending; H < 0.5: mean-reverting.
    """
    def _hurst(ts):
        if len(ts) < 10:
            return np.nan
        ts = np.asarray(ts)
        ts = ts[~np.isnan(ts)]
        if len(ts) < 10:
            return np.nan

        N = len(ts)
        lags = np.unique(np.floor(np.logspace(np.log10(min_lags), np.log10(N//2), 10)).astype(int))
        lags = lags[lags >= min_lags]
        lags = lags[lags <= N//2]
        if len(lags) < 3:
            return np.nan

        tau = []
        for lag in lags:
            # Split into subseries of length 'lag'
            n_sub = N // lag
            if n_sub < 2:
                continue
            rs_vals = []
            for j in range(n_sub):
                sub = ts[j*lag:(j+1)*lag]
                mean = np.mean(sub)
                dev = sub - mean
                Z = np.cumsum(dev)
                R = np.max(Z) - np.min(Z)
                S = np.std(sub)
                if S > 0:
                    rs_vals.append(R / S)
            if rs_vals:
                tau.append([lag, np.mean(rs_vals)])

        if len(tau) < 3:
            return np.nan
        tau = np.array(tau)
        # log-log regression: log(R/S) = H * log(lag) + const
        H = np.polyfit(np.log(tau[:, 0]), np.log(tau[:, 1]), 1)[0]
        return min(max(H, 0.0), 1.0)

    result = pd.Series(np.nan, index=series.index)
    for i in range(period, len(series) + 1):
        result.iloc[i-1] = _hurst(series.iloc[i-period:i].values)
    return result


def compute_oi_features(oi_df):
    """Compute OI change rate and acceleration."""
    if oi_df is None:
        return pd.DataFrame()
    oi = oi_df.copy()
    if "oi_value_usd" in oi.columns:
        col = "oi_value_usd"
    elif "oi_value" in oi.columns:
        col = "oi_value"
    else:
        return oi

    oi["oi_change"] = oi[col].pct_change() * 100
    oi["oi_change_5"] = oi[col].pct_change(5) * 100
    oi["oi_change_20"] = oi[col].pct_change(20) * 100
    oi["oi_accel"] = oi["oi_change"].diff()
    oi["oi_ma_5"] = oi[col].rolling(5).mean()
    oi["oi_ma_ratio"] = oi[col] / oi["oi_ma_5"] - 1  # deviation from MA
    return oi


def oi_price_divergence(price, oi_value_usd, period=20):
    """
    Detect OI-Price divergence.
    Returns a divergence score: positive = bullish divergence, negative = bearish.
    """
    if len(price) < period:
        return pd.Series(np.nan, index=price.index)

    price_change = price.pct_change(period)
    oi_change = oi_value_usd.pct_change(period)

    # Price up + OI down = bearish divergence → negative score
    # Price down + OI up = bullish divergence → positive score
    divergence = pd.Series(np.nan, index=price.index)
    for i in range(period, len(price)):
        pc = price_change.iloc[i]
        oc = oi_change.iloc[i] if i < len(oi_change) else np.nan
        if pd.isna(pc) or pd.isna(oc):
            continue
        if pc > 0 and oc < 0:
            divergence.iloc[i] = -1 * (pc - oc)  # bearish
        elif pc < 0 and oc > 0:
            divergence.iloc[i] = 1 * (-pc + oc)  # bullish

    return divergence


def compute_smc_features(df):
    """Compute all SMC-specific features for a TF dataframe."""
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]
    v = df.get("volume", pd.Series(1, index=df.index))

    # OB detection
    ob_type, ob_price = detect_order_blocks(o, h, l, c)
    df["ob_type"] = ob_type
    df["ob_price"] = ob_price
    df["ob_distance"] = (c - ob_price) / ob_price * 100

    # FVG
    fvg_type, fvg_top, fvg_bottom, fvg_size = detect_fvg(o, h, l, c)
    df["fvg_type"] = fvg_type
    df["fvg_size"] = fvg_size / c * 100  # as % of price
    df["fvg_count_recent"] = fvg_type.abs().rolling(10, min_periods=1).sum()  # recent FVG density

    # Liquidity Sweep
    df["liq_sweep"] = detect_liquidity_sweep(o, h, l, c)

    # Candle structure features
    df["body_pct"] = (c - o) / o * 100
    df["upper_wick"] = (h - c.clip(lower=o)) / o * 100
    df["lower_wick"] = (o.clip(upper=l) - l) / o * 100
    df["range_pct"] = (h - l) / o * 100

    return df


def compute_technical_features(df):
    """Compute all technical indicators for a TF dataframe."""
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]
    v = df.get("volume", pd.Series(1, index=df.index))

    # RSI
    df["rsi"] = compute_rsi(c)
    df["rsi_ma"] = df["rsi"].rolling(5).mean()

    # MACD
    macd, signal, hist = compute_macd(c)
    df["macd"] = macd
    df["macd_signal"] = signal
    df["macd_hist"] = hist
    df["macd_cross"] = np.sign(macd - signal).diff().fillna(0)  # cross signal

    # Bollinger Bands
    bb_sma, bb_upper, bb_lower, bb_bw, bb_pctb = compute_bollinger(c)
    df["bb_upper"] = bb_upper
    df["bb_lower"] = bb_lower
    df["bb_mid"] = bb_sma
    df["bb_bandwidth"] = bb_bw
    df["bb_pctb"] = bb_pctb

    # ATR
    df["atr"] = compute_atr(h, l, c)
    df["atr_pct"] = df["atr"] / c * 100

    # ADX
    adx, plus_di, minus_di = compute_adx(h, l, c)
    df["adx"] = adx
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    df["di_diff"] = plus_di - minus_di
    df["adx_trend"] = np.where(adx > 25, np.sign(plus_di - minus_di), 0)

    # Volatility estimators
    df["parkinson_vol"] = compute_parkinson(h, l)
    df["gk_vol"] = compute_garman_klass(o, h, l, c)

    # Momentum
    df["roc_5"] = compute_roc(c, 5)
    df["roc_10"] = compute_roc(c, 10)
    df["roc_20"] = compute_roc(c, 20)
    df["momentum_score"] = compute_roc(c, 5) * 0.5 + compute_roc(c, 10) * 0.3 + compute_roc(c, 20) * 0.2

    # MFI
    if v is not None:
        df["mfi"] = compute_mfi(h, l, c, v)

    # CMF
    if v is not None:
        df["cmf"] = compute_cmf(h, l, c, v)

    # VWAP
    if v is not None:
        df["vwap"], df["vwap_dev"] = compute_vwap(h, l, c, v)

    # EMA ribbons
    for span in [9, 21, 50, 200]:
        df[f"ema_{span}"] = c.ewm(span=span, min_periods=span, adjust=False).mean()
        if span <= 50:
            df[f"ema_{span}_dev"] = (c - df[f"ema_{span}"]) / df[f"ema_{span}"] * 100

    # EMA crossover signals
    df["ema_cross_9_21"] = np.sign(df["ema_9"] - df["ema_21"]).diff().fillna(0)

    # Volume features (if available)
    if v is not None and v.sum() > 0:
        df["vol_ma_5"] = v.rolling(5).mean()
        df["vol_ma_20"] = v.rolling(20).mean()
        df["vol_ratio"] = df["vol_ma_5"] / df["vol_ma_20"].replace(0, np.nan)
        df["vol_change"] = v.pct_change() * 100
        # Volume-price trend
        df["vpt"] = (v * ((c - c.shift(1)) / c.shift(1))).cumsum()

    # CVD (from 5min data if available)
    if "cvd" in df.columns:
        df["cvd_change"] = df["cvd"].diff()
        df["cvd_ma"] = df["cvd"].rolling(20).mean()
        df["cvd_divergence"] = df["cvd"] - df["cvd_ma"]

    # Delta features
    if "delta" in df.columns:
        df["delta_cum_5"] = df["delta"].rolling(5).sum()
        df["delta_cum_20"] = df["delta"].rolling(20).sum()
        df["delta_ratio"] = df["delta"] / v.replace(0, np.nan)

    # Higher-order statistics
    log_ret = c.pct_change().apply(lambda x: np.log(1 + x) if x > -1 else np.nan)
    df["ret_skew"] = compute_skewness(log_ret)
    df["ret_kurt"] = compute_kurtosis(log_ret)

    # Hurst exponent (slow, so use a reasonable window)
    # Only compute every N rows and forward-fill, or use a smaller period
    df["hurst"] = compute_hurst(c, period=50)

    return df


def compute_features_for_tf(ohlcv_df, tf_name):
    """Compute all features for a single TF dataframe."""
    if ohlcv_df is None or len(ohlcv_df) < 30:
        print(f"    Not enough data for {tf_name}")
        return None

    df = ohlcv_df.copy()

    # SMC features
    df = compute_smc_features(df)

    # Technical features
    df = compute_technical_features(df)

    # Add TF prefix to feature columns (except OHLCV base)
    base_cols = ["open", "high", "low", "close", "volume", "delta", "cvd"]
    rename_map = {}
    for col in df.columns:
        if col not in base_cols:
            rename_map[col] = f"{tf_name}_{col}"

    df = df.rename(columns=rename_map)

    # Register features
    source_tf = tf_name
    for col in rename_map.values():
        if col not in FEATURE_REGISTRY:
            FEATURE_REGISTRY[col] = {"source_tf": source_tf, "category": _categorize_feature(col)}

    print(f"    {tf_name}: {len(df.columns)} columns, {len(df)} rows")
    return df


def _categorize_feature(col_name):
    """Categorize a feature name."""
    col = col_name.split("_", 1)[-1] if "_" in col_name else col_name
    cats = {
        "rsi": "momentum", "macd": "trend", "bb_": "volatility", "atr": "volatility",
        "adx": "trend", "di_": "trend", "parkinson": "volatility", "gk_vol": "volatility",
        "roc_": "momentum", "mfi": "momentum", "cmf": "volume", "vwap": "volume",
        "ema_": "trend", "vol_": "volume", "cvd": "volume", "delta": "volume",
        "ob_": "smc", "fvg_": "smc", "liq_": "smc", "body_pct": "smc",
        "upper_wick": "smc", "lower_wick": "smc", "range_pct": "smc",
        "ret_skew": "statistical", "ret_kurt": "statistical", "hurst": "statistical",
        "oi_": "oi", "funding": "funding", "taker_vol": "sentiment",
        "ls_ratio": "sentiment", "top_ls": "sentiment",
    }
    for k, v in cats.items():
        if k in col:
            return v
    return "other"


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: Multi-TF Alignment
# ═══════════════════════════════════════════════════════════════════════════════

def align_features(feature_dfs, oi_df, funding_df, metrics_df, asset_name):
    """
    Align features from different TFs to a common 5-minute timeline.
    Higher-TF features are forward-filled to fill gaps.
    """
    # Base timeline: 5min data (most comprehensive with delta/cvd)
    base_tf = "5min"
    base_key = f"{asset_name}_{base_tf}"
    if base_key not in feature_dfs or feature_dfs[base_key] is None:
        # Fall back to the first available TF
        for k in feature_dfs:
            if feature_dfs[k] is not None:
                base_key = k
                base_tf = k.split("_")[-1]
                break

    base_df = feature_dfs[base_key].copy()

    # Drop raw OHLCV columns from base to avoid conflicts with higher TF data
    raw_cols = ["open", "high", "low", "close", "volume", "delta", "cvd"]
    raw_in_base = [c for c in raw_cols if c in base_df.columns]
    base_raw = base_df[raw_in_base].copy()  # Save raw for later reference

    # Build the aligned dataframe starting with base features
    aligned = base_df.drop(columns=[c for c in raw_cols if c in base_df.columns], errors="ignore")

    # Add back base-level OHLCV (remaining after rename)
    for c in raw_in_base:
        col_key = f"{base_tf}_{c}"
        if col_key not in aligned.columns and c in base_df.columns:
            aligned[col_key] = base_df[c]

    # Align higher-TF features (15min, 1H, 4H)
    higher_tfs = ["15min", "1H", "4H"]
    for tf in higher_tfs:
        tf_key = f"{asset_name}_{tf}"
        if tf_key in feature_dfs and feature_dfs[tf_key] is not None:
            tf_df = feature_dfs[tf_key]
            # Reindex to base timeline and forward-fill
            tf_aligned = tf_df.reindex(base_df.index, method="ffill")
            # Add TF features (skip any columns already present)
            tf_feature_cols = [c for c in tf_aligned.columns if c not in aligned.columns]
            aligned = pd.concat([aligned, tf_aligned[tf_feature_cols]], axis=1)

    # Align 1min features (aggregate to 5min)
    tf_1min_key = f"{asset_name}_1min"
    if tf_1min_key in feature_dfs and feature_dfs[tf_1min_key] is not None:
        df_1m = feature_dfs[tf_1min_key]
        # Resample 1min to 5min: OHLCV aggregate
        agg_map = {}
        for c in df_1m.columns:
            if c.endswith("_open"):
                agg_map[c] = "first"
            elif c.endswith("_high") or "high" in c:
                agg_map[c] = "max"
            elif c.endswith("_low") or "low" in c:
                agg_map[c] = "min"
            elif c.endswith("_close"):
                agg_map[c] = "last"
            elif c.endswith("_volume"):
                agg_map[c] = "sum"
            else:
                agg_map[c] = "mean"  # indicators average

        df_1m_5min = df_1m.resample("5min", label="right", closed="right").agg(agg_map)
        df_1m_5min = df_1m_5min.reindex(base_df.index)
        # Add 1min aggregated features
        for c in df_1m_5min.columns:
            if c not in aligned.columns:
                aligned[c] = df_1m_5min[c]

    # Align OI data
    if oi_df is not None:
        oi_aligned = oi_df.reindex(base_df.index, method="ffill")
        for c in oi_aligned.columns:
            if c not in aligned.columns:
                aligned[c] = oi_aligned[c]

    # Align funding data (forward-fill to 5min)
    if funding_df is not None:
        fund_aligned = funding_df.reindex(base_df.index, method="ffill")
        for c in fund_aligned.columns:
            if c not in aligned.columns:
                aligned[c] = fund_aligned[c]

    # Align metrics data
    if metrics_df is not None:
        met_aligned = metrics_df.reindex(base_df.index, method="ffill")
        for c in met_aligned.columns:
            if c not in aligned.columns:
                aligned[c] = met_aligned[c]

    # Register remaining features
    for col in aligned.columns:
        if col not in FEATURE_REGISTRY:
            FEATURE_REGISTRY[col] = {"source_tf": "aligned", "category": "other"}

    # OI-Price divergence (cross-module feature)
    price_col_5m = f"{base_tf}_close" if f"{base_tf}_close" in aligned.columns else f"{base_tf}_close"
    oi_col = "oi_value_usd" if "oi_value_usd" in aligned.columns else (
        "oi_value" if "oi_value" in aligned.columns else None)
    if oi_col and price_col_5m in aligned.columns:
        aligned["oi_price_div"] = oi_price_divergence(aligned[price_col_5m], aligned[oi_col])
        FEATURE_REGISTRY["oi_price_div"] = {"source_tf": "aligned", "category": "oi"}

    # Drop rows with too many NaNs
    min_non_na = aligned.shape[1] * 0.3
    aligned = aligned.dropna(thresh=int(min_non_na))

    print(f"  Aligned {asset_name}: {len(aligned)} rows, {aligned.columns.shape[0]} columns")
    return aligned


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: Forward-Looking Labels
# ═══════════════════════════════════════════════════════════════════════════════

def create_labels(df, base_tf="5min"):
    """
    Create forward-looking return labels at multiple horizons.
    Horizons in 5min bars: 1D=288, 3D=864, 7D=2016, 30D=8640
    """
    close_col = f"{base_tf}_close"
    if close_col not in df.columns:
        # find any close column
        close_cols = [c for c in df.columns if "close" in c]
        if close_cols:
            close_col = close_cols[0]
        else:
            return df

    for horizon, bars in [("1D", 288), ("3D", 864), ("7D", 2016), ("30D", 8640)]:
        future_close = df[close_col].shift(-bars)
        df[f"label_{horizon}_ret"] = (future_close / df[close_col] - 1) * 100  # % return
        # Binary direction
        df[f"label_{horizon}_dir"] = np.where(df[f"label_{horizon}_ret"] > 0, 1, 0)
        # Registration
        FEATURE_REGISTRY[f"label_{horizon}_ret"] = {"source_tf": "label", "category": "label"}
        FEATURE_REGISTRY[f"label_{horizon}_dir"] = {"source_tf": "label", "category": "label"}

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def process_asset(asset_name):
    """Full pipeline for a single asset."""
    global FEATURE_REGISTRY
    FEATURE_REGISTRY = {}

    print(f"\n{'='*60}")
    print(f"  Processing {asset_name}")
    print(f"{'='*60}")

    # ── Load all data ──
    print("\n[1] Loading data...")
    ohlcv_data = {}
    for tf in TFs:
        ohlcv_data[f"{asset_name}_{tf}"] = load_ohlcv(asset_name, tf)

    oi_df = load_oi(asset_name)
    funding_df = load_funding(asset_name)
    metrics_df = load_metrics(asset_name)

    # Compute OI features
    oi_features = compute_oi_features(oi_df)

    # ── Feature engineering per TF ──
    print("\n[2] Computing features per timeframe...")
    feature_dfs = {}
    for key, df in ohlcv_data.items():
        tf_name = key.split("_")[-1]
        feature_dfs[key] = compute_features_for_tf(df, tf_name)

    # ── Align to multi-TF ──
    print("\n[3] Aligning multi-timeframe features...")
    aligned = align_features(feature_dfs, oi_features, funding_df, metrics_df, asset_name)

    # ── Create labels ──
    print("\n[4] Creating forward-looking labels...")
    aligned = create_labels(aligned)

    # ── Clean up ──
    # Forward-fill remaining NaN (cautiously)
    aligned = aligned.ffill(limit=5).bfill(limit=2)
    aligned = aligned.dropna(subset=[c for c in aligned.columns if "label" in c], how="all")

    # Remove infinite values
    aligned = aligned.replace([np.inf, -np.inf], np.nan)
    # Drop columns that are all NaN
    aligned = aligned.dropna(axis=1, how="all")

    print(f"\n  Final {asset_name}: {len(aligned)} rows × {aligned.shape[1]} features")
    return aligned


def main():
    for asset in ASSETS:
        df = process_asset(asset)

        # Save
        out_path = OUT_DIR / f"{asset.lower().replace('usdt','')}_features.csv"
        df.to_csv(out_path)
        print(f"\n  ✅ Saved to {out_path}")
        print(f"  Shape: {df.shape}")

        # Save feature registry (per asset)
        reg_path = OUT_DIR / f"{asset.lower().replace('usdt','')}_feature_registry.json"
        with open(reg_path, "w") as f:
            json.dump(FEATURE_REGISTRY, f, indent=2)
        print(f"  ✅ Feature registry: {reg_path}")

    # Combined registry
    combined_reg = {}
    for asset in ASSETS:
        reg_path = OUT_DIR / f"{asset.lower().replace('usdt','')}_feature_registry.json"
        if reg_path.exists():
            with open(reg_path) as f:
                combined_reg.update(json.load(f))

    master_reg_path = OUT_DIR / "feature_registry.json"
    with open(master_reg_path, "w") as f:
        json.dump(combined_reg, f, indent=2)
    print(f"\n{'='*60}")
    print(f"  ✅ Master feature registry: {master_reg_path}")
    print(f"  Total unique features: {len(combined_reg)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
