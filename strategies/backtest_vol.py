"""
波动率策略回测模块。

基于 30 天现货数据 + 当前期权曲面，回测：
1. 波动率卖方策略（short ATM straddle + delta hedge）
2. 已实现波动率路径与 VRP 信号的关系
3. 波动率均值回复特征

限制：期权链只有当天快照（无历史IV），因此用当前曲面参数
作为定价锚点，测试"如果以当前IV水平卖权，过去30天表现如何"。

Usage:
    ./venv/bin/python strategies/backtest_vol.py
    ./venv/bin/python strategies/backtest_vol.py --symbol BTC
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from datetime import datetime, timezone

from models.vol_surface import build_vol_surface, get_atm_vol, get_skew
from models.svi import svi_implied_vol

SPOT_PRICES = {"BTC": 63235.15, "ETH": 1773.85}
DATA_RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Black-Scholes (for PnL simulation only)
# ============================================================

def bs_price(S, K, T, sigma, r=0.0, option_type="CALL"):
    """Black-Scholes 欧式期权定价。"""
    if T <= 0:
        return max(S - K, 0) if option_type == "CALL" else max(K - S, 0)
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "CALL":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_delta(S, K, T, sigma, r=0.0, option_type="CALL"):
    """Black-Scholes Delta。"""
    if T <= 0:
        return 1.0 if (option_type == "CALL" and S > K) or (option_type == "PUT" and S < K) else 0.0
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1) if option_type == "CALL" else norm.cdf(d1) - 1


# ============================================================
# 数据加载
# ============================================================

def load_spot_data(symbol: str) -> pd.DataFrame:
    """加载现货 K线（1h，30天）。"""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    files = sorted(DATA_RAW.glob(f"{today}/binance_ohlcv_{symbol}_*1h*.parquet"))
    # 优先选现货文件，且选数据最多的那个
    best_df = None
    best_len = 0
    for f in files:
        df = pd.read_parquet(f)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.set_index("timestamp").sort_index()
        if "close" in df.columns and len(df) > best_len:
            best_df = df
            best_len = len(df)
    if best_df is not None and len(best_df) >= 100:
        return best_df
    raise FileNotFoundError(f"无 {symbol} 数据")


def load_surface(symbol: str):
    """加载当前波动率曲面。"""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    files = sorted(DATA_RAW.glob(f"{today}/bybit_{symbol}_options*.parquet"))
    if not files:
        raise FileNotFoundError(f"无 {symbol} 期权数据")
    opt_df = pd.read_parquet(files[-1])
    opt_df["volume"] = opt_df.get("volume_24h", 0)
    return build_vol_surface(opt_df, symbol, spot=SPOT_PRICES[symbol], verbose=False,
                            min_options_per_expiry=3)


# ============================================================
# 回测核心
# ============================================================

def backtest_short_straddle(
    spot_df: pd.DataFrame,
    surface,
    symbol: str,
    maturity_days: int = 7,
    hedge_freq_hours: int = 24,
):
    """
    回测：卖 ATM straddle + 每日 delta hedge。

    每天重新计算：期权剩余价值、delta、重新hedge。
    PnL = 期权价值变化 + hedge盈亏
    """
    close = spot_df["close"]
    times = close.index

    # 选最接近到期日的IV
    target_T = maturity_days / 365.25
    closest_T = min(surface.expiries, key=lambda t: abs(t - target_T))
    iv = get_atm_vol(surface, closest_T)

    initial_T = maturity_days / 365.25  # 初始年化到期时间

    n = len(close)
    daily_idx = []
    pnl_daily = []

    # 初始：卖 straddle
    S0 = float(close.iloc[0])
    K = S0
    call_px = bs_price(S0, K, initial_T, iv, option_type="CALL")
    put_px = bs_price(S0, K, initial_T, iv, option_type="PUT")
    premium_per_share = call_px + put_px
    premium_pct = premium_per_share / S0 * 100

    # 初始 delta hedge
    call_d = bs_delta(S0, K, initial_T, iv, option_type="CALL")
    put_d = bs_delta(S0, K, initial_T, iv, option_type="PUT")
    position_delta = -(call_d + put_d)  # short straddle → 需要买正delta对冲
    hedge_shares = position_delta
    hedge_cash = -hedge_shares * S0  # 买入对冲仓位的现金支出

    # 逐小时循环，但只记录每日PnL
    cum_pnl_option = 0
    cum_pnl_hedge = 0
    prev_S = S0
    prev_call = call_px
    prev_put = put_px
    prev_hedge_value = hedge_shares * S0
    bars_per_day = 24

    for i in range(1, n):
        S = float(close.iloc[i])
        remaining_T = initial_T - (i * 1/365.25/24)  # 剩余年化时间
        if remaining_T <= 0:
            # 到期了
            remaining_T = 0.001

        # 期权当前价值
        call_now = bs_price(S, K, remaining_T, iv, option_type="CALL")
        put_now = bs_price(S, K, remaining_T, iv, option_type="PUT")

        # 期权 PnL (short = 价格下跌赚钱)
        opt_pnl = -(call_now + put_now - prev_call - prev_put) / S0 * 100
        cum_pnl_option += opt_pnl

        # Hedge PnL
        hedge_value = hedge_shares * S
        hedge_pnl = (hedge_value - prev_hedge_value) / S0 * 100
        cum_pnl_hedge += hedge_pnl

        # 每 hedge_freq_hours 重新调整 delta
        if i % hedge_freq_hours == 0:
            call_d = bs_delta(S, K, remaining_T, iv, option_type="CALL")
            put_d = bs_delta(S, K, remaining_T, iv, option_type="PUT")
            new_position_delta = -(call_d + put_d)
            # 调整hedge仓位
            delta_adjust = new_position_delta - hedge_shares
            # 交易成本(可选)
            hedge_shares = new_position_delta
            prev_hedge_value = hedge_shares * S

        prev_call = call_now
        prev_put = put_now
        prev_S = S

        # 记录每日数据
        if i % bars_per_day == 0:
            daily_idx.append(times[i])
            pnl_daily.append(cum_pnl_option + cum_pnl_hedge)

    total_return = cum_pnl_option + cum_pnl_hedge

    # 构建日频序列
    if daily_idx:
        daily_d = pd.DataFrame({
            "pnl_cum": pnl_daily,
        }, index=daily_idx)
        daily_returns = daily_d["pnl_cum"].diff().dropna()
        sharpe = float(daily_returns.mean() / daily_returns.std() * np.sqrt(252)) if daily_returns.std() > 0 else 0
        max_dd = float((daily_d["pnl_cum"].cummax() - daily_d["pnl_cum"]).max())
    else:
        daily_d = pd.DataFrame()
        sharpe = 0
        max_dd = 0

    return {
        "symbol": symbol,
        "maturity_days": maturity_days,
        "atm_iv": iv,
        "premium_received_pct": float(premium_pct),
        "total_return_pct": float(total_return),
        "sharpe": sharpe,
        "max_drawdown_pct": float(max_dd),
        "daily": daily_d,
        "raw_pnl": np.array(pnl_daily) if pnl_daily else np.array([]),
        "times": daily_idx,
    }


def backtest_vol_selling(
    spot_df: pd.DataFrame,
    surface,
    symbol: str,
):
    """
    回测不同期限的波动率卖方策略。
    """
    maturities = [7, 14, 30]
    results = {}

    for maturity in maturities:
        res = backtest_short_straddle(spot_df, surface, symbol, maturity_days=maturity)
        results[maturity] = res

    return results


def analyze_rv_vs_iv(spot_df: pd.DataFrame, surface, symbol: str):
    """
    分析已实现波动率的路径特征 + 与当前 IV 的关系。
    核心问题：IV 相对于历史 RV 是高是低？过去 30 天 RV 的趋势是什么？
    """
    close = spot_df["close"]
    log_ret = np.log(close / close.shift(1))
    ann_factor = np.sqrt(365 * 24)

    # 多窗口 RV
    windows_h = [24, 72, 168, 336, 504, 720]  # 1d, 3d, 7d, 14d, 21d, 30d
    rv_data = {}

    for w in windows_h:
        rv = log_ret.rolling(w).std() * ann_factor
        rv_data[w] = rv

    # 取最近到期日的 IV
    atm_ivs = {}
    for T_val in surface.expiries:
        days = int(T_val * 365.25)
        atm_ivs[days] = get_atm_vol(surface, T_val)

    # RV 统计
    rv_now = {}
    rv_stats = {}
    for w in windows_h:
        rv_valid = rv_data[w].dropna()
        rv_now[w] = float(rv_valid.iloc[-1]) if len(rv_valid) > 0 else None
        rv_stats[w] = {
            "current": rv_now[w],
            "mean": float(rv_valid.mean()),
            "median": float(rv_valid.median()),
            "p10": float(rv_valid.quantile(0.1)),
            "p90": float(rv_valid.quantile(0.9)),
            "min": float(rv_valid.min()),
            "max": float(rv_valid.max()),
            "trend_7d": float(rv_valid.iloc[-168:].mean() - rv_valid.iloc[-336:-168].mean()) if len(rv_valid) >= 336 else None,
        }

    return {
        "rv_data": rv_data,
        "rv_stats": rv_stats,
        "atm_ivs": atm_ivs,
        "log_ret": log_ret,
    }


# ============================================================
# 可视化 & 报告
# ============================================================

def plot_and_report(symbol: str, spot_df, surface, bt_results, rv_analysis):
    """生成完整回测报告和图表。"""

    close = spot_df["close"]
    times = close.index

    # ---- 报告打印 ----
    print(f"\n{'='*65}")
    print(f"  📈 {symbol} 波动率策略回测报告")
    print(f"  回测期间: {times[0].strftime('%Y-%m-%d')} → {times[-1].strftime('%Y-%m-%d')}")
    print(f"  当前价格: \${close.iloc[-1]:,.0f}")
    print(f"{'='*65}")

    # RV 概要
    print(f"\n  --- 已实现波动率概览 ---")
    rv_stats = rv_analysis["rv_stats"]
    atm_ivs = rv_analysis["atm_ivs"]
    print(f"  {'窗口':>6s}  {'当前RV':>8s}  {'均值':>8s}  {'P10':>8s}  {'P90':>8s}  {'趋势':>8s}")
    print(f"  {'-'*55}")
    for w in [24, 72, 168, 336, 720]:
        s = rv_stats[w]
        cur = s['current'] if s['current'] else -1
        mn = s['mean'] if s['mean'] else -1
        p10 = s['p10'] if s['p10'] else -1
        p90 = s['p90'] if s['p90'] else -1
        trend_str = f"{s['trend_7d']:+.1%}" if s['trend_7d'] else "N/A"
        if cur < 0:
            print(f"  {w//24:>4d}d  {'N/A':>8s}  {'N/A':>8s}  {'N/A':>8s}  {'N/A':>8s}  {trend_str:>8s}")
        else:
            print(f"  {w//24:>4d}d  {cur:>7.1%}  {mn:>7.1%}  {p10:>7.1%}  {p90:>7.1%}  {trend_str:>8s}")

    # IV vs RV
    print(f"\n  --- IV vs RV 对比 ---")
    print(f"  {'到期':>6s}  {'ATM IV':>8s}  {'vs 7d RV':>10s}  {'vs 30d RV':>10s}  {'判断'}")
    print(f"  {'-'*55}")
    rv7 = rv_stats.get(168, {}).get("current")
    rv30 = rv_stats.get(720, {}).get("current")
    for days, atm_iv in sorted(atm_ivs.items()):
        if rv7 is None or rv30 is None:
            continue
        vrp7 = atm_iv - rv7
        vrp30 = atm_iv - rv30
        if vrp30 > 0.10:
            j = "🟢 极贵(卖)"
        elif vrp30 > 0.05:
            j = "🟡 偏贵"
        elif vrp30 < -0.05:
            j = "🔴 便宜(买)"
        else:
            j = "⚪ 公允"
        print(f"  {days:>4d}d  {atm_iv:>7.1%}  {vrp7:>+9.1%}  {vrp30:>+9.1%}  {j}")

    # Straddle 卖权回测
    print(f"\n  --- 卖 ATM Straddle 回测 (当前IV定价) ---")
    print(f"  {'期限':>6s}  {'IV':>8s}  {'收入%':>8s}  {'总收益%':>8s}  {'Sharpe':>8s}  {'最大回撤':>8s}")
    print(f"  {'-'*55}")
    for maturity, res in bt_results.items():
        color = "🟢" if res["total_return_pct"] > 0 else "🔴"
        print(f"  {maturity:>4d}d  {res['atm_iv']:>7.1%}  {res['premium_received_pct']:>7.2f}%  {res['total_return_pct']:>+7.2f}%  {res['sharpe']:>+7.2f}  {res['max_drawdown_pct']:>7.2f}%  {color}")

    # ---- 三面板图 ----
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # 面板1: 价格 + RV 叠加
    ax = axes[0, 0]
    ax_twin = ax.twinx()
    ax.plot(times, close.values, color="black", linewidth=1, alpha=0.7)
    ax.set_ylabel(f"{symbol} Price", color="black")
    ax.set_title(f"{symbol} Spot + Rolling RV", fontweight="bold")

    rv_d = rv_analysis["rv_data"]
    colors_rv = {24: "#2196F3", 168: "#FF9800", 720: "#F44336"}
    for w, color in colors_rv.items():
        ax_twin.plot(times, rv_d[w].values, color=color, linewidth=1, alpha=0.7,
                    label=f"RV {w//24}d")
    ax_twin.set_ylabel("Realized Vol (annual)", color="#666")
    ax_twin.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.2)

    # 面板2: RV 分布 + 当前IV
    ax = axes[0, 1]
    x_offsets = np.linspace(-0.2, 0.2, 4)
    for (w, color), xo in zip(colors_rv.items(), x_offsets):
        rv_valid = rv_d[w].dropna().values * 100
        if len(rv_valid) < 5:
            continue
        ax.boxplot([rv_valid], positions=[np.log2(w/24) + xo], widths=0.15,
                  manage_ticks=False, patch_artist=True,
                  boxprops=dict(facecolor=color, alpha=0.5),
                  medianprops=dict(color="black"))

    # 标当前 IV
    for days, iv in atm_ivs.items():
        if days <= 365:
            x = np.log2(max(days/7, 0.5))
            ax.axhline(y=iv*100, xmin=(x-0.1)/(5.5), xmax=(x+0.1)/(5.5),
                      color="#4CAF50", linewidth=3, alpha=0.6)

    ax.set_xlabel("RV Window (log2 scale)")
    ax.set_ylabel("Annualized Vol (%)")
    ax.set_title("RV Distribution vs ATM IV", fontweight="bold")
    ax.grid(True, alpha=0.2, axis="y")
    # 简化 xticks
    ax.set_xticks(range(0, 6))
    ax.set_xticklabels(["1d", "2d", "4d", "7d", "14d", "30d"])
    ax.legend([plt.Line2D([0],[0],color=c,linewidth=2) for _,c in colors_rv.items()] +
              [plt.Line2D([0],[0],color="#4CAF50",linewidth=3)],
              [f"RV {w//24}d" for w in colors_rv] + ["ATM IV"])

    # 面板3: VRP 热力 (RV 窗口 vs 到期日)
    ax = axes[0, 2]
    rv_windows = [24, 72, 168, 336, 720]
    expiry_days = sorted(atm_ivs.keys())
    vrp_matrix = np.zeros((len(expiry_days), len(rv_windows)))
    for i, ed in enumerate(expiry_days):
        for j, rw in enumerate(rv_windows):
            cur_rv = rv_stats.get(rw, {}).get("current")
            if cur_rv is not None:
                vrp_matrix[i, j] = (atm_ivs[ed] - cur_rv) * 100
            else:
                vrp_matrix[i, j] = 0

    im = ax.imshow(vrp_matrix, cmap="RdYlGn", aspect="auto", vmin=-15, vmax=15)
    ax.set_xticks(range(len(rv_windows)))
    ax.set_xticklabels([f"{w//24}d" for w in rv_windows])
    ax.set_yticks(range(len(expiry_days)))
    ax.set_yticklabels([f"{d}d" for d in expiry_days])
    for i in range(len(expiry_days)):
        for j in range(len(rv_windows)):
            ax.text(j, i, f"{vrp_matrix[i,j]:+.1f}", ha="center", va="center",
                   fontsize=8, fontweight="bold",
                   color="black" if abs(vrp_matrix[i,j]) < 10 else "white")
    plt.colorbar(im, ax=ax, label="VRP (ppt)")
    ax.set_title("VRP Matrix: IV Expiry vs RV Window", fontweight="bold")

    # 面板4: Straddle PnL 曲线
    ax = axes[1, 0]
    for maturity, res in bt_results.items():
        daily = res["daily"]
        ax.plot(daily.index, daily["pnl_cum"].values,
                label=f"{maturity}d (SR={res['sharpe']:.2f})", linewidth=2)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Cumulative PnL (%)")
    ax.set_title("Short ATM Straddle PnL (delta-hedged)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    # 面板5: RV 期限结构随时间
    ax = axes[1, 1]
    # 取每周五的 snapshot
    snap_dates = close.resample("1W").last().index
    for i, date in enumerate(snap_dates[:5]):
        if date not in close.index:
            date = close.index[close.index.get_indexer([date], method="nearest")[0]]
        rv_snapshot = {}
        for w in [24, 72, 168, 336, 720]:
            rv_val = rv_d[w].loc[date] if date in rv_d[w].index else None
            if rv_val is not None and not pd.isna(rv_val):
                rv_snapshot[w//24] = rv_val * 100
        if rv_snapshot:
            xs = list(rv_snapshot.keys())
            ys = list(rv_snapshot.values())
            ax.plot(xs, ys, "o-", linewidth=1.5, alpha=0.7,
                   label=date.strftime("%m-%d"))

    # 叠加当前 IV
    iv_xs = sorted(atm_ivs.keys())
    iv_ys = [atm_ivs[d]*100 for d in iv_xs]
    ax.plot([d/7 for d in iv_xs], iv_ys, "D-", color="#4CAF50", linewidth=3,
            markersize=8, label="Current IV", zorder=10)
    ax.set_xlabel("Window (days)")
    ax.set_ylabel("Vol (%)")
    ax.set_title("RV Term Structure Evolution", fontweight="bold")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2)

    # 面板6: 收益统计
    ax = axes[1, 2]
    x = np.arange(len(bt_results))
    width = 0.35
    returns = [bt_results[m]["total_return_pct"] for m in [7, 14, 30]]
    sharpes = [bt_results[m]["sharpe"] for m in [7, 14, 30]]
    maxdds = [bt_results[m]["max_drawdown_pct"] for m in [7, 14, 30]]

    bars1 = ax.bar(x - width/2, returns, width, label="Total Return %",
                   color=["#4CAF50" if r > 0 else "#F44336" for r in returns], alpha=0.8)
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, sharpes, width, label="Sharpe", color="#2196F3", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}d" for m in [7, 14, 30]])
    ax.set_ylabel("Return %", color="black")
    ax2.set_ylabel("Sharpe Ratio", color="#2196F3")
    ax.set_title("Strategy Performance Summary", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.2, axis="y")

    # 标注
    for bar, r, dd, sr in zip(bars1, returns, maxdds, sharpes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"Ret:{r:+.1f}%\nDD:{dd:.1f}%", ha="center", fontsize=8,
                color="#2E7D32" if r > 0 else "#C62828")
        ax2.text(bar.get_x() + bar.get_width()/2 + width, bar.get_height() + 0.02,
                f"SR:{sr:.2f}", ha="center", fontsize=8, color="#1565C0")

    plt.suptitle(f"{symbol} Volatility Strategy Backtest | {times[0].strftime('%Y-%m-%d')} → {times[-1].strftime('%Y-%m-%d')} | Spot: \${close.iloc[-1]:,.0f}",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    out = OUT_DIR / f"{symbol}_backtest_30d.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n  图表: {out}")


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC", choices=["BTC", "ETH", "ALL"])
    args = parser.parse_args()

    symbols = ["BTC", "ETH"] if args.symbol == "ALL" else [args.symbol]

    for sym in symbols:
        try:
            spot_df = load_spot_data(sym)
            surface = load_surface(sym)
        except Exception as e:
            print(f"  ⚠️ {sym} 数据加载失败: {e}")
            continue

        bt_results = backtest_vol_selling(spot_df, surface, sym)
        rv_analysis = analyze_rv_vs_iv(spot_df, surface, sym)

        plot_and_report(sym, spot_df, surface, bt_results, rv_analysis)


if __name__ == "__main__":
    main()
