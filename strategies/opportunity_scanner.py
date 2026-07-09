"""
BTC/ETH 期权策略分析：VRP + 偏度信号 + 期限结构套利。

一次运行产出三份分析，用 Bybit 期权曲面 + Binance 现货历史数据。

Usage:
    ./venv/bin/python strategies/opportunity_scanner.py
    ./venv/bin/python strategies/opportunity_scanner.py --symbol BTC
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
from datetime import datetime, timezone, timedelta

from models.vol_surface import build_vol_surface, interpolate_iv_grid, get_atm_vol, get_skew
from models.svi import svi_implied_vol

# ============================================================
# 配置
# ============================================================

SPOT_PRICES = {"BTC": 63235.15, "ETH": 1773.85}
DATA_RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_options_data(symbol: str) -> pd.DataFrame:
    """加载最新的 Bybit 期权数据。"""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    pattern = f"{today}/bybit_{symbol}_options_*.parquet"
    files = sorted(DATA_RAW.glob(pattern))
    if not files:
        raise FileNotFoundError(f"无期权数据: {pattern}")
    df = pd.read_parquet(files[-1])
    df["volume"] = df.get("volume_24h", 0)
    return df


def load_spot_ohlcv(symbol: str, hours: int = 720) -> pd.DataFrame:
    """加载 Binance 现货 K线（优先用1h, 回退到最近可用的）。"""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    patterns = [
        f"{today}/binance_ohlcv_{symbol}_spot_1h_*.parquet",
        f"{today}/binance_ohlcv_{symbol}_1h_*.parquet",
    ]
    for pat in patterns:
        files = sorted(DATA_RAW.glob(pat))
        if files:
            df = pd.read_parquet(files[-1])
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                df = df.set_index("timestamp").sort_index()
            if len(df) >= 24:  # 至少1天
                return df.tail(hours)
    raise FileNotFoundError(f"无 {symbol} K线数据")


def compute_realized_vol(close: pd.Series, window_hours: int) -> pd.Series:
    """计算滚动已实现波动率（年化）。"""
    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(window_hours).std() * np.sqrt(365 * 24)
    return rv


# ============================================================
# 1. VRP 分析
# ============================================================

def analyze_vrp(surface, spot_ohlcv: pd.DataFrame, symbol: str):
    """
    波动率风险溢价 = 期权隐含波动率 - 已实现波动率。

    正 VRP = 卖方赚钱、买方多付了"保险费"。
    """
    close = spot_ohlcv["close"]
    print(f"\n{'='*65}")
    print(f"  1. VRP 分析 — {symbol}")
    print(f"{'='*65}")
    print(f"  {'到期':>6s}  {'ATM IV':>7s}  {'RV(7d)':>7s}  {'RV(30d)':>7s}  {'VRP(7d)':>7s}  {'VRP(30d)':>7s}  {'信号'}")
    print(f"  {'-'*60}")

    rv_7d = compute_realized_vol(close, min(7 * 24, len(close) - 1))
    rv_30d = compute_realized_vol(close, min(30 * 24, len(close) - 1))
    rv7_latest = float(rv_7d.dropna().iloc[-1]) if len(rv_7d.dropna()) > 0 else 0.0
    rv30_latest = float(rv_30d.dropna().iloc[-1]) if len(rv_30d.dropna()) > 0 else 0.0
    if rv7_latest == 0:
        rv7_latest = float(close.pct_change().dropna().std() * np.sqrt(365*24))
    if rv30_latest == 0:
        rv30_latest = rv7_latest

    results = []
    for T_val in surface.expiries:
        days = T_val * 365.25
        atm_iv = get_atm_vol(surface, T_val)
        vrp7 = atm_iv - rv7_latest
        vrp30 = atm_iv - rv30_latest

        # 信号判断 (用更接近期限的RV)
        use_vrp = vrp7 if days <= 14 else (vrp7 if days < 30 else vrp30)
        if use_vrp > 0.15:
            signal = "🟢 强卖方优势"
        elif use_vrp > 0.05:
            signal = "🟡 中等溢价"
        elif use_vrp > 0:
            signal = "⚪ 微溢价"
        elif use_vrp > -0.05:
            signal = "⚪ 微折价"
        else:
            signal = "🔴 强折价(买vol)"

        print(f"  {days:5.0f}d  {atm_iv:7.1%}  {rv7_latest:7.1%}  {rv30_latest:7.1%}  {vrp7:+7.1%}  {vrp30:+7.1%}  {signal}")

        results.append({
            "T_days": days, "ATM_IV": atm_iv,
            "RV_7d": rv7_latest, "RV_30d": rv30_latest,
            "VRP_7d": vrp7, "VRP_30d": vrp30,
            "signal": signal,
        })

    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # RV 时间序列
    ax = axes[0]
    ax.plot(rv_7d.index, rv_7d.values, label="RV 7d", linewidth=1, alpha=0.8, color="#2196F3")
    ax.plot(rv_30d.index, rv_30d.values, label="RV 30d", linewidth=1.5, alpha=0.8, color="#FF5722")
    ax.axhline(y=float(rv_7d.iloc[-1]), color="#2196F3", linestyle="--", alpha=0.5)
    ax.axhline(y=float(rv_30d.iloc[-1]), color="#FF5722", linestyle="--", alpha=0.5)
    ax.set_title(f"{symbol} Realized Volatility", fontweight="bold")
    ax.set_ylabel("Annualized Vol")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # VRP by maturity
    ax = axes[1]
    if results:
        days_list = [r["T_days"] for r in results]
        vrp7 = [r["VRP_7d"] for r in results]
        vrp30 = [r["VRP_30d"] for r in results]
        x = np.arange(len(days_list))
        w = 0.35
        bars1 = ax.bar(x - w/2, [v*100 for v in vrp7], w, label="VRP vs RV(7d)", color="#2196F3", alpha=0.8)
        bars2 = ax.bar(x + w/2, [v*100 for v in vrp30], w, label="VRP vs RV(30d)", color="#FF5722", alpha=0.8)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d:.0f}d" for d in days_list])
        ax.set_ylabel("VRP (ppt)")
        ax.set_title(f"{symbol} Volatility Risk Premium", fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2, axis="y")
        # 标注
        for bar, v in zip(bars1, vrp7):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f"{v*100:+.1f}",
                    ha="center", fontsize=7, color="#1565C0" if v > 0 else "#C62828")
        for bar, v in zip(bars2, vrp30):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f"{v*100:+.1f}",
                    ha="center", fontsize=7, color="#BF360C" if v > 0 else "#C62828")

    # VRP term structure
    ax = axes[2]
    if results:
        ax.plot(days_list, [v*100 for v in vrp7], "o-", color="#2196F3", linewidth=2, label="VRP vs 7d RV")
        ax.plot(days_list, [v*100 for v in vrp30], "s-", color="#FF5722", linewidth=2, label="VRP vs 30d RV")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xlabel("Days to Expiry")
        ax.set_ylabel("VRP (ppt)")
        ax.set_title(f"{symbol} VRP Term Structure", fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    out = OUT_DIR / f"{symbol}_vrp_analysis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n  图表: {out}")
    return results


# ============================================================
# 2. 偏度交易信号
# ============================================================

def analyze_skew(surface, symbol: str):
    """偏度期限结构分析 + 交易信号。"""
    print(f"\n{'='*65}")
    print(f"  2. 偏度信号 — {symbol}")
    print(f"{'='*65}")

    days_list = []
    skews = []
    rhos = []
    atm_ivs = []

    for T_val in surface.expiries:
        days = T_val * 365.25
        p = surface.svi_params[T_val]
        skew_val = get_skew(surface, T_val)
        days_list.append(days)
        skews.append(skew_val)
        rhos.append(p.rho)
        atm_ivs.append(get_atm_vol(surface, T_val))

    if len(days_list) < 2:
        print("  到期日不足，无法分析")
        return

    # 信号生成
    print(f"  {'到期':>6s}  {'偏度':>7s}  {'ρ':>7s}  {'ATM IV':>7s}  {'信号'}")
    print(f"  {'-'*50}")

    # 计算偏度 term structure slope
    near_skew = skews[0]  # 最近月偏度
    far_skew = skews[-1]   # 最远月偏度
    skew_slope = (far_skew - near_skew) / (days_list[-1] - days_list[0]) if len(days_list) > 1 else 0

    signals = []
    for i, (days, skew, rho, atm) in enumerate(zip(days_list, skews, rhos, atm_ivs)):
        signal_parts = []

        # 近月极端偏度
        if days <= 7 and skew > 0.30:
            signal_parts.append("近月极端偏度⚠️")
        elif days <= 7 and skew > 0.20:
            signal_parts.append("近月偏高偏度")

        # 远月偏度异常
        if days >= 180 and skew < 0.05:
            signal_parts.append("远月偏度塌陷→做多偏度spread")
        elif days >= 180 and skew < 0.10:
            signal_parts.append("远月偏度偏弱")

        # ρ 的异常
        if abs(rho) < 0.1 and days > 30:
            signal_parts.append("ρ异常弱(近乎对称)")
        if abs(rho) > 0.6 and days <= 30:
            signal_parts.append("近月强偏结构")

        sig_str = " | ".join(signal_parts) if signal_parts else "正常"
        signals.append({"T_days": days, "skew": skew, "rho": rho, "ATM_IV": atm, "signal": sig_str})
        print(f"  {days:5.0f}d  {skew:+7.1%}  {rho:+7.3f}  {atm:7.1%}  {sig_str}")

    # 偏度期限结构斜率
    print(f"\n  偏度期限结构斜率: {skew_slope*365:+.3f}/年")
    if skew_slope < -0.1:
        print(f"  → 近月偏度显著高于远月，市场定价短期尾部风险偏高")
        print(f"  → 策略: Sell 近月 OTM put, Buy 远月 OTM put (calendar skew spread)")
    elif abs(skew_slope) < 0.05:
        print(f"  → 偏度期限结构平坦，无显著交易机会")
    else:
        print(f"  → 远月偏度高于近月（少见），检查是否有事件驱动")

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(days_list, [s*100 for s in skews], "o-", color="#FF5722", linewidth=2, markersize=8)
    ax.fill_between(days_list, [s*90 for s in skews], [s*110 for s in skews], alpha=0.1, color="#FF5722")
    # 标注近月和远月
    if len(days_list) >= 2:
        ax.annotate(f"{skews[0]:+.1%}", (days_list[0], skews[0]*100),
                    textcoords="offset points", xytext=(10,15), fontsize=10, fontweight="bold", color="#BF360C")
        ax.annotate(f"{skews[-1]:+.1%}", (days_list[-1], skews[-1]*100),
                    textcoords="offset points", xytext=(-10,-15), fontsize=10, fontweight="bold", color="#BF360C")
    ax.set_xlabel("Days to Expiry")
    ax.set_ylabel("Skew (Put IV - Call IV)")
    ax.set_title(f"{symbol} Skew Term Structure", fontweight="bold")
    ax.grid(True, alpha=0.2)
    ax.axhline(0, color="black", linewidth=0.5)

    # ATM IV vs Skew 散点
    ax = axes[1]
    sc = ax.scatter(atm_ivs, [s*100 for s in skews], c=days_list, cmap="plasma", s=100, edgecolors="black", linewidth=0.5)
    cbar = plt.colorbar(sc, ax=ax, label="Days to Expiry")
    for days, atm, skew in zip(days_list, atm_ivs, skews):
        ax.annotate(f"{days:.0f}d", (atm, skew*100), textcoords="offset points",
                    xytext=(5,5), fontsize=8)
    ax.set_xlabel("ATM IV")
    ax.set_ylabel("Skew (ppt)")
    ax.set_title(f"{symbol} IV vs Skew Space", fontweight="bold")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    out = OUT_DIR / f"{symbol}_skew_analysis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  图表: {out}")
    return signals


# ============================================================
# 3. 期限结构套利
# ============================================================

def analyze_term_structure(surface, symbol: str):
    """寻找期限结构中的 mispricing。"""
    print(f"\n{'='*65}")
    print(f"  3. 期限结构套利 — {symbol}")
    print(f"{'='*65}")

    if len(surface.expiries) < 2:
        print("  到期日不足")
        return

    # 计算相邻到期日之间的 vol spread
    print(f"  {'近月':>5s} → {'远月':>5s}  {'近IV':>7s}  {'远IV':>7s}  {'Spread':>7s}  {'年化斜率':>7s}  {'判断'}")
    print(f"  {'-'*65}")

    spreads = []
    for i in range(len(surface.expiries) - 1):
        T_near = surface.expiries[i]
        T_far = surface.expiries[i + 1]
        days_near = T_near * 365.25
        days_far = T_far * 365.25
        iv_near = get_atm_vol(surface, T_near)
        iv_far = get_atm_vol(surface, T_far)
        spread = iv_far - iv_near
        dT = T_far - T_near
        slope = spread / dT if dT > 0 else 0

        # 判断
        if slope < -0.2:
            judgment = "⚠️ 近高远低(backwardation异常)"
        elif slope < -0.05:
            judgment = "▾ 轻度backwardation"
        elif slope < 0.05:
            judgment = "→ 平坦"
        elif slope < 0.3:
            judgment = "▴ 正常contango"
        else:
            judgment = "🔥 陡峭contango→做calendar spread"

        spreads.append({
            "near_days": days_near, "far_days": days_far,
            "IV_near": iv_near, "IV_far": iv_far,
            "spread": spread, "slope": slope, "judgment": judgment,
        })
        print(f"  {days_near:5.0f}d → {days_far:5.0f}d  {iv_near:7.1%}  {iv_far:7.1%}  {spread:+7.1%}  {slope:+7.3f}  {judgment}")

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    days_list = [t * 365.25 for t in surface.expiries]
    atm_ivs = [get_atm_vol(surface, t) for t in surface.expiries]

    # ATM 期限结构
    ax = axes[0]
    ax.plot(days_list, [iv*100 for iv in atm_ivs], "o-", color="#4CAF50", linewidth=2.5, markersize=10, zorder=5)
    ax.fill_between(days_list, [iv*95 for iv in atm_ivs], [iv*105 for iv in atm_ivs], alpha=0.08, color="#4CAF50")

    # 标相邻 spread
    for i in range(len(days_list) - 1):
        mid_d = (days_list[i] + days_list[i+1]) / 2
        mid_iv = (atm_ivs[i] + atm_ivs[i+1]) / 2 * 100
        spread_pct = (atm_ivs[i+1] - atm_ivs[i]) * 100
        color = "#2E7D32" if spread_pct > 0 else "#C62828"
        ax.annotate(f"{spread_pct:+.1f}ppt", (mid_d, mid_iv),
                    fontsize=7, color=color, ha="center", fontweight="bold")

    ax.set_xlabel("Days to Expiry")
    ax.set_ylabel("ATM IV (%)")
    ax.set_title(f"{symbol} ATM Vol Term Structure", fontweight="bold")
    ax.grid(True, alpha=0.2)

    # Calendar spread 斜率
    ax = axes[1]
    slopes = [s["slope"] for s in spreads]
    near_days = [s["near_days"] for s in spreads]
    colors_bar = ["#4CAF50" if s > 0 else "#F44336" for s in slopes]
    ax.bar(range(len(slopes)), slopes, color=colors_bar, alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.5)
    labels = [f"{s['near_days']:.0f}d→{s['far_days']:.0f}d" for s in spreads]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("ATM Vol Time Slope (∂IV/∂T)")
    ax.set_title(f"{symbol} Calendar Slope per Interval", fontweight="bold")
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    out = OUT_DIR / f"{symbol}_term_structure.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  图表: {out}")
    return spreads


# ============================================================
# 综合报告
# ============================================================

def generate_report(symbol: str, vrp_results, skew_results, term_results):
    """生成综合交易机会报告。"""
    print(f"\n{'='*65}")
    print(f"  📊 {symbol} 综合交易机会")
    print(f"{'='*65}")

    opportunities = []

    # VRP 机会
    if vrp_results:
        # 找 VRP 最大的期限
        best_vrp = max(vrp_results, key=lambda x: x["VRP_7d"])
        if best_vrp["VRP_7d"] > 0.10:
            opportunities.append(
                f"🎯 做空波动率: {best_vrp['T_days']:.0f}d VRP={best_vrp['VRP_7d']:+.1%}, "
                f"IV={best_vrp['ATM_IV']:.1%} vs RV={best_vrp['RV_7d']:.1%}"
            )
        worst_vrp = min(vrp_results, key=lambda x: x["VRP_7d"])
        if worst_vrp["VRP_7d"] < -0.05:
            opportunities.append(
                f"🎯 做多波动率: {worst_vrp['T_days']:.0f}d VRP={worst_vrp['VRP_7d']:+.1%}, "
                f"IV低于RV，期权便宜"
            )

    # 偏度机会
    if skew_results and len(skew_results) >= 2:
        near = skew_results[0]
        far_skew_result = skew_results[-1]
        if near["skew"] > 0.20 and far_skew_result["skew"] < 0.10:
            opportunities.append(
                f"🎯 偏度日历套利: Sell {near['T_days']:.0f}d OTM put (skew={near['skew']:.1%}), "
                f"Buy {far_skew_result['T_days']:.0f}d OTM put (skew={far_skew_result['skew']:.1%})"
            )

    # 期限结构机会
    if term_results:
        for s in term_results:
            if s["slope"] > 0.3:
                opportunities.append(
                    f"🎯 Calendar Spread: Buy {s['near_days']:.0f}d vol, "
                    f"Sell {s['far_days']:.0f}d vol (spread={s['spread']:+.1%})"
                )
            elif s["slope"] < -0.15:
                opportunities.append(
                    f"⚠️ 反向Calendar: {s['near_days']:.0f}d IV远高于{s['far_days']:.0f}d, "
                    f"backwardation={s['spread']:+.1%}"
                )

    if opportunities:
        for i, op in enumerate(opportunities, 1):
            print(f"  {i}. {op}")
    else:
        print("  当前无显著交易机会")

    return opportunities


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC", choices=["BTC", "ETH", "ALL"])
    args = parser.parse_args()

    symbols = ["BTC", "ETH"] if args.symbol == "ALL" else [args.symbol]
    all_opportunities = {}

    for sym in symbols:
        print(f"\n{'#'*65}")
        print(f"# {sym} 策略机会扫描 — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
        print(f"# 标的: \${SPOT_PRICES[sym]:,.0f}")
        print(f"{'#'*65}")

        try:
            opt_df = load_options_data(sym)
            surface = build_vol_surface(opt_df, sym, spot=SPOT_PRICES[sym], verbose=False,
                                       min_options_per_expiry=3)
            spot_df = load_spot_ohlcv(sym)
        except Exception as e:
            print(f"  ⚠️ {sym} 数据加载失败: {e}")
            continue

        vrp_r = analyze_vrp(surface, spot_df, sym)
        skew_r = analyze_skew(surface, sym)
        term_r = analyze_term_structure(surface, sym)
        opps = generate_report(sym, vrp_r, skew_r, term_r)
        all_opportunities[sym] = opps

    # 跨币种对比
    if len(all_opportunities) == 2:
        print(f"\n{'='*65}")
        print(f"  🔄 BTC vs ETH 跨币种对比")
        print(f"{'='*65}")
        btc_spot = SPOT_PRICES["BTC"]
        eth_spot = SPOT_PRICES["ETH"]

        # 加载两个曲面
        btc_df = load_options_data("BTC")
        eth_df = load_options_data("ETH")
        btc_surf = build_vol_surface(btc_df, "BTC", spot=btc_spot, verbose=False, min_options_per_expiry=3)
        eth_surf = build_vol_surface(eth_df, "ETH", spot=eth_spot, verbose=False, min_options_per_expiry=3)

        # 找共同到期日附近做对比
        common_T = set()
        for t_b in btc_surf.expiries:
            for t_e in eth_surf.expiries:
                if abs(t_b - t_e) < 0.005:  # ~2天以内
                    common_T.add((t_b, t_e))

        if common_T:
            print(f"  {'到期':>6s}  {'BTC IV':>7s}  {'ETH IV':>7s}  {'IV差':>7s}  {'BTC偏度':>7s}  {'ETH偏度':>7s}")
            print(f"  {'-'*60}")
            for t_b, t_e in sorted(common_T)[:6]:
                iv_b = get_atm_vol(btc_surf, t_b)
                iv_e = get_atm_vol(eth_surf, t_e)
                sk_b = get_skew(btc_surf, t_b)
                sk_e = get_skew(eth_surf, t_e)
                print(f"  {t_b*365.25:5.0f}d  {iv_b:7.1%}  {iv_e:7.1%}  {iv_e-iv_b:+7.1%}  {sk_b:+7.1%}  {sk_e:+7.1%}")

            avg_iv_diff = np.mean([get_atm_vol(eth_surf, t_e) - get_atm_vol(btc_surf, t_b)
                                   for t_b, t_e in common_T])
            print(f"\n  ETH-BTC 平均IV差: {avg_iv_diff:+.1%}")
            if avg_iv_diff > 0.05:
                print(f"  → ETH 波动率持续高于 BTC，ETH 卖方收取更高premium")
        else:
            print("  无共同到期日可直接对比")


if __name__ == "__main__":
    main()
