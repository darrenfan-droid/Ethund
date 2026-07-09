"""
到期日概率分析引擎 —— 跳-扩散蒙特卡洛

对最近到期日的每个期权：
1. 跳-扩散蒙特卡洛模拟 (Merton JD) → ITM概率、期望收益
2. Max Pain 计算 → 做市商最优交割价
3. Gamma Exposure 分布 → 交割日 pin risk
4. 敏感性分析 → spot/IV 变化对每张期权的影响

Usage:
    ./venv/bin/python strategies/expiration_analyzer.py
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.vol_surface import build_vol_surface, get_atm_vol

SPOT = 63235.15
RISK_FREE = 0.035
DATA_RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. 跳-扩散蒙特卡洛
# ============================================================

def merton_jump_diffusion_mc(
    S0: float,
    T: float,
    sigma: float,
    jump_intensity: float = 2.0,
    jump_mean: float = -0.02,
    jump_std: float = 0.05,
    n_paths: int = 100_000,
    n_steps: int = 48,
    seed: int = 42,
):
    """
    Merton Jump-Diffusion 蒙特卡洛。

    dS/S = (μ - λκ)dt + σdW + JdN

    Parameters:
        S0: 当前价格
        T: 到期时间(年)
        sigma: 扩散波动率(年化)
        jump_intensity (λ): 年化跳跃频率
        jump_mean: 跳跃幅度均值 (log-normal jumps)
        jump_std: 跳跃幅度标准差
        n_paths: 模拟路径数
        n_steps: 时间步数
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps

    # 跳跃的期望补偿项 κ = E[e^J - 1]
    kappa = np.exp(jump_mean + jump_std**2 / 2) - 1
    # 漂移(风险中性) μ = r - λκ
    mu = RISK_FREE - jump_intensity * kappa

    # 扩散部分
    S = np.full(n_paths, S0, dtype=np.float64)

    for _ in range(n_steps):
        # 扩散
        dW = rng.normal(0, np.sqrt(dt), n_paths)
        S *= np.exp((mu - sigma**2 / 2) * dt + sigma * dW)

        # 跳跃 (Poisson)
        n_jumps = rng.poisson(jump_intensity * dt, n_paths)
        for j in range(n_paths):
            if n_jumps[j] > 0:
                jump_sizes = rng.normal(jump_mean, jump_std, n_jumps[j])
                S[j] *= np.exp(jump_sizes.sum())

        S = np.maximum(S, 100)  # 价格不下穿到荒谬低

    return S


# ============================================================
# 2. 期权分析
# ============================================================

def analyze_expiration(df, surface, spot, jump_intensity=2.0):
    """分析最近到期日的每个期权。"""
    # 找最近到期日
    df["expiry_dt"] = pd.to_datetime(df["expiry"])
    near = df[df["expiry_dt"] >= datetime.now(timezone.utc)]
    near = near[near["expiry_dt"] == near["expiry_dt"].min()].copy()

    expiry_date = near["expiry_dt"].iloc[0]
    T = (expiry_date - datetime.now(timezone.utc)).total_seconds() / (365.25 * 24 * 3600)

    # ATM IV for the diffusion component
    atm_iv = get_atm_vol(surface, min(surface.expiries, key=lambda t: abs(t - T)))

    print(f"到期日: {expiry_date.strftime('%Y-%m-%d %H:%M')} UTC")
    print(f"剩余: {T*365.25*24:.1f}小时  |  ATM IV: {atm_iv:.1%}")
    print(f"模拟: 100k路径, {int(T*365.25*48)}步, λ={jump_intensity}/年")

    # ---- MC ----
    n_steps = max(4, int(T * 365.25 * 24))
    final_prices = merton_jump_diffusion_mc(
        spot, T, atm_iv,
        jump_intensity=jump_intensity,
        n_steps=n_steps,
        n_paths=50000,
    )

    # ---- 每张期权分析 ----
    results = []
    for _, row in near.sort_values("strike").iterrows():
        K = row["strike"]
        opt_type = row["option_type"]
        mark_iv = row.get("mark_iv", atm_iv)

        # 到期收益
        if opt_type == "CALL":
            payoff = np.maximum(final_prices - K, 0)
        else:
            payoff = np.maximum(K - final_prices, 0)

        itm_prob = (payoff > 0).mean()
        expected_payoff = payoff.mean()
        payoff_std = payoff.std()
        pnl_p90 = np.percentile(payoff, 90)
        pnl_p95 = np.percentile(payoff, 95)
        pnl_p99 = np.percentile(payoff, 99)

        # 当前权利金
        premium = row.get("mark_price") or row.get("last") or 0
        if premium and premium > 0:
            net_pnl = payoff - premium
            profit_prob = (net_pnl > 0).mean()
            expected_net = net_pnl.mean()
        else:
            profit_prob = None
            expected_net = None

        results.append({
            "strike": K,
            "type": opt_type,
            "mark_iv": mark_iv,
            "oi": row.get("open_interest", 0) or 0,
            "volume": row.get("volume_24h", 0) or 0,
            "premium": premium,
            "itm_prob": itm_prob,
            "expected_payoff": expected_payoff,
            "payoff_std": payoff_std,
            "pnl_p99": pnl_p99,
            "profit_prob": profit_prob,
            "expected_net_pnl": expected_net,
        })

    res_df = pd.DataFrame(results)

    # ---- Max Pain ----
    strikes = sorted(res_df["strike"].unique())
    max_pain, pain_curve = compute_max_pain(near, strikes)

    # ---- Gamma Exposure ----
    gex_profile = compute_gex_profile(near, spot, T)

    return {
        "expiry_date": expiry_date,
        "T": T,
        "atm_iv": atm_iv,
        "results": res_df,
        "max_pain": max_pain,
        "pain_curve": pain_curve,
        "gex_profile": gex_profile,
        "final_prices": final_prices,
    }


def compute_max_pain(near_df, strikes):
    """计算 Max Pain：做市商最优交割价。"""
    min_pain = float("inf")
    max_pain_strike = 0
    pain_curve = {}

    for K_test in strikes:
        total_pain = 0
        for _, row in near_df.iterrows():
            oi = row.get("open_interest", 0) or 0
            if row["option_type"] == "CALL":
                pain = max(row["strike"] - K_test, 0) * oi
            else:
                pain = max(K_test - row["strike"], 0) * oi
            total_pain += pain

        pain_curve[K_test] = total_pain
        if total_pain < min_pain:
            min_pain = total_pain
            max_pain_strike = K_test

    return max_pain_strike, pain_curve


def compute_gex_profile(near_df, spot, T):
    """Gamma Exposure 分布。"""
    strikes = sorted(near_df["strike"].unique())
    gex = {}

    for _, row in near_df.iterrows():
        K = row["strike"]
        oi = row.get("open_interest", 0) or 0
        iv = row.get("mark_iv", 0.35)
        if iv is None or np.isnan(iv) or iv == 0:
            continue

        d1 = (np.log(spot / K) + (RISK_FREE + iv**2 / 2) * T) / (iv * np.sqrt(T))
        gamma = norm.pdf(d1) / (spot * iv * np.sqrt(T))

        # Call gamma positive, Put gamma negative for dealers (they're short puts, short calls)
        if row["option_type"] == "CALL":
            gex_contrib = -gamma * oi * spot  # dealer short calls = negative gamma
        else:
            gex_contrib = gamma * oi * spot   # dealer short puts = positive gamma

        gex[K] = gex.get(K, 0) + gex_contrib

    return gex


# ============================================================
# 3. 敏感性分析
# ============================================================

def sensitivity_scan(near_df, spot, atm_iv, T, jump_intensity=2.0):
    """spot 和 IV 变化时每张期权的 ITM 概率变化。"""
    spot_shifts = [-0.05, -0.02, 0, +0.02, +0.05]
    iv_multipliers = [0.8, 1.0, 1.2]

    # 选有 OI 的合约做详细分析
    active = near_df[near_df["open_interest"] > 0].copy()
    if len(active) > 20:
        active = active.nlargest(20, "open_interest")

    sensitivity = []
    for _, row in active.iterrows():
        for sp_shift in spot_shifts:
            S_new = spot * (1 + sp_shift)
            for iv_mult in iv_multipliers:
                iv_new = atm_iv * iv_mult
                n_steps = max(4, int(T * 365.25 * 48))
                final = merton_jump_diffusion_mc(
                    S_new, T, iv_new, jump_intensity, n_steps=n_steps, n_paths=10000, seed=123
                )

                K = row["strike"]
                if row["option_type"] == "CALL":
                    payoff = np.maximum(final - K, 0)
                else:
                    payoff = np.maximum(K - final, 0)

                sensitivity.append({
                    "strike": K, "type": row["option_type"],
                    "spot_shift": sp_shift, "iv_mult": iv_mult,
                    "new_spot": S_new, "new_iv": iv_new,
                    "itm_prob": float((payoff > 0).mean()),
                    "expected_payoff": float(payoff.mean()),
                })

    return pd.DataFrame(sensitivity)


# ============================================================
# 4. 可视化 & 报告
# ============================================================

def plot_and_report(analysis, sensitivity_df=None):
    res = analysis["results"]
    expiry = analysis["expiry_date"]
    T = analysis["T"]

    print(f"\n{'='*70}")
    print(f"  📊 {expiry.strftime('%Y-%m-%d')} 交割分析  |  Spot: ${SPOT:,.0f}  |  剩余: {T*365.25*24:.1f}h")
    print(f"{'='*70}")

    # ---- 概率表格 ----
    print(f"\n  {'Strike':>7s}  {'Type':>5s}  {'IV':>7s}  {'ITM%':>7s}  {'E[Payoff]':>9s}  {'P99':>8s}  {'OI':>7s}  {'Vol':>7s}")
    print(f"  {'-'*65}")
    for _, r in res.iterrows():
        premium_str = f"${r['premium']:,.0f}" if r['premium'] and r['premium'] > 0 else "-"
        oi_str = f"{r['oi']:.0f}" if r['oi'] > 0 else "-"
        print(f"  {r['strike']:7.0f}  {r['type']:>5s}  {r['mark_iv']:6.1%}  {r['itm_prob']:6.1%}  ${r['expected_payoff']:>7,.0f}  ${r['pnl_p99']:>7,.0f}  {oi_str:>7s}  {r['volume']:>7.0f}")

    # ---- Max Pain ----
    print(f"\n  🔴 Max Pain: ${analysis['max_pain']:,.0f}  (做市商最优交割价)")
    print(f"     当前spot距Max Pain: {(SPOT-analysis['max_pain'])/SPOT*100:+.1f}%")

    # ---- 关键概率 ----
    near_puts = res[(res["type"]=="PUT") & (res["strike"]>=SPOT*0.9) & (res["strike"]<=SPOT*1.02)]
    near_calls = res[(res["type"]=="CALL") & (res["strike"]>=SPOT*0.98) & (res["strike"]<=SPOT*1.1)]

    print(f"\n  --- 近价期权概率 ---")
    for _, r in pd.concat([near_puts, near_calls]).sort_values("strike").iterrows():
        prob_bar = "█" * int(r["itm_prob"] * 40)
        print(f"  {r['strike']:7.0f} {r['type']:>5s}  ITM={r['itm_prob']:5.1%}  {prob_bar}")

    # ======== 五面板图 ========
    fig, axes = plt.subplots(2, 3, figsize=(22, 14))

    # 面板1: 价格分布 + ITM 概率
    ax = axes[0, 0]
    prices = analysis["final_prices"]
    ax.hist(prices, bins=100, density=True, alpha=0.7, color="#2196F3", edgecolor="white")
    ax.axvline(SPOT, color="black", linewidth=2, linestyle="--", label=f"Spot ${SPOT:,.0f}")

    # 标注关键 strike
    key_strikes = res[res["oi"] > 10].nlargest(6, "oi")["strike"].values
    colors_k = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(key_strikes)))
    for K, c in zip(key_strikes, colors_k):
        ax.axvline(K, color=c, linewidth=1.5, alpha=0.7, linestyle=":")
        prob = float(res[res["strike"]==K]["itm_prob"].iloc[0])
        oi = float(res[res["strike"]==K]["oi"].iloc[0])
        ax.annotate(f"${K/1000:.0f}K\nITM:{prob:.0%}\nOI:{oi:.0f}",
                   (K, ax.get_ylim()[1]*0.85), fontsize=6, color=c, ha="center")

    ax.set_xlabel("BTC Price at Expiry")
    ax.set_ylabel("Probability Density")
    ax.set_title(f"Price Distribution at Expiry ({expiry.strftime('%m/%d')})", fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_xlim(SPOT * 0.85, SPOT * 1.15)

    # 面板2: Max Pain Curve
    ax = axes[0, 1]
    pain = analysis["pain_curve"]
    ks = sorted(pain.keys())
    ax.plot(ks, [pain[k]/1e6 for k in ks], "o-", color="#F44336", linewidth=2, markersize=4)
    ax.axvline(analysis["max_pain"], color="black", linestyle="--", linewidth=2,
               label=f"Max Pain ${analysis['max_pain']:,.0f}")
    ax.axvline(SPOT, color="#4CAF50", linestyle="--", linewidth=1.5,
               label=f"Spot ${SPOT:,.0f}")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Total Pain ($M)")
    ax.set_title("Max Pain Analysis", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    # 面板3: Gamma Exposure Profile
    ax = axes[0, 2]
    gex = analysis["gex_profile"]
    if gex:
        gex_ks = sorted(gex.keys())
        gex_vals = [gex[k] / 1e6 for k in gex_ks]
        colors_gex = ["#4CAF50" if v > 0 else "#F44336" for v in gex_vals]
        ax.bar(gex_ks, gex_vals, width=400, color=colors_gex, alpha=0.8)
        ax.axvline(SPOT, color="black", linestyle="--", linewidth=1)
        ax.axhline(0, color="black", linewidth=0.5)
        # 标注翻转点
        for i in range(1, len(gex_vals)):
            if gex_vals[i-1] > 0 and gex_vals[i] < 0:
                flip_k = gex_ks[i]
                ax.annotate(f"Gamma Flip\n${flip_k:,.0f}", (flip_k, 0),
                           textcoords="offset points", xytext=(0,-25), fontsize=9,
                           ha="center", color="red", fontweight="bold")
        ax.set_xlabel("Strike")
        ax.set_ylabel("Dealer Gamma Exposure ($M)")
        ax.set_title("Gamma Exposure Profile", fontweight="bold")
        ax.grid(True, alpha=0.2, axis="y")

    # 面板4: 概率热力图 (Strike × Spot Shift)
    if sensitivity_df is not None and len(sensitivity_df) > 0:
        ax = axes[1, 0]
        # 只展示 IV=1.0 时各spot shift下的ITM概率
        iv1 = sensitivity_df[sensitivity_df["iv_mult"] == 1.0]
        pivot = iv1.pivot_table(values="itm_prob", index="strike", columns="spot_shift", aggfunc="first")
        pivot = pivot.sort_index()
        im = ax.imshow(pivot.values * 100, cmap="RdYlGn", aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{x*100:+.0f}%" for x in pivot.columns], rotation=45)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"${k/1000:.0f}K" for k in pivot.index])
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j] * 100
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6,
                       color="black" if 20 < val < 80 else "white")
        plt.colorbar(im, ax=ax, label="ITM Probability %")
        ax.set_xlabel("Spot Shift")
        ax.set_ylabel("Strike")
        ax.set_title("ITM Probability Sensitivity to Spot", fontweight="bold")

    # 面板5: IV 敏感性 (spot固定，变IV)
    if sensitivity_df is not None and len(sensitivity_df) > 0:
        ax = axes[1, 1]
        sp0 = sensitivity_df[sensitivity_df["spot_shift"] == 0]
        # 选几个关键strike
        key = sp0[sp0["strike"].isin([57000, 59000, 61000, 63000, 65000])]
        for K in key["strike"].unique():
            sub = key[key["strike"] == K]
            opt_type = sub["type"].iloc[0]
            ax.plot(sub["iv_mult"] * analysis["atm_iv"] * 100, sub["itm_prob"] * 100,
                   "o-", linewidth=2, label=f"${K/1000:.0f}K {opt_type}")
        ax.set_xlabel("Implied Volatility (%)")
        ax.set_ylabel("ITM Probability (%)")
        ax.set_title("ITM Prob vs IV (Spot constant)", fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    # 面板6: OI分布 + 关键统计
    ax = axes[1, 2]
    calls = res[res["type"] == "CALL"]
    puts = res[res["type"] == "PUT"]
    ax.bar(calls["strike"], calls["oi"], width=400, color="#2196F3", alpha=0.6, label="Call OI")
    ax.bar(puts["strike"], -puts["oi"], width=400, color="#F44336", alpha=0.6, label="Put OI")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(SPOT, color="black", linestyle="--", linewidth=1.5, label=f"Spot ${SPOT:,.0f}")
    ax.axvline(analysis["max_pain"], color="#FF9800", linestyle="--", linewidth=1.5,
               label=f"Max Pain ${analysis['max_pain']:,.0f}")

    # 标注总 OI
    total_call_oi = calls["oi"].sum()
    total_put_oi = puts["oi"].sum()
    call_notional = (calls["strike"] * calls["oi"]).sum()
    put_notional = (puts["strike"] * puts["oi"]).sum()

    ax.set_xlabel("Strike")
    ax.set_ylabel("Open Interest")
    ax.set_title(f"OI Distribution\nCall OI: {total_call_oi:,.0f} | Put OI: {total_put_oi:,.0f}", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2, axis="y")

    plt.suptitle(f"BTC Options Expiration Analysis — {expiry.strftime('%Y-%m-%d')}  |  Spot: ${SPOT:,.0f}  |  ATM IV: {analysis['atm_iv']:.1%}",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = OUT_DIR / "expiration_analysis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n  图表: {out}")


def main():
    # 加载数据
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    files = sorted(DATA_RAW.glob(f"{today}/bybit_BTC_options*.parquet"))
    opt_df = pd.read_parquet(files[-1])
    opt_df["volume"] = opt_df.get("volume_24h", 0)
    surface = build_vol_surface(opt_df, "BTC", spot=SPOT, verbose=False, min_options_per_expiry=3)

    # 分析
    analysis = analyze_expiration(opt_df, surface, SPOT, jump_intensity=3.0)

    # 敏感性扫描
    near = opt_df.copy()
    near["expiry_dt"] = pd.to_datetime(near["expiry"])
    near_exp = near[near["expiry_dt"] >= datetime.now(timezone.utc)]
    near_expiry = near_exp[near_exp["expiry_dt"] == near_exp["expiry_dt"].min()]
    sensitivity = sensitivity_scan(near_expiry, SPOT, analysis["atm_iv"], analysis["T"])

    # 报告
    plot_and_report(analysis, sensitivity)


if __name__ == "__main__":
    main()
