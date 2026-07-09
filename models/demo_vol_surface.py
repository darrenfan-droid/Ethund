"""
波动率曲面建模全链路演示。

用模拟数据（不需要 Deribit API 在线）跑通:
    SVI 拟合 → 贝叶斯推断 → 曲面构建 → 可视化

Usage:
    ./venv/bin/python models/demo_vol_surface.py
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 项目路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.svi import (
    SVIParams, svi_implied_vol, svi_total_variance,
    fit_svi_ls, check_butterfly_arbitrage,
)
from models.bayesian_svi import fit_svi_bayesian, posterior_predictive_iv
from models.vol_surface import build_vol_surface, interpolate_iv_grid


# ============================================================
# 1. 生成模拟期权链数据
# ============================================================

def generate_synthetic_options(
    spot: float = 65000,
    expiries_days: list = None,
    n_strikes: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """生成带真实特征的模拟 BTC 期权链。"""
    if expiries_days is None:
        expiries_days = [1, 3, 7, 14, 30, 60, 90, 180, 365]

    rng = np.random.default_rng(seed)
    rows = []
    base_atm_iv = 0.65   # 65% ATM vol (BTC typical)
    skew_strength = -0.15  # 负偏 (OTM puts 比 OTM calls 贵)
    term_structure_slope = -0.02  # 近月 vol 略高于远月 (backwardation typical)

    now = pd.Timestamp.now(tz="UTC")
    for days in expiries_days:
        T = days / 365.25
        atm_iv = base_atm_iv + term_structure_slope * np.log(max(T * 365, 1))
        F = spot * 1.0001   # 轻微 contango
        expiry = (now + pd.Timedelta(days=days)).normalize()

        # strike 范围: 50% ~ 200% of spot
        strikes = np.linspace(F * 0.5, F * 2.0, n_strikes)

        for K in strikes:
            k = np.log(K / F)

            # 模拟微笑
            smile = 0.02 * k**2     # 曲率
            skew = skew_strength * k  # 偏度
            iv_true = atm_iv + skew + smile

            # 加噪声 + bid/ask spread
            iv_mark = iv_true + rng.normal(0, 0.008)
            bid_iv = iv_mark - abs(rng.normal(0.005, 0.002))
            ask_iv = iv_mark + abs(rng.normal(0.005, 0.002))

            opt_type = "CALL" if K >= F * 0.95 else rng.choice(["CALL", "PUT"], p=[0.4, 0.6])

            # 深度 OTM IV 不正常舍弃一些
            if abs(k) > 1.8 and rng.random() < 0.3:
                continue

            rows.append({
                "symbol": f"BTC-{expiry.strftime('%d%b%y').upper()}-{int(K)}-{opt_type[0]}",
                "currency": "BTC",
                "expiry": expiry,
                "strike": K,
                "option_type": opt_type,
                "mark_iv": max(iv_mark, 0.05),
                "bid_iv": max(bid_iv, 0.03),
                "ask_iv": max(ask_iv, 0.07),
                "delta": rng.uniform(-1, 1),
                "gamma": rng.uniform(0, 0.01),
                "theta": rng.uniform(-50, 0),
                "vega": rng.uniform(0, 100),
                "open_interest": rng.lognormal(3, 1.5),
                "volume": rng.lognormal(1, 1.5),
                "underlying_price": spot + rng.normal(0, 50),
            })

    df = pd.DataFrame(rows)
    print(f"生成模拟数据: {len(df)} 条记录, {df['expiry'].nunique()} 个到期日")
    return df


# ============================================================
# 2. 运行全链路
# ============================================================

def main():
    output_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- 生成数据 ----
    print("=" * 60)
    print("Step 1: 生成模拟期权链")
    df = generate_synthetic_options(spot=65000)
    print(f"  Strike 范围: {df['strike'].min():.0f} - {df['strike'].max():.0f}")
    print(f"  IV 范围: {df['mark_iv'].min():.1%} - {df['mark_iv'].max():.1%}")
    print()

    # ---- 经典 SVI 拟合 ----
    print("=" * 60)
    print("Step 2: 经典 SVI 拟合（每到期日）")
    surface = build_vol_surface(df, currency="BTC", spot=65000, verbose=True)
    print()

    # 打印各到期日参数
    print(f"{'T_days':>8s}  {'a':>8s}  {'b':>8s}  {'ρ':>8s}  {'m':>8s}  {'σ':>8s}  {'ATM IV':>8s}  {'ArbFree'}")
    print("-" * 85)
    for T_val in surface.expiries:
        p = surface.svi_params[T_val]
        atm = svi_implied_vol(0.0, p)
        arb = surface.fit_info[T_val]["arbitrage"]["butterfly_free"]
        print(f"{T_val*365.25:8.1f}  {p.a:8.4f}  {p.b:8.4f}  {p.rho:8.3f}  {p.m:8.3f}  {p.sigma:8.3f}  {atm:8.1%}  {'✓' if arb else '✗'}")
    print()

    # ---- 贝叶斯 SVI (对 30 天到期日) ----
    print("=" * 60)
    print("Step 3: 贝叶斯 SVI 推断 (30d 到期日)")

    # 找到 30 天附近的到期日
    target_T = 30 / 365.25
    closest_T = min(surface.expiries, key=lambda t: abs(t - target_T))
    print(f"  选定到期日: T={closest_T*365.25:.0f}d")

    # 提取该到期日的原始数据
    exp_sub = df[np.abs(
        (pd.to_datetime(df["expiry"]) - pd.Timestamp.now(tz="UTC")).dt.total_seconds() / (365.25*24*3600)
        - closest_T
    ) < 0.001]

    if len(exp_sub) == 0:
        # fallback
        exp_sub = df.copy()
        exp_sub["T"] = (pd.to_datetime(df["expiry"]) - pd.Timestamp.now(tz="UTC")).dt.total_seconds() / (365.25*24*3600)
        exp_sub = exp_sub.iloc[(exp_sub["T"] - closest_T).abs().argsort()[:30]]

    k_obs = np.log(exp_sub["strike"].values / 65000)
    w_obs = exp_sub["mark_iv"].values ** 2 * closest_T

    bayes_fit = fit_svi_bayesian(
        k_obs, w_obs, closest_T,
        draws=1000, tune=500, chains=2,
        verbose=True,
    )

    print(f"\n  贝叶斯后验 vs 经典拟合:")
    classic_p = surface.svi_params[closest_T]
    for param in ["a", "b", "rho", "m", "sigma"]:
        c_val = getattr(classic_p, param)
        b_mean = getattr(bayes_fit.params_mean, param)
        b_std = bayes_fit.params_std[param]
        print(f"    {param:5s}:  经典={c_val:.4f}  贝叶斯={b_mean:.4f} ± {b_std:.4f}")
    print(f"  R-hat max = {bayes_fit.r_hat_max:.4f}")
    if bayes_fit.waic is not None:
        print(f"  WAIC = {bayes_fit.waic:.2f}")
    print()

    # ---- 后验预测 ----
    k_grid = np.linspace(-2, 2, 100)
    pp = posterior_predictive_iv(bayes_fit, k_grid, n_samples=500)

    # ---- 曲面插值 ----
    print("=" * 60)
    print("Step 4: 全曲面插值")
    T_grid = np.linspace(surface.expiries[0], surface.expiries[-1], 30)
    K_mesh, T_mesh, IV_mesh = interpolate_iv_grid(surface, T_grid=T_grid, n_k=60)
    print(f"  网格: {K_mesh.shape[0]} T × {K_mesh.shape[1]} k")
    print()

    # ---- 绑图 ----
    print("=" * 60)
    print("Step 5: 生成图表")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 图 1: SVI 切片拟合
    ax = axes[0, 0]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(surface.expiries)))
    for i, T_val in enumerate(surface.expiries):
        sub = df.copy()
        sub["T"] = (pd.to_datetime(sub["expiry"]) - pd.Timestamp.now(tz="UTC")).dt.total_seconds() / (365.25*24*3600)
        sub = sub[np.abs(sub["T"] - T_val) < 0.002]
        if len(sub) > 0:
            k_vals = np.log(sub["strike"].values / 65000)
            ax.scatter(k_vals, sub["mark_iv"].values, s=5, color=colors[i], alpha=0.6)

        k_smooth = np.linspace(-2, 2, 200)
        iv_smooth = svi_implied_vol(k_smooth, surface.svi_params[T_val])
        ax.plot(k_smooth, iv_smooth, color=colors[i],
                label=f"{T_val*365.25:.0f}d", linewidth=1.5)

    ax.axvline(0, color="black", linestyle="--", alpha=0.3)
    ax.set_xlabel("Log-Moneyness k = log(K/F)")
    ax.set_ylabel("Implied Volatility")
    ax.set_title("SVI Fits Per Expiry")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_ylim(0.3, 1.1)
    ax.grid(True, alpha=0.3)

    # 图 2: 3D 曲面
    ax = axes[0, 1]
    T_days = T_mesh * 365.25
    cont = ax.contourf(T_days, K_mesh, IV_mesh, levels=30, cmap="viridis")
    plt.colorbar(cont, ax=ax, label="IV")
    ax.set_xlabel("Days to Expiry")
    ax.set_ylabel("Log-Moneyness k")
    ax.set_title("Volatility Surface")
    ax.axhline(0, color="white", linestyle="--", alpha=0.5)

    # 图 3: 贝叶斯后验预测带
    ax = axes[1, 0]
    ax.fill_between(k_grid, pp["iv_lower"], pp["iv_upper"], alpha=0.3, color="C0", label="90% CI")
    ax.plot(k_grid, pp["iv_mean"], "C0", linewidth=2, label="Posterior mean")
    # 叠加经典拟合
    iv_classic = svi_implied_vol(k_grid, surface.svi_params[closest_T])
    ax.plot(k_grid, iv_classic, "C1--", linewidth=2, label="Classic LS fit")
    ax.scatter(k_obs, np.sqrt(np.maximum(w_obs, 0) / closest_T),
               s=15, color="black", alpha=0.5, zorder=5, label="Observations")
    ax.set_xlabel("Log-Moneyness k")
    ax.set_ylabel("Implied Volatility")
    ax.set_title(f"Bayesian vs Classic SVI  (T≈{closest_T*365.25:.0f}d)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 图 4: ATM Term Structure
    ax = axes[1, 1]
    atm_ivs = [svi_implied_vol(0.0, surface.svi_params[t]) for t in surface.expiries]
    ax.plot([t * 365.25 for t in surface.expiries], atm_ivs, "o-", color="C0", markersize=6)
    ax.set_xlabel("Days to Expiry")
    ax.set_ylabel("ATM Implied Volatility")
    ax.set_title("ATM Vol Term Structure")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / "vol_surface_demo.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  图表已保存: {out_path}")

    # ---- 保存曲面参数 ----
    params_df = pd.DataFrame([
        {
            "T_days": T_val * 365.25,
            **{k: getattr(surface.svi_params[T_val], k) for k in ["a", "b", "rho", "m", "sigma"]},
            "atm_iv": svi_implied_vol(0.0, surface.svi_params[T_val]),
            "arb_free": surface.fit_info[T_val]["arbitrage"]["butterfly_free"],
        }
        for T_val in surface.expiries
    ])
    params_path = output_dir / "svi_params.csv"
    params_df.to_csv(params_path, index=False)
    print(f"  参数已保存: {params_path}")

    print("\n" + "=" * 60)
    print("全链路演示完成!")
    return surface, bayes_fit


if __name__ == "__main__":
    main()
