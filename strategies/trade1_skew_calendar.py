"""
交易1 Sizing分析：BTC Skew Calendar（卖近月恐慌、买远月保护）

Usage:
    ./venv/bin/python strategies/trade1_skew_calendar.py
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from datetime import datetime, timezone
from scipy.stats import norm

from models.vol_surface import build_vol_surface, get_atm_vol, get_skew
from models.svi import SVIParams, svi_implied_vol

# ============================================================
# 参数
# ============================================================
SPOT = 63235.15
RISK_FREE = 0.035  # 3.5% (Fed funds)

# 交易参数
NEAR_EXPIRY_DAYS = 3       # 7/10 到期 (近月)
FAR_EXPIRY_DAYS = 17       # 7/25 到期 (远月，从7/10往后推14d)
NEAR_OTM_PCT = 0.95        # 近月卖5% OTM put
FAR_OTM_PCT = 0.90         # 远月买10% OTM put
NOTIONAL = 100_000          # 假设名义本金 $100k

# SVI曲面数据
DATA_RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_btc_surface():
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    files = sorted(DATA_RAW.glob(f"{today}/bybit_BTC_options*.parquet"))
    opt_df = pd.read_parquet(files[-1])
    opt_df["volume"] = opt_df.get("volume_24h", 0)
    return build_vol_surface(opt_df, "BTC", spot=SPOT, verbose=False, min_options_per_expiry=3)


def bs_price(S, K, T, sigma, option_type="PUT"):
    if T <= 0:
        return max(K - S, 0)
    d1 = (np.log(S / K) + (RISK_FREE + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-RISK_FREE * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def get_otm_iv(surface, T_val, otm_pct):
    """用SVI插值获取OTM put的IV。"""
    k = np.log(otm_pct)  # OTM put log-moneyness
    return float(svi_implied_vol(k, surface.svi_params[T_val]))


def simulate_skew_decay(surface, near_T, far_T, near_K, far_K,
                        skew_decay_scenarios, spot_move_scenarios):
    """
    模拟偏度衰减对Skew Calendar的影响。

    skew_decay_scenarios: 近月偏度从当前值衰减到的目标值列表
    spot_move_scenarios: 标的变动百分比

    偏度衰减通过调整SVI的ρ参数来模拟。
    """
    near_p = surface.svi_params[near_T]
    far_p = surface.svi_params[far_T]

    current_near_skew = get_skew(surface, near_T)

    results = []

    for skew_target in skew_decay_scenarios:
        # 模拟：近月ρ向0衰减（偏度减弱），但保留基本的波动率微笑
        rho_adj = near_p.rho * (skew_target / current_near_skew) if current_near_skew != 0 else 0.1
        rho_adj = np.clip(rho_adj, -0.99, 0.99)

        adj_near_params = SVIParams(
            a=near_p.a, b=near_p.b, rho=rho_adj,
            m=near_p.m, sigma=near_p.sigma, T=near_T,
        )

        for spot_move in spot_move_scenarios:
            S_new = SPOT * (1 + spot_move)

            # 近月腿（我们是short）到期价值
            if spot_move <= -0.05:  # 触发OTM put
                near_payoff = max(near_K - S_new, 0)
            else:
                near_payoff = 0

            # 近月腿收入（用调整后的偏度定价）
            near_iv_adj = float(svi_implied_vol(np.log(near_K/SPOT), adj_near_params))
            near_premium = bs_price(SPOT, near_K, near_T, near_iv_adj, "PUT")

            # 远月腿（我们是long）剩余价值
            far_T_remaining = max(far_T - near_T, 0.001)
            far_iv = float(svi_implied_vol(np.log(far_K/SPOT), far_p))
            far_premium_paid = bs_price(SPOT, far_K, far_T, far_iv, "PUT")

            if spot_move <= -0.10:  # 远月腿也被触发
                far_payoff = max(far_K - S_new, 0)
            else:
                # 远月腿剩余价值（用原IV估算，简化处理）
                far_remaining = bs_price(S_new, far_K, far_T_remaining, far_iv, "PUT")
                far_payoff = far_remaining

            # PnL per contract
            pnl = (near_premium - near_payoff) + (far_payoff - far_premium_paid)
            pnl_pct = pnl / SPOT * 100

            results.append({
                "skew_target": skew_target,
                "spot_move_pct": spot_move * 100,
                "near_premium": near_premium,
                "far_premium_paid": far_premium_paid,
                "near_payoff": near_payoff,
                "far_payoff": far_payoff,
                "pnl_per_contract": pnl,
                "pnl_pct_nominal": pnl_pct,
            })

    return pd.DataFrame(results)


def size_position(near_premium, far_premium, risk_tolerance_pct=2.0, max_notional=1_000_000):
    """
    基于风险预算的仓位sizing。

    风险来源：
    1. 近月腿被触发（spot跌破5% OTM）→ 最大亏损 = strike - spot + 收到的权利金
    2. 远月腿的最大亏损 = 支付的权利金（如果到期虚值）
    """
    # 最大损失场景：spot大幅跌破近月行权价，两腿都亏
    near_K = SPOT * NEAR_OTM_PCT
    far_K = SPOT * FAR_OTM_PCT

    # 近月最大损失（spot归零）= 行权价 - 0 + 收到权利金
    max_loss_per_contract_near = near_K - near_premium

    # 远月最大损失 = 支付的权利金（到期虚值）
    max_loss_per_contract_far = far_premium

    # 组合在极端情况下的最大损失
    worst_case_per_contract = max_loss_per_contract_near + max_loss_per_contract_far

    # 基于风险预算
    risk_budget_usd = risk_tolerance_pct / 100 * max_notional
    contracts = int(risk_budget_usd / worst_case_per_contract)
    actual_notional = contracts * SPOT

    # 按SPOT缩放
    contracts = min(contracts, int(max_notional / SPOT))
    contracts = max(1, contracts)

    actual_risk = contracts * worst_case_per_contract
    actual_risk_pct = actual_risk / (contracts * SPOT) * 100

    return {
        "contracts": contracts,
        "notional_usd": contracts * SPOT,
        "max_loss_usd": actual_risk,
        "max_loss_pct": actual_risk_pct,
        "premium_collected": contracts * near_premium,
        "premium_paid": contracts * far_premium,
        "net_premium": contracts * (near_premium - far_premium),
    }


def main():
    print("=" * 65)
    print("  交易1: BTC Skew Calendar — Alpha & Sizing 分析")
    print(f"  Spot: ${SPOT:,.0f}  |  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print("=" * 65)

    surface = load_btc_surface()

    # 找到对应到期日
    near_T = min(surface.expiries, key=lambda t: abs(t - NEAR_EXPIRY_DAYS/365.25))
    far_T = min(surface.expiries, key=lambda t: abs(t - FAR_EXPIRY_DAYS/365.25))

    near_K = SPOT * NEAR_OTM_PCT
    far_K = SPOT * FAR_OTM_PCT

    print(f"\n  腿1 (Short): BTC {pd.Timestamp.now() + pd.Timedelta(days=near_T*365.25):%m/%d} {near_K:,.0f} Put")
    print(f"    到期: {near_T*365.25:.0f}d  |  行权价: ${near_K:,.0f}  |  OTM: {1-NEAR_OTM_PCT:.0%}")
    print(f"  腿2 (Long):  BTC {pd.Timestamp.now() + pd.Timedelta(days=far_T*365.25):%m/%d} {far_K:,.0f} Put")
    print(f"    到期: {far_T*365.25:.0f}d  |  行权价: ${far_K:,.0f}  |  OTM: {1-FAR_OTM_PCT:.0%}")

    # ---- 定价 ----
    near_iv = get_otm_iv(surface, near_T, NEAR_OTM_PCT)
    far_iv = get_otm_iv(surface, far_T, FAR_OTM_PCT)
    near_premium = bs_price(SPOT, near_K, near_T, near_iv, "PUT")
    far_premium = bs_price(SPOT, far_K, far_T, far_iv, "PUT")

    near_atm = get_atm_vol(surface, near_T)
    far_atm = get_atm_vol(surface, far_T)
    near_skew = get_skew(surface, near_T)
    far_skew = get_skew(surface, far_T)

    print(f"\n  --- 定价 ---")
    print(f"  {'':20s}  {'近月(Short)':>15s}  {'远月(Long)':>15s}")
    print(f"  {'到期':20s}  {near_T*365.25:13.0f}d  {far_T*365.25:13.0f}d")
    print(f"  {'ATM IV':20s}  {near_atm:14.1%}  {far_atm:14.1%}")
    print(f"  {'OTM Put IV':20s}  {near_iv:14.1%}  {far_iv:14.1%}")
    print(f"  {'偏度(RR)':20s}  {near_skew:+14.1%}  {far_skew:+14.1%}")
    print(f"  {'权利金/合约':20s}  ${near_premium:13,.0f}  ${far_premium:13,.0f}")
    print(f"  {'权利金%':20s}  {near_premium/SPOT:14.2%}  {far_premium/SPOT:14.2%}")
    print(f"  {'净权利金':20s}  ${near_premium-far_premium:>13,.0f}")

    # ---- Alpha = 偏度衰减收益 ----
    print(f"\n  --- Alpha 分析: 偏度均值回复 ---")
    print(f"  当前近月偏度: {near_skew:+.1%}")
    print(f"  远月偏度:     {far_skew:+.1%}")
    print(f"  偏度差:       {near_skew-far_skew:+.1%} (目标 → 0)")

    # 模拟偏度从各种极端回归到不同水平
    skew_targets = [0.10, 0.15, 0.20, 0.25, near_skew]
    spot_moves = np.arange(-0.15, 0.10, 0.025)

    sim_df = simulate_skew_decay(surface, near_T, far_T, near_K, far_K,
                                 skew_targets, spot_moves)

    # 按场景展示
    print(f"\n  {'偏度→':>10s}  {'Spot%':>8s}  {'PnL/合约':>10s}  {'PnL%':>8s}  {'判断'}")
    print(f"  {'-'*55}")

    # 只展示有代表性的场景
    key_scenarios = [
        (0.10, 0.0), (0.15, 0.0), (0.20, 0.0),
        (0.15, -0.05), (0.15, -0.10), (0.15, +0.05),
    ]
    for sk_t, sp_m in key_scenarios:
        row = sim_df[(abs(sim_df["skew_target"] - sk_t) < 0.001) &
                     (abs(sim_df["spot_move_pct"] - sp_m*100) < 0.01)]
        if len(row) == 0:
            continue
        r = row.iloc[0]
        pnl = r["pnl_per_contract"]
        pnl_pct = r["pnl_pct_nominal"]
        if pnl > 500:
            j = "🟢 盈利"
        elif pnl > 0:
            j = "🟡 微盈"
        elif pnl > -500:
            j = "🟠 小亏"
        else:
            j = "🔴 亏损"
        print(f"  {sk_t:8.0%}  {sp_m*100:+7.1f}%  ${pnl:9,.0f}  {pnl_pct:+7.2f}%  {j}")

    # ---- Sizing ----
    sizing = size_position(near_premium, far_premium, risk_tolerance_pct=2.0)

    print(f"\n  --- 仓位 Sizing (风险预算: 2% of $1M) ---")
    print(f"  合约数:        {sizing['contracts']}")
    print(f"  名义价值:      ${sizing['notional_usd']:,.0f}")
    print(f"  最大亏损:      ${sizing['max_loss_usd']:,.0f} ({sizing['max_loss_pct']:.1f}% 名义)")
    print(f"  收到权利金:    ${sizing['premium_collected']:,.0f}")
    print(f"  支付权利金:    ${sizing['premium_paid']:,.0f}")
    print(f"  净权利金:      ${sizing['net_premium']:,.0f}")

    # 不同风险预算下的sizing
    print(f"\n  --- 风险预算敏感性 ---")
    print(f"  {'风险预算':>10s}  {'合约数':>8s}  {'名义价值':>12s}  {'最大亏损':>10s}")
    for risk_pct in [1.0, 2.0, 5.0, 10.0]:
        s = size_position(near_premium, far_premium, risk_pct, max_notional=1_000_000)
        print(f"  {risk_pct:8.0%}  {s['contracts']:6d}  ${s['notional_usd']:>10,.0f}  ${s['max_loss_usd']:>8,.0f}")

    # ---- 概率加权预期收益 ----
    print(f"\n  --- 概率加权预期收益 ---")

    # 简化：假设偏度衰减是大概率事件
    scenarios_probs = [
        ("偏度回归到+15%, spot持平", 0.40, 0.15, 0.0),
        ("偏度回归到+20%, spot持平", 0.25, 0.20, 0.0),
        ("偏度维持+36%, spot持平",  0.10, near_skew, 0.0),
        ("偏度回归到+15%, spot跌5%", 0.10, 0.15, -0.05),
        ("偏度回归到+15%, spot跌10%",0.05, 0.15, -0.10),
        ("spot暴跌>15%",             0.05, 0.10, -0.15),
        ("spot大涨>5%",              0.05, 0.20, +0.05),
    ]

    total_ev = 0
    for desc, prob, sk, sp in scenarios_probs:
        row = sim_df[(abs(sim_df["skew_target"] - sk) < 0.001) &
                     (abs(sim_df["spot_move_pct"] - sp*100) < 0.01)]
        if len(row) == 0:
            continue
        pnl_scenario = float(row.iloc[0]["pnl_per_contract"])
        ev_contrib = prob * pnl_scenario
        total_ev += ev_contrib
        print(f"  {desc:35s}  P={prob:.0%}  PnL=${pnl_scenario:>8,.0f}  EV=${ev_contrib:>8,.0f}")

    ev_pct = total_ev / SPOT * 100
    print(f"\n  每合约预期收益: ${total_ev:,.0f} ({ev_pct:.2f}%)")
    print(f"  组合预期收益 (x{sizing['contracts']}合约): ${total_ev*sizing['contracts']:,.0f}")

    # ---- 关键风险提示 ----
    print(f"\n  --- ⚠️ 关键风险 ---")
    print(f"  1. 后天FOMC纪要+CPI是主要催化剂——若超预期鹰派，spot可能大幅波动")
    print(f"  2. 近月short put风险：spot跌破${near_K:,.0f}(-5%)时，损失非线性放大")
    print(f"  3. ETF资金仍在流出（30天-$63.5亿），虽然7/2出现反弹")
    print(f"  4. 偏度不回归风险：如果新的负面催化剂出现，skew可能进一步恶化到-7%~-10%")
    print(f"  5. 流动性风险：Bybit上OTM put的bid/ask spread可能较宽")


if __name__ == "__main__":
    main()
