"""
SVI (Stochastic Volatility Inspired) 参数化与拟合。

Gatheral (2004) 的原始 SVI 参数化：
    w(k) = a + b * (ρ*(k-m) + sqrt((k-m)² + σ²))

其中:
    w(k) = σ²_implied * T  (total implied variance)
    k    = log(K/F)         (log-forward-moneyness)
    θ    = {a, b, ρ, m, σ}

无套利约束:
    - b > 0, σ > 0, |ρ| < 1
    - Butterfly arbitrage: b * (1+|ρ|) < 2  (Roger Lee 矩公式)
    - Calendar spread: w(k,T) 必须关于 T 单调递增

典型用途：
    - 期权链 → 每到期日拟合一条 SVI 曲线 → 插值/外推构建完整曲面
    - Bayesian SVI: 用先验 + MCMC 得到参数后验分布，量化拟合不确定性
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, Bounds
from scipy.interpolate import PchipInterpolator
from dataclasses import dataclass
from typing import Optional, Tuple


# ============================================================
# 1. SVI 参数化核心
# ============================================================

@dataclass
class SVIParams:
    """SVI 参数集。"""
    a: float        # 整体方差水平
    b: float        # 微笑斜率强度
    rho: float      # 偏度 (-1..1)
    m: float        # 微笑水平位移
    sigma: float    # 微笑曲率 (ATM 平滑度)
    T: float        # 到期时间（年化）


def svi_total_variance(k: np.ndarray | float, params: SVIParams) -> np.ndarray | float:
    """计算 SVI total implied variance w(k) = σ²_implied * T。"""
    k = np.asarray(k)
    d = np.sqrt((k - params.m) ** 2 + params.sigma ** 2)
    return params.a + params.b * (params.rho * (k - params.m) + d)


def svi_implied_vol(k: np.ndarray | float, params: SVIParams) -> np.ndarray | float:
    """从 SVI total variance 反算 implied volatility。"""
    w = svi_total_variance(k, params)
    # 确保非负
    w = np.maximum(w, 0)
    return np.sqrt(w / params.T)


def svi_dw_dk(k: np.ndarray, params: SVIParams) -> np.ndarray:
    """总方差的 1 阶导 ∂w/∂k —— 用于 butterfly 判定。"""
    d = np.sqrt((k - params.m) ** 2 + params.sigma ** 2)
    return params.b * (params.rho + (k - params.m) / d)


def svi_d2w_dk2(k: np.ndarray, params: SVIParams) -> np.ndarray:
    """总方差的 2 阶导 ∂²w/∂k² —— 正值为 butterfly 无套利。"""
    d = np.sqrt((k - params.m) ** 2 + params.sigma ** 2)
    return params.b * params.sigma ** 2 / d ** 3


# ============================================================
# 2. 无套利约束检验
# ============================================================

def check_butterfly_arbitrage(params: SVIParams, k_range: Tuple[float, float] = (-3, 3)) -> dict:
    """
    检验 butterfly arbitrage。
    
    条件:
    1. b * (1 + |ρ|) < 2  (全局必要条件)
    2. ∂²w/∂k² ≥ 0 对于所有 k (充分条件)
    3. g(k) = (1 - k*w'/(2w))² - w'/4 * (1/w + 1/4) + w''/2 ≥ 0
    """
    results = {
        "butterfly_free": True,
        "warnings": [],
        "min_d2w": None,
        "lee_bound_ok": True,
    }

    # Lee 矩公式
    lee_bound = params.b * (1 + abs(params.rho))
    if lee_bound >= 2:
        results["butterfly_free"] = False
        results["lee_bound_ok"] = False
        results["warnings"].append(f"Lee bound violated: b*(1+|ρ|)={lee_bound:.3f} >= 2")

    # 在 k 范围上检查 ∂²w/∂k²
    ks = np.linspace(k_range[0], k_range[1], 200)
    d2w = svi_d2w_dk2(ks, params)
    results["min_d2w"] = float(np.min(d2w))
    if np.min(d2w) < -1e-8:
        results["butterfly_free"] = False
        results["warnings"].append(f"d²w/dk² negative at some k (min={np.min(d2w):.6f})")

    # 完整 g(k) 检验
    w = svi_total_variance(ks, params)
    dw = svi_dw_dk(ks, params)
    term1 = (1 - ks * dw / (2 * w)) ** 2
    term2 = dw ** 2 / 4 * (1 / w + 1 / 4)
    term3 = d2w / 2
    gk = term1 - term2 + term3
    if np.min(gk) < -1e-8:
        results["butterfly_free"] = False
        results["warnings"].append(f"g(k) negative at some k (min={np.min(gk):.6f})")

    return results


# ============================================================
# 3. 最小二乘拟合 (Frequentist baseline)
# ============================================================

def fit_svi_ls(
    log_moneyness: np.ndarray,
    total_variance: np.ndarray,
    T: float,
    weights: Optional[np.ndarray] = None,
    verbose: bool = False,
) -> Tuple[SVIParams, dict]:
    """
    最小二乘拟合 SVI 参数。

    Args:
        log_moneyness: 对数远期价值 k = log(K/F)
        total_variance: 观测到的总隐含方差 w = σ²_implied * T
        T: 到期时间（年化）
        weights: 每个观测点的权重（可选，默认等权）

    Returns:
        (params, fit_info)
    """
    n = len(log_moneyness)
    if weights is None:
        weights = np.ones(n)
    weights = np.asarray(weights)

    # 初始猜测: 启发式
    atm_idx = np.argmin(np.abs(log_moneyness))
    a0 = total_variance[atm_idx] * 0.5
    b0 = np.std(total_variance) * 2
    rho0 = np.sign(np.mean(log_moneyness * total_variance)) * 0.3
    m0 = 0.0
    sigma0 = 0.3

    def loss(x):
        a, b, rho, m, sig = x
        params = SVIParams(a=a, b=b, rho=rho, m=m, sigma=sig, T=T)
        w_pred = svi_total_variance(log_moneyness, params)
        return np.sum(weights * (total_variance - w_pred) ** 2)

    # 边界
    bounds = Bounds(
        [-1,    1e-6, -0.999, -2.0, 1e-6],    # lower: a, b, ρ, m, σ
        [10,    5.0,   0.999,  2.0, 5.0],      # upper
    )

    results = []
    # 多起点优化
    for seed_idx, (a0_i, rho0_i) in enumerate([
        (a0, 0.0), (a0, -0.5), (a0, 0.5), (a0 * 1.5, 0.0)
    ]):
        x0 = [a0_i, b0, rho0_i, m0, sigma0]
        res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 5000})
        if res.success:
            results.append((res.fun, res.x))

        # 也试下 Nelder-Mead（无梯度，有时更稳）
        res_nm = minimize(loss, x0, method="Nelder-Mead",
                          options={"maxiter": 10000, "xatol": 1e-8})
        results.append((res_nm.fun, res_nm.x))

    if not results:
        raise RuntimeError("SVI 拟合失败: 所有优化起点都不收敛")

    results.sort(key=lambda x: x[0])
    best_loss, best_x = results[0]
    a, b, rho, m, sig = best_x

    params = SVIParams(a=float(a), b=float(b), rho=float(rho),
                       m=float(m), sigma=float(sig), T=T)

    # 无套利检验
    arb = check_butterfly_arbitrage(params)

    fit_info = {
        "loss": float(best_loss),
        "rmse": float(np.sqrt(best_loss / n)),
        "n_points": n,
        "arbitrage": arb,
    }

    if verbose:
        print(f"SVI fit: a={a:.4f} b={b:.4f} ρ={rho:.3f} m={m:.3f} σ={sig:.3f}  "
              f"RMSE={fit_info['rmse']:.6f}  arb_free={arb['butterfly_free']}")

    return params, fit_info


# ============================================================
# 4. 实用工具
# ============================================================

def forward_price(S: float, r: float, q: float, T: float) -> float:
    """远期价格 F = S * exp((r-q)*T)。"""
    return S * np.exp((r - q) * T)


def log_moneyness_from_strikes(strikes: np.ndarray, F: float) -> np.ndarray:
    """k = log(K/F)。"""
    return np.log(np.asarray(strikes) / F)


def total_variance_from_iv(iv: np.ndarray, T: float) -> np.ndarray:
    """w = σ²_IV * T。"""
    iv = np.asarray(iv)
    return iv ** 2 * T


def implied_vol_from_w(w: np.ndarray, T: float) -> np.ndarray:
    """σ_IV = sqrt(w/T)。"""
    return np.sqrt(np.maximum(w, 0) / T)
