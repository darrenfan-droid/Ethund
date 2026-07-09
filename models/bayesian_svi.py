"""
贝叶斯 SVI 参数推断。

用 PyMC 对 SVI 参数做 MCMC 采样，得到参数后验分布，
而不只是点估计。这让你能够：
    1. 量化参数不确定性（后验标准差）
    2. 传播不确定性到隐含波动率预测
    3. 对稀疏/噪声大的到期切片做更稳健的拟合
    4. 利用先验约束来抑制过拟合（远近月一视同仁）
"""

from __future__ import annotations

import numpy as np
import pymc as pm
import arviz as az
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass, field

from .svi import SVIParams, svi_total_variance


@dataclass
class BayesianSVIFit:
    """贝叶斯 SVI 拟合结果。"""
    params_mean: SVIParams          # 后验均值参数
    params_std: Dict[str, float]    # 各参数后验标准差
    trace: az.InferenceData         # 完整 MCMC trace
    summary: pd.DataFrame | None = None  # arviz summary
    waic: float | None = None       # WAIC 信息准则
    r_hat_max: float = 1.0          # 最大 R-hat (收敛诊断)


def fit_svi_bayesian(
    log_moneyness: np.ndarray,
    total_variance: np.ndarray,
    T: float,
    iv_std: Optional[np.ndarray] = None,
    draws: int = 2000,
    tune: int = 1000,
    chains: int = 2,
    cores: int = 1,
    target_accept: float = 0.9,
    prior_scale: float = 1.0,
    verbose: bool = True,
) -> BayesianSVIFit:
    """
    用 PyMC MCMC 拟合 SVI 参数。

    Args:
        log_moneyness: k = log(K/F)
        total_variance: w = σ²_IV * T
        T: 到期时间
        iv_std: 每个观测 IV 的估计标准差（可选，用于异方差建模）
        draws: 每条链的采样数
        tune: 每条链的 warmup 步数
        chains: 链数
        cores: 并行核心数
        target_accept: NUTS target acceptance rate
        prior_scale: 先验缩放因子 (>1 放宽先验, <1 收紧)

    Returns:
        BayesianSVIFit
    """
    n = len(log_moneyness)
    k = np.asarray(log_moneyness, dtype=np.float64)
    w_obs = np.asarray(total_variance, dtype=np.float64)

    if iv_std is None:
        # 默认: 假设 IV 有 0.5% 绝对误差
        sigma_noise = 0.005 ** 2 * T
        w_std = np.full(n, np.sqrt(sigma_noise))
    else:
        w_std = 2.0 * np.asarray(iv_std) * np.sqrt(T) * np.asarray(w_obs) / (
            np.asarray(total_variance) / T + 1e-8
        )  # 近似 delta method

    with pm.Model() as model:
        # ---- 先验 ----
        # a: 整体方差水平, 通常 ~ 0.01-1.0
        a = pm.HalfNormal("a", sigma=0.5 * prior_scale)

        # b: 微笑强度, 通常 ~ 0.05-0.5
        b = pm.HalfNormal("b", sigma=0.3 * prior_scale)

        # ρ: 偏度, 先验 near 0
        rho = pm.Normal("rho", mu=0, sigma=0.5)
        rho_constrained = pm.Deterministic("rho_c", pm.math.clip(rho, -0.99, 0.99))

        # m: 水平位移
        m = pm.Normal("m", mu=0, sigma=0.5 * prior_scale)

        # σ: 曲率
        sigma_svi = pm.HalfNormal("sigma_svi", sigma=0.3 * prior_scale)

        # 观测噪声
        noise = pm.HalfNormal("noise", sigma=0.001 * prior_scale)

        # ---- 模型 ----
        d = pm.math.sqrt((k - m) ** 2 + sigma_svi ** 2)
        w_pred = a + b * (rho_constrained * (k - m) + d)

        # ---- 似然 ----
        pm.Normal("w_likelihood", mu=w_pred, sigma=noise, observed=w_obs)

        # ---- 采样 ----
        if verbose:
            print(f"Sampling: {draws} draws x {chains} chains x {tune} tune...")

        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            return_inferencedata=True,
            progressbar=verbose,
        )

    # ---- 提取结果 ----
    summary = az.summary(trace, var_names=["a", "b", "rho_c", "m", "sigma_svi"], round_to=4)

    params_mean = SVIParams(
        a=float(summary.loc["a", "mean"]),
        b=float(summary.loc["b", "mean"]),
        rho=float(summary.loc["rho_c", "mean"]),
        m=float(summary.loc["m", "mean"]),
        sigma=float(summary.loc["sigma_svi", "mean"]),
        T=T,
    )

    params_std = {
        "a": float(summary.loc["a", "sd"]),
        "b": float(summary.loc["b", "sd"]),
        "rho": float(summary.loc["rho_c", "sd"]),
        "m": float(summary.loc["m", "sd"]),
        "sigma": float(summary.loc["sigma_svi", "sd"]),
    }

    # R-hat
    r_hat_values = [
        float(summary.loc[p, "r_hat"])
        for p in ["a", "b", "rho_c", "m", "sigma_svi"]
        if p in summary.index
    ]
    r_hat_max = max(r_hat_values) if r_hat_values else 1.0

    # WAIC
    try:
        waic_val = az.waic(trace).waic
    except Exception:
        waic_val = None

    return BayesianSVIFit(
        params_mean=params_mean,
        params_std=params_std,
        trace=trace,
        summary=summary,
        waic=waic_val,
        r_hat_max=r_hat_max,
    )


def posterior_predictive_iv(
    fit: BayesianSVIFit,
    k_grid: np.ndarray,
    n_samples: int = 500,
) -> dict:
    """
    从后验分布抽取 IV 预测的样本。

    Returns:
        dict with:
            k_grid, iv_mean, iv_std, iv_lower, iv_upper, iv_samples
    """
    trace = fit.trace
    post = trace.posterior

    a_samples = post["a"].values.flatten()
    b_samples = post["b"].values.flatten()
    rho_samples = post["rho_c"].values.flatten()
    m_samples = post["m"].values.flatten()
    sig_samples = post["sigma_svi"].values.flatten()

    # 随机选 n_samples 个后验样本
    total = len(a_samples)
    idx = np.random.choice(total, min(n_samples, total), replace=False)

    k_grid = np.asarray(k_grid)
    iv_samples = np.zeros((len(idx), len(k_grid)))

    for i, j in enumerate(idx):
        params = SVIParams(
            a=float(a_samples[j]), b=float(b_samples[j]),
            rho=float(rho_samples[j]), m=float(m_samples[j]),
            sigma=float(sig_samples[j]), T=fit.params_mean.T,
        )
        w = svi_total_variance(k_grid, params)
        iv_samples[i] = np.sqrt(np.maximum(w, 0) / fit.params_mean.T)

    iv_mean = iv_samples.mean(axis=0)
    iv_std = iv_samples.std(axis=0)
    iv_lower = np.percentile(iv_samples, 5, axis=0)
    iv_upper = np.percentile(iv_samples, 95, axis=0)

    return {
        "k_grid": k_grid,
        "iv_mean": iv_mean,
        "iv_std": iv_std,
        "iv_lower": iv_lower,
        "iv_upper": iv_upper,
        "iv_samples": iv_samples,
    }


# 方便导入
import pandas as pd
