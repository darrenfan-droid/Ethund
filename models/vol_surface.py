"""
波动率曲面构建器。

从期权链数据 → 每到期日 SVI 拟合 → 跨期插值 → 完整 IV 曲面。

核心流程:
    1. 加载 Parquet 格式的期权链快照
    2. 计算 forward price F (用 put-call parity 或外部输入)
    3. 对每个到期日，用 OTM 期权拟合 SVI
    4. 在 (k, T) 网格上插值/外推得到完整 IV 曲面
    5. 无套利检验 & 修复
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from scipy.interpolate import PchipInterpolator, interp1d

from .svi import (
    SVIParams, svi_total_variance, svi_implied_vol,
    fit_svi_ls, check_butterfly_arbitrage,
    log_moneyness_from_strikes, total_variance_from_iv,
    implied_vol_from_w, forward_price,
)


@dataclass
class VolSurface:
    """完整的波动率曲面。"""
    currency: str
    spot: float
    fetch_time: str
    expiries: List[float]               # 到期时间列表（年化）
    expiry_dates: List[str]              # 到期日期 (YYYY-MM-DD)
    svi_params: Dict[float, SVIParams]   # T -> SVI 参数
    fit_info: Dict[float, dict]          # T -> 拟合诊断
    r: float = 0.0                       # 无风险利率
    q: float = 0.0                       # dividend yield / staking yield


def build_vol_surface(
    df: pd.DataFrame,
    currency: str = "BTC",
    spot: Optional[float] = None,
    r: float = 0.0,
    q: float = 0.0,
    min_oi: float = 0.0,
    min_volume: float = 0.0,
    max_iv: float = 3.0,
    min_iv: float = 0.01,
    min_options_per_expiry: int = 5,
    verbose: bool = True,
) -> VolSurface:
    """
    从期权链 DataFrame 构建波动率曲面。

    Args:
        df: 期权链数据 (columns: expiry, strike, option_type, mark_iv, open_interest, volume, ...)
        currency: BTC 或 ETH
        spot: 标的现价（None 则从 underlying_price 列取中位数）
        r, q: 无风险利率和持有收益率
        min_oi, min_volume: 过滤低流动性合约
        max_iv, min_iv: IV 合理范围
        min_options_per_expiry: 到期日至少要有几条记录

    Returns:
        VolSurface
    """
    df = df.copy()

    # ---- 清洗 ----
    # 到期日转时间差
    if "expiry" in df.columns:
        df["expiry_dt"] = pd.to_datetime(df["expiry"])
    else:
        raise ValueError("DataFrame 必须有 'expiry' 列")

    fetch_dt = pd.Timestamp.now(tz="UTC")
    if "fetch_time" in df.columns:
        fetch_times = pd.to_datetime(df["fetch_time"]).dropna()
        if len(fetch_times) > 0:
            fetch_dt = fetch_times.iloc[0]

    # 过滤
    required_cols = ["strike", "option_type", "mark_iv"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"缺少必需列: {col}")

    # OI/Volume 过滤
    if "open_interest" in df.columns and min_oi > 0:
        df = df[df["open_interest"] >= min_oi]
    if "volume" in df.columns and min_volume > 0:
        df = df[df["volume"] >= min_volume]

    # IV 范围过滤
    df = df[(df["mark_iv"] >= min_iv) & (df["mark_iv"] <= max_iv)]
    df = df.dropna(subset=["strike", "mark_iv"])

    # ---- 标的价 ----
    if spot is None and "underlying_price" in df.columns:
        spot = float(df["underlying_price"].median())
    if spot is None or spot <= 0:
        raise ValueError("无法确定标的现价，请传入 spot 参数")

    # ---- 按到期日分组 ----
    df["T"] = (df["expiry_dt"] - fetch_dt).dt.total_seconds() / (365.25 * 24 * 3600)
    df = df[df["T"] > 1 / 365.25]  # 去掉当天到期的

    expiry_groups = df.groupby("T")

    expiries = []
    expiry_dates_list = []
    svi_params = {}
    fit_info_dict = {}

    for T_val, group in expiry_groups:
        if len(group) < min_options_per_expiry:
            continue

        F = forward_price(spot, r, q, T_val)
        k = log_moneyness_from_strikes(group["strike"].values, F)
        w = total_variance_from_iv(group["mark_iv"].values, T_val)

        # 权重: 用 OI 或等权
        weights = None
        if "open_interest" in group.columns:
            oi_vals = group["open_interest"].fillna(1).values
            weights = np.sqrt(np.maximum(oi_vals, 1))
            weights = weights / weights.sum() * len(weights)

        try:
            params, info = fit_svi_ls(k, w, T_val, weights=weights, verbose=False)
        except Exception as e:
            if verbose:
                print(f"  T={T_val:.4f} ({group['expiry_dt'].iloc[0]}) 拟合失败: {e}")
            continue

        # 无套利修复
        arb = info["arbitrage"]
        if not arb["butterfly_free"]:
            if verbose:
                print(f"  T={T_val:.4f} 有 butterfly 套利, 尝试收紧 b 参数...")
            # 简单修复: 缩减 b
            for scale in [0.9, 0.7, 0.5, 0.3]:
                params_fixed = SVIParams(
                    a=params.a, b=params.b * scale,
                    rho=params.rho, m=params.m, sigma=params.sigma, T=T_val,
                )
                arb2 = check_butterfly_arbitrage(params_fixed)
                if arb2["butterfly_free"]:
                    params = params_fixed
                    break

        expiries.append(T_val)
        expiry_dates_list.append(
            pd.Timestamp(group["expiry_dt"].iloc[0]).strftime("%Y-%m-%d")
        )
        svi_params[T_val] = params
        fit_info_dict[T_val] = info

    # 按 T 排序
    order = np.argsort(expiries)
    expiries = [expiries[i] for i in order]

    if verbose:
        print(f"曲面构建完成: {currency} @ {spot:.0f}")
        print(f"  到期日: {len(expiries)} 个 ({expiry_dates_list[0] if expiry_dates_list else 'N/A'} ~ {expiry_dates_list[-1] if expiry_dates_list else 'N/A'})")

    return VolSurface(
        currency=currency,
        spot=spot,
        fetch_time=str(fetch_dt),
        expiries=expiries,
        expiry_dates=sorted(set(expiry_dates_list)),
        svi_params=svi_params,
        fit_info=fit_info_dict,
        r=r,
        q=q,
    )


def interpolate_iv_grid(
    surface: VolSurface,
    k_grid: Optional[np.ndarray] = None,
    T_grid: Optional[np.ndarray] = None,
    n_k: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    在 (k, T) 网格上插值 IV。

    跨 strike: SVI 直接计算（天然插值）
    跨到期日: PCHIP 单调插值 total variance，保证无日历套利

    Returns:
        K_mesh (n_T x n_k), T_mesh (n_T x n_k), IV_mesh (n_T x n_k)
    """
    if k_grid is None:
        k_min = -2.5
        k_max = 2.5
        k_grid = np.linspace(k_min, k_max, n_k)

    if T_grid is None:
        T_grid = np.array(surface.expiries)

    n_k_actual = len(k_grid)
    n_T = len(T_grid)

    IV_mesh = np.zeros((n_T, n_k_actual))

    # 先对每个到期日算 SVI total variance
    tv_grid = np.zeros((len(surface.expiries), n_k_actual))
    for i, T_val in enumerate(surface.expiries):
        if T_val in surface.svi_params:
            tv_grid[i, :] = svi_total_variance(k_grid, surface.svi_params[T_val])

    # 跨 T 插值 total variance (单调保证)
    if len(surface.expiries) >= 2:
        for j in range(n_k_actual):
            interp = PchipInterpolator(surface.expiries, tv_grid[:, j], extrapolate=True)
            tv_at_T = interp(T_grid)
            IV_mesh[:, j] = np.sqrt(np.maximum(tv_at_T, 0) / T_grid)
    else:
        # 只有一个到期日, 全部用同一个
        for i in range(n_T):
            if surface.expiries[0] in surface.svi_params:
                params = surface.svi_params[surface.expiries[0]]
                IV_mesh[i, :] = svi_implied_vol(k_grid, params)

    K_mesh, T_mesh = np.meshgrid(k_grid, T_grid)
    return K_mesh, T_mesh, IV_mesh


def surface_to_dataframe(surface: VolSurface) -> pd.DataFrame:
    """将曲面转为 DataFrame，方便存储和绑图。"""
    rows = []
    for T_val, params in surface.svi_params.items():
        expiry_date = None
        if T_val in surface.fit_info:
            # 找对应日期
            pass
        rows.append({
            "T": T_val,
            "a": params.a, "b": params.b, "rho": params.rho,
            "m": params.m, "sigma_svi": params.sigma,
            "spot": surface.spot,
            "currency": surface.currency,
        })
    return pd.DataFrame(rows)


def get_atm_vol(surface: VolSurface, T_val: float) -> float:
    """获取某个到期日的 ATM IV。"""
    if T_val not in surface.svi_params:
        raise ValueError(f"T={T_val} 不在曲面中")
    return svi_implied_vol(0.0, surface.svi_params[T_val])


def get_skew(surface: VolSurface, T_val: float, delta: float = 0.25) -> float:
    """Risk reversal skew: IV(Δd put) - IV(Δd call), 近似 k=±0.3 附近的 IV 差。"""
    if T_val not in surface.svi_params:
        raise ValueError(f"T={T_val} 不在曲面中")
    params = surface.svi_params[T_val]
    iv_put = svi_implied_vol(-0.5, params)    # OTM put
    iv_call = svi_implied_vol(0.5, params)     # OTM call
    return iv_put - iv_call
