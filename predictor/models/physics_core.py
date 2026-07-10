"""
physics_core.py — 物理理论驱动的预测核心模型
==============================================
纯 numpy/scipy 实现, 无深度学习框架依赖。
5 个物理模型统一接口:
  predict(prices, horizon_steps, oi_data=None, funding=None)
    → (mean, lower, upper, physics_params)

模型列表:
  1. 路径积分预测  — Feynman 路径积分: P(S_T|S_0)=∫D[S]exp(-A[S]), 作用量A从历史波动率+漂移构建
  2. 流体动力学类比 — Navier-Stokes: ∂v/∂t+(v·∇)v=-∇p+ν∇²v+ρ(f_ext+f_orderflow), 价格梯度=速度场
  3. 伊辛模型体制  — 交易者微观协同: P(涨)=1/(1+exp(-βJ·m)), m=市场情绪序参量, β=逆温度
  4. 随机共振      — 噪声+弱周期信号→最优信噪比, 检测隐藏周期模式
  5. 重整化群      — 多尺度粗粒化→提取尺度不变特征→预测自相似结构

时间颗粒度: 15min/bar, horizon: 1D=96, 3D=288, 1W=672, 1M≈2880

物理背景:
  - Feynman & Hibbs, "Quantum Mechanics and Path Integrals" (1965)
  - Bouchaud & Potters, "Theory of Financial Risk" (2003)
  - Mantegna & Stanley, "Introduction to Econophysics" (1999)
  - Benzi et al., "Stochastic Resonance" (1981)
  - Wilson, "Renormalization Group" (1971)
"""

import numpy as np
from scipy import stats, linalg
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from typing import Tuple, Optional, Dict, List
import warnings

warnings.filterwarnings("ignore")


def _safe_div(a: np.ndarray, b: np.ndarray, fill: float = 0.0) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(b) > 1e-15, a / b, fill)


def _log_ret(prices: np.ndarray) -> np.ndarray:
    p = np.maximum(np.asarray(prices, dtype=np.float64), 1e-15)
    return np.diff(np.log(p))


def _tanh_clip(x):
    return np.tanh(np.clip(x, -20.0, 20.0))


def _exp_weights(win: int, half: float = None) -> np.ndarray:
    if half is None:
        half = win / 3.0
    w = np.exp(-np.arange(win)[::-1] / half)
    return w / w.sum()


# ═══════════════════════════════════════════════════════════════
# Model 1: Feynman Path Integral
# ═══════════════════════════════════════════════════════════════

class FeynmanPathIntegralPredictor:
    """
    Feynman 路径积分预测器
    -----------------------
    物理原理:
    P(S_T|S_0) = (1/Z) ∫ D[S] exp(-A[S])
    其中 A[S] = ∫ L(S,Ṡ)dt 为欧几里得作用量 (Wick旋转后)。

    拉格朗日量 L = (Ṡ - μ)²/(2σ²) + λ·V(S)
    - 动能项: 惩罚偏离历史漂移μ的路径
    - 势能项 V(S): 均值回复势 (价格回归EMA)

    用重要性采样: 从自由扩散路径采样, 以exp(-V)重加权。
    """

    def __init__(self, n_paths: int = 1000, n_time_steps: int = 40,
                 lambda_potential: float = 0.5):
        self.n_paths = n_paths
        self.n_steps = n_time_steps
        self.lam = lambda_potential

    def _est_mu_sigma(self, prices: np.ndarray, window: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """局部漂移μ(t)和波动率σ(t)"""
        n = len(prices)
        log_r = _log_ret(prices)
        if len(log_r) < 5:
            return np.zeros(n), np.ones(n) * 0.01
        half = max(window // 3, 5)
        w = _exp_weights(window, half)
        mu, sigma = np.zeros(n), np.zeros(n)
        mu[0] = 0.0
        sigma[0] = np.std(log_r[:min(20, len(log_r))]) + 0.001
        for i in range(1, n):
            s = max(0, i - window)
            L = i - s
            if L < 5:
                mu[i], sigma[i] = mu[i - 1], sigma[i - 1]
                continue
            wl = w[-L:] if L <= window else w
            wl = wl / wl.sum()
            rs = log_r[s:i]
            mu[i] = np.sum(wl * rs)
            sigma[i] = max(np.sqrt(np.sum(wl * (rs - mu[i]) ** 2)), 0.001)
        return mu, sigma

    def _potential(self, S: np.ndarray, S_ema: float, S0: float) -> np.ndarray:
        """V(S) = α·(log(S/S_ema))² + β·((S-S0)/S0)²"""
        v1 = (np.log(np.maximum(S, 1e-15) / max(S_ema, 1e-15))) ** 2
        v2 = ((S - S0) / (S0 + 1e-15)) ** 2
        return v1 + 0.3 * v2

    def _free_paths(self, S0: float, mu_last: float, sigma_last: float,
                     n_horizon: int) -> np.ndarray:
        """生成自由扩散路径 (重要性采样的提议分布)"""
        n_s = min(self.n_steps, max(5, n_horizon // 4))
        dt = n_horizon / n_s
        paths = np.zeros((self.n_paths, n_s + 1))
        paths[:, 0] = np.log(max(S0, 1e-15))
        for t in range(1, n_s + 1):
            xi = np.random.randn(self.n_paths)
            paths[:, t] = paths[:, t - 1] + mu_last * dt + sigma_last * np.sqrt(dt) * xi
        return np.exp(paths), n_s

    def _actions(self, paths: np.ndarray, mu: float, sigma: float,
                 S_ema: float, S0: float) -> np.ndarray:
        """A[S] = Σ (dlogS - μ)²/(2σ²) + λ Σ V(S)"""
        log_p = np.log(np.maximum(paths, 1e-15))
        dlog = np.diff(log_p, axis=1)
        kinetic = np.sum((dlog - mu) ** 2, axis=1) / (2.0 * max(sigma, 1e-6) ** 2)
        pot = np.sum(self._potential(paths[:, 1:], S_ema, S0), axis=1)
        return kinetic + self.lam * pot

    def predict(self, prices: np.ndarray, horizon_steps: int,
                oi_data: Optional[np.ndarray] = None,
                funding: Optional[np.ndarray] = None) -> Tuple[float, float, float, Dict]:
        n = len(prices)
        p = np.asarray(prices, dtype=np.float64).flatten()
        if n < 30:
            return float(p[-1]), float(p[-1]) * 0.85, float(p[-1]) * 1.15, {"status": "insufficient_data"}

        mu_ser, sigma_ser = self._est_mu_sigma(p)
        mu_last = mu_ser[-1]
        sigma_last = sigma_ser[-1]

        # EMA for potential
        alpha = 2.0 / (min(n, 200) + 1)
        ema = p[-1]
        for val in p[-min(n, 200):]:
            ema = alpha * val + (1 - alpha) * ema

        # OI / funding correction
        if oi_data is not None and len(oi_data) >= n:
            oi = np.asarray(oi_data[-n:], dtype=np.float64).flatten()
            oi_c = np.zeros(n); oi_c[1:] = np.diff(np.log(np.maximum(oi, 1e-15)))
            mu_last += float(np.clip(oi_c[-1] * 0.5, -0.1, 0.1))
        if funding is not None and len(funding) >= n:
            f = np.asarray(funding[-n:], dtype=np.float64).flatten()
            mu_last += float(np.clip(-f[-1] * 0.3, -0.05, 0.05))

        paths, n_steps = self._free_paths(p[-1], mu_last, sigma_last, horizon_steps)
        actions = self._actions(paths, mu_last, sigma_last, ema, p[-1])

        # Importance weights
        a_shift = np.clip(actions - np.min(actions), 0, 100)
        w = np.exp(-a_shift)
        w = w / (np.sum(w) + 1e-15)

        final_p = paths[:, -1]
        s_idx = np.argsort(final_p)
        sf, sw = final_p[s_idx], w[s_idx]
        cw = np.cumsum(sw)

        mean = float(np.sum(w * final_p))
        lo = float(sf[np.searchsorted(cw, 0.05)])
        hi = float(sf[np.searchsorted(cw, 0.95)])

        Z = np.sum(np.exp(-np.clip(actions - np.min(actions), 0, 100)))
        F = float(np.min(actions) - np.log(max(Z, 1e-15)))

        params = {
            "action_classical": float(np.min(actions)),
            "action_average": float(np.mean(actions)),
            "free_energy": F,
            "effective_temperature": float(1.0 / (2.0 * max(sigma_last, 0.001))),
            "path_entropy": float(-np.sum(w * np.log(np.maximum(w, 1e-15)))),
            "regime": "equilibrium" if F < 5.0 else "nonequilibrium",
        }
        return mean, lo, hi, params


# ═══════════════════════════════════════════════════════════════
# Model 2: Fluid Dynamics (Navier-Stokes)
# ═══════════════════════════════════════════════════════════════

class FluidDynamicsPredictor:
    """
    Navier-Stokes 流体动力学预测器
    -------------------------------
    物理原理:
    1D Burgers型: ∂v/∂t = -∂p/∂x + ν·∂²v/∂x² + f

    - v(x,t) = 速度场 = 价格变化率在每个价格bin的分布
    - p(x) = 压力场 = 从OI数据推导的市场阻力
    - ν = 运动黏度 = 市场摩擦
    - f = 外力 = 资金费率+OI变化的方向性力

    Reynolds数 Re = U·L/ν 判断层流/湍流体制。
    """

    def __init__(self, n_bins: int = 40, viscosity: float = 0.01,
                 n_steps_internal: int = 150):
        self.n_bins = n_bins
        self.nu = viscosity
        self.n_steps = n_steps_internal

    def _build_grid(self, prices: np.ndarray) -> Tuple[np.ndarray, float]:
        log_p = np.log(np.maximum(prices, 1e-15))
        pad = (np.max(log_p) - np.min(log_p)) * 0.15
        grid = np.linspace(np.min(log_p) - pad, np.max(log_p) + pad, self.n_bins)
        return grid, grid[1] - grid[0]

    def _velocity_field(self, prices: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """速度场 v_j = bin_j 内的平均对数收益率"""
        n = len(prices)
        log_p = np.log(np.maximum(prices, 1e-15))
        win = min(200, n)
        dlog = np.diff(log_p[-win:])
        rp = log_p[-win + 1:]
        idx = np.clip(np.digitize(rp, grid) - 1, 0, self.n_bins - 1)
        v = np.zeros(self.n_bins)
        cnt = np.zeros(self.n_bins)
        for j, d in zip(idx, dlog):
            v[j] += d
            cnt[j] += 1
        v = _safe_div(v, cnt)
        return gaussian_filter1d(v, sigma=1.0)

    def _pressure_field(self, prices: np.ndarray,
                         oi_data: Optional[np.ndarray],
                         grid: np.ndarray) -> np.ndarray:
        """压力场: 大OI → 低压力, 小OI → 高压力 (容易推动)"""
        log_p = np.log(np.maximum(prices, 1e-15))
        if oi_data is not None and len(oi_data) >= len(prices):
            oi = np.asarray(oi_data, dtype=np.float64).flatten()
            recent_oi = oi[-len(log_p):]
            idx = np.clip(np.digitize(log_p, grid) - 1, 0, self.n_bins - 1)
            oi_sum = np.zeros(self.n_bins)
            cnt = np.zeros(self.n_bins)
            for j, ov in zip(idx, recent_oi):
                oi_sum[j] += ov
                cnt[j] += 1
            avg = _safe_div(oi_sum, cnt, fill=1.0)
            p = -np.log(np.maximum(avg / (np.max(avg) + 1e-15), 1e-3))
        else:
            hist, _ = np.histogram(log_p, bins=self.n_bins, range=(grid[0], grid[-1]), density=True)
            p = -np.log(np.maximum(hist, 1e-3))
        return (p - np.min(p)) / (np.max(p) - np.min(p) + 1e-15)

    def _external_force(self, funding, prices) -> float:
        f = 0.0
        if funding is not None and len(funding) > 0:
            fa = np.asarray(funding, dtype=np.float64).flatten()
            f += -np.mean(fa[-min(30, len(fa)):]) * 0.1
        lp = np.log(np.maximum(prices, 1e-15))
        f += np.mean(np.diff(lp[-min(50, len(lp)):])) * 0.5
        return f

    def _solve_ns(self, v0: np.ndarray, p: np.ndarray, dx: float,
                   force: float, n_ts: int, dt: float) -> np.ndarray:
        v = v0.copy()
        nb = len(v)
        for _ in range(n_ts):
            vn = v.copy()
            dpdx = np.zeros(nb)
            dpdx[1:-1] = (p[2:] - p[:-2]) / (2.0 * dx)
            d2v = np.zeros(nb)
            d2v[1:-1] = (v[:-2] - 2.0 * v[1:-1] + v[2:]) / (dx ** 2)
            vn[1:-1] = v[1:-1] + dt * (-dpdx[1:-1] + self.nu * d2v[1:-1] + force)
            vn[0], vn[-1] = 0.0, 0.0
            v = vn
        return v

    def _convect_diffuse(self, rho0: np.ndarray, v: np.ndarray,
                          grid: np.ndarray, dx: float,
                          horizon: int) -> np.ndarray:
        nb = len(grid)
        n_ts = min(self.n_steps, horizon)
        dt = horizon / n_ts
        vmax = np.max(np.abs(v)) + 1e-6
        vol = np.std(_log_ret(np.exp(grid))) + 1e-4
        cfl = min(0.4 * dx / vmax, 0.2 * dx**2 / vol)
        if dt > cfl:
            n_ts = max(n_ts, int(horizon / cfl) + 1)
            dt = horizon / n_ts
        rho = rho0.copy()
        for _ in range(n_ts):
            flux = np.zeros(nb + 1)
            df = np.zeros(nb + 1)
            for j in range(1, nb):
                vf = 0.5 * (v[j] + v[j - 1])
                flux[j] = vf * (rho[j - 1] if vf >= 0 else rho[j])
                df[j] = -vol * (rho[j] - rho[j - 1]) / dx
            rn = np.zeros(nb)
            for j in range(nb):
                rn[j] = rho[j] - (dt / dx) * (flux[j + 1] - flux[j]) \
                        + (dt / dx) * (df[j + 1] - df[j])
            rn = np.maximum(rn, 0.0)
            s = np.sum(rn)
            rho = rn / s if s > 0 else rho0
        return rho

    def predict(self, prices: np.ndarray, horizon_steps: int,
                oi_data: Optional[np.ndarray] = None,
                funding: Optional[np.ndarray] = None) -> Tuple[float, float, float, Dict]:
        n = len(prices)
        p = np.asarray(prices, dtype=np.float64).flatten()
        if n < 50:
            return float(p[-1]), float(p[-1]) * 0.85, float(p[-1]) * 1.15, {"status": "insufficient_data"}

        grid, dx = self._build_grid(p)
        v_field = self._velocity_field(p, grid)
        p_field = self._pressure_field(p, oi_data, grid)
        force = self._external_force(funding, p)

        n_ts = min(self.n_steps, horizon_steps)
        dt = horizon_steps / n_ts
        v_final = self._solve_ns(v_field, p_field, dx, force, n_ts, dt)

        # Rho0: recent price density
        log_p = np.log(np.maximum(p, 1e-15))
        recent = log_p[-min(200, n):]
        rho0 = np.zeros(self.n_bins)
        idx = np.clip(np.digitize(recent, grid) - 1, 0, self.n_bins - 1)
        for j in idx:
            rho0[j] += 1
        rho0 = rho0 / rho0.sum()

        rho_f = self._convect_diffuse(rho0, v_final, grid, dx, horizon_steps)

        log_mean = np.sum(grid * rho_f)
        mean = float(np.exp(log_mean))
        cw = np.cumsum(rho_f)
        lo = float(np.exp(grid[np.searchsorted(cw, 0.05)]))
        hi = float(np.exp(grid[np.searchsorted(cw, 0.95)]))

        v_rms = float(np.sqrt(np.mean(v_final ** 2)))
        Re = v_rms * (grid[-1] - grid[0]) / max(self.nu, 1e-8)
        regime = "laminar" if Re < 100 else ("transitional" if Re < 500 else "turbulent")

        params = {
            "reynolds_number": Re,
            "rms_velocity": v_rms,
            "max_pressure_gradient": float(np.max(np.abs(np.diff(p_field) / dx))),
            "velocity_skewness": float(stats.skew(v_final)),
            "regime": regime,
            "force_external": force,
        }
        return mean, lo, hi, params


# ═══════════════════════════════════════════════════════════════
# Model 3: Ising Model
# ═══════════════════════════════════════════════════════════════

class IsingRegimePredictor:
    """
    Ising 模型体制预测器
    --------------------
    物理原理:
    交易者 = 自旋 s_i ∈ {+1(买), -1(卖)}
    Hamiltonian: H = -J Σ s_i·s_j - h Σ s_i
    其中 J=从众耦合, h=外场(基本面偏向), β=1/T 逆温度

    平均场: P(涨) = 1/(1+exp(-2β(J·m+h)))
    序参量 m = ⟨s⟩ = tanh(β(J·m+h))

    高|m| → 有序共识; |m|≈0 → 无序分歧
    βJ ≈ 1 → 临界点(高度敏感)
    """

    def __init__(self, window: int = 100):
        self.window = window

    def _order_param(self, prices: np.ndarray) -> float:
        n = len(prices)
        if n < 20:
            return 0.0
        w = min(self.window, n - 1)
        dp = np.diff(prices[-w:])
        frac_up = np.mean(dp > 0)
        m = 2.0 * frac_up - 1.0
        # Trend consistency bonus
        signs = np.sign(dp)
        runs, cur = [], 1
        for i in range(1, len(signs)):
            if signs[i] == signs[i - 1]:
                cur += 1
            else:
                runs.append(cur); cur = 1
        runs.append(cur)
        mean_run = np.mean(runs)
        mt = _tanh_clip((mean_run - 1.0) / 3.0) * np.sign(np.mean(dp))
        return float(np.clip(0.5 * m + 0.5 * mt, -1.0, 1.0))

    def _coupling(self, prices: np.ndarray) -> float:
        n = len(prices)
        if n < 30:
            return 1.0
        lr = _log_ret(prices[-min(self.window, n):])
        if len(lr) < 10:
            return 1.0
        acf = np.corrcoef(lr[:-1], lr[1:])[0, 1]
        if np.isnan(acf):
            acf = 0.0
        a = np.clip(np.abs(acf), 0.0, 0.99)
        return float(np.clip(a / (1.0 - a + 1e-5), 0.1, 20.0))

    def _beta(self, prices: np.ndarray) -> float:
        n = len(prices)
        if n < 20:
            return 1.0
        lr = _log_ret(prices[-min(self.window, n):])
        return float(np.clip(0.01 / (np.std(lr) + 1e-6), 0.05, 10.0))

    def _field(self, funding, oi_data, prices) -> float:
        h = 0.0
        if funding is not None and len(funding) > 0:
            f = np.asarray(funding, dtype=np.float64).flatten()
            h += np.mean(f[-min(20, len(f)):]) * 5.0
        if oi_data is not None and len(oi_data) >= 5:
            oi = np.asarray(oi_data, dtype=np.float64).flatten()
            oc = (oi[-1] - oi[max(0, len(oi) - 20)]) / (oi[max(0, len(oi) - 20)] + 1e-15)
            pc = (prices[-1] - prices[max(0, len(prices) - 20)]) / (prices[max(0, len(prices) - 20)] + 1e-15)
            h += np.sign(oc) * np.sign(pc) * min(abs(oc) * 3.0, 1.0)
        return float(np.clip(h, -2.0, 2.0))

    def predict(self, prices: np.ndarray, horizon_steps: int,
                oi_data: Optional[np.ndarray] = None,
                funding: Optional[np.ndarray] = None) -> Tuple[float, float, float, Dict]:
        n = len(prices)
        p = np.asarray(prices, dtype=np.float64).flatten()
        if n < 30:
            return float(p[-1]), float(p[-1]) * 0.85, float(p[-1]) * 1.15, {"status": "insufficient_data"}

        m0 = self._order_param(p)
        J = self._coupling(p)
        beta = self._beta(p)
        h = self._field(funding, oi_data, p)
        lr = _log_ret(p[-min(self.window, n):])
        sig_eta = np.std(lr) * 0.5 + 0.001

        # Mean-field evolution: m_{t+1} = tanh(β(J*m_t + h)) + η
        n_sim = 500
        m_T = np.zeros(n_sim)
        for k in range(n_sim):
            mt = m0
            for _ in range(horizon_steps):
                mt = _tanh_clip(beta * (J * mt + h)) + sig_eta * np.random.randn()
                mt = np.clip(mt, -1.0, 1.0)
            m_T[k] = mt

        p_up_samples = (1.0 + m_T) / 2.0
        vol = max(np.std(lr), 0.001)
        S0 = p[-1]

        price_samples = np.zeros(n_sim)
        for k in range(n_sim):
            drift = (2.0 * p_up_samples[k] - 1.0) * vol
            noise = vol * np.random.randn() * np.sqrt(horizon_steps)
            price_samples[k] = S0 * np.exp(drift * horizon_steps + noise)

        mean = float(np.mean(price_samples))
        lo = float(np.percentile(price_samples, 5))
        hi = float(np.percentile(price_samples, 95))

        betaJ = beta * J
        m_abs = abs(m0)
        if m_abs > 0.6:
            regime = "consensus_ordered"
        elif m_abs > 0.3:
            regime = "transitional"
        elif betaJ > 1.5:
            regime = "critical"
        else:
            regime = "disordered"

        params = {
            "order_parameter_m": float(m0),
            "coupling_J": float(J),
            "inverse_temperature_beta": float(beta),
            "external_field_h": float(h),
            "beta_times_J": betaJ,
            "probability_up": float(np.mean(p_up_samples)),
            "susceptibility": float(beta / (1.0 - betaJ + 1e-5)) if betaJ < 0.99 else 100.0,
            "regime": regime,
        }
        return mean, lo, hi, params


# ═══════════════════════════════════════════════════════════════
# Model 4: Stochastic Resonance
# ═══════════════════════════════════════════════════════════════

class StochasticResonancePredictor:
    """
    随机共振预测器
    --------------
    物理原理:
    双稳态系统: dx/dt = -V'(x) + A·sin(ωt) + ξ(t)
    适量噪声使系统在双稳态间以驱动频率跃迁 → SNR峰值。

    金融: 市场噪声可能掩盖弱周期信号。在不同"噪声水平"(采样粒度)
    下检测功率谱, 寻找SNR最大的频率 → 隐藏周期模式。
    """

    def __init__(self, n_noise_levels: int = 8, min_period: int = 20,
                 max_period: int = 500):
        self.n_noise = n_noise_levels
        self.min_T = min_period
        self.max_T = max_period

    def _psd(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(signal)
        if n < 4:
            return np.array([0.0]), np.array([0.0])
        s = signal - np.mean(signal)
        win = np.hanning(n)
        fft = np.fft.rfft(s * win)
        power = np.abs(fft) ** 2
        freq = np.fft.rfftfreq(n)
        return freq[1:], power[1:]

    def _snr(self, freq: np.ndarray, power: np.ndarray, fc: float) -> float:
        idx = np.argmin(np.abs(freq - fc))
        ps = power[min(idx, len(power) - 1)]
        mask = np.abs(freq - fc) > 0.05
        mask[idx] = False
        pn = np.median(power[mask]) + 1e-15 if np.any(mask) else np.median(power) + 1e-15
        return float(ps / pn)

    def _detect(self, prices: np.ndarray) -> Dict:
        n = len(prices)
        if n < 100:
            return {"frequency": 0.0, "amplitude": 0.0, "snr": 0.0}
        lr = _log_ret(prices)
        sig = np.std(lr) + 1e-8
        periods = np.arange(self.min_T, min(self.max_T, n // 3), 5)
        f_cands = 1.0 / periods
        noise_levels = np.linspace(0.0, sig * 2.0, self.n_noise)
        best_snr, best_f, best_a = 0.0, 0.0, 0.0
        for sn in noise_levels:
            enh = lr + sn * np.random.randn(len(lr))
            fr, pw = self._psd(enh)
            for fc in f_cands:
                if fc < fr[0] or fc > fr[-1]:
                    continue
                snr_v = self._snr(fr, pw, fc)
                # Harmonic bonus
                hs = 0.0
                for hm in [2, 3, 4]:
                    hs += self._snr(fr, pw, fc * hm)
                score = snr_v + 0.3 * hs / 3.0
                if score > best_snr:
                    best_snr = snr_v
                    best_f = fc
                    ip = np.argmin(np.abs(fr - fc))
                    best_a = np.sqrt(pw[min(ip, len(pw) - 1)]) / np.sqrt(len(enh))
        phase = 2.0 * np.pi * best_f * len(np.log(np.maximum(prices, 1e-15))) if best_f > 0 else 0.0
        return {"frequency": best_f, "period_bars": int(1.0 / best_f) if best_f > 0 else 0,
                "amplitude": best_a, "snr": best_snr, "phase": phase,
                "natural_noise": float(sig)}

    def predict(self, prices: np.ndarray, horizon_steps: int,
                oi_data: Optional[np.ndarray] = None,
                funding: Optional[np.ndarray] = None) -> Tuple[float, float, float, Dict]:
        n = len(prices)
        p = np.asarray(prices, dtype=np.float64).flatten()
        if n < 100:
            return float(p[-1]), float(p[-1]) * 0.85, float(p[-1]) * 1.15, {"status": "insufficient_data"}

        log_p = np.log(np.maximum(p, 1e-15))
        lr = np.diff(log_p)
        sigma = np.std(lr) + 0.001
        resonance = self._detect(p)

        n_recent = min(100, n)
        trend = np.polyfit(np.arange(n_recent), log_p[-n_recent:], 1)[0]

        freq, amp, snr_v = resonance["frequency"], resonance["amplitude"], resonance["snr"]
        sig_T = sigma * np.sqrt(horizon_steps)

        if snr_v > 3.0 and freq > 0:
            tf = np.arange(1, horizon_steps + 1)
            cycle = amp * np.sin(resonance["phase"] + 2.0 * np.pi * freq * tf)
            mu_T = trend * horizon_steps + cycle[-1]
            total_unc = np.sqrt(sig_T ** 2 + amp ** 2)
            regime = "resonant_periodic"
        else:
            mu_T = trend * horizon_steps
            total_unc = sig_T
            regime = "no_resonance" if snr_v < 1.5 else "weak_periodic_signal"

        S0 = p[-1]
        mean = float(S0 * np.exp(mu_T))
        z = 1.645
        lo = float(mean * np.exp(-z * total_unc))
        hi = float(mean * np.exp(z * total_unc))

        params = {**resonance, "trend_component": float(trend),
                  "sigma_T_total": float(total_unc), "regime": regime}
        return mean, lo, hi, params


# ═══════════════════════════════════════════════════════════════
# Model 5: Renormalization Group
# ═══════════════════════════════════════════════════════════════

class RenormalizationGroupPredictor:
    """
    重整化群预测器
    --------------
    物理原理:
    Wilson RG: 对系统逐尺度粗粒化(block-spin), 研究参数在尺度变换下的RG流。

    θ(l) = {μ(l), σ(l), γ₁(l), γ₂(l)} 的特征向量
    dθ/d(log l) = β(θ) — 尺度变化率
    本征值≈0 → 临界点 → 尺度不变/自相似

    金融: 对数收益率在不同时间粒度(1h→4h→1D→...)上的统计特征
    尺度不变 → 分形 → 可用小尺度模式预测大尺度。
    """

    def __init__(self, max_scale_levels: int = 5):
        self.max_levels = max_scale_levels

    def _coarse(self, returns: np.ndarray, block: int) -> np.ndarray:
        n = len(returns)
        n_blk = n // block
        if n_blk < 2:
            return np.array([])
        coarse = np.zeros(n_blk)
        for i in range(n_blk):
            coarse[i] = np.sum(returns[i * block:min((i + 1) * block, n - 1)])
        return coarse

    def _features(self, returns: np.ndarray) -> np.ndarray:
        if len(returns) < 10:
            return np.array([0.0, 0.01, 0.0, 0.0])
        mu = np.mean(returns)
        sig = np.std(returns, ddof=1) + 1e-8
        sk = stats.skew(returns)
        ku = stats.kurtosis(returns, fisher=True)
        return np.array([mu, sig, sk, ku])

    def _beta_fn(self, feat_by_scale: Dict[int, np.ndarray]):
        scales = sorted(feat_by_scale.keys())
        if len(scales) < 2:
            nf = len(feat_by_scale[scales[0]])
            return np.zeros(nf), np.ones(nf), np.eye(nf)
        nf = len(feat_by_scale[scales[0]])
        theta = np.array([feat_by_scale[s] for s in scales])
        log_s = np.log(scales)
        beta = np.zeros(nf)
        for i in range(nf):
            beta[i] = np.polyfit(log_s, theta[:, i], 1)[0]
        if len(scales) >= 3:
            tc = theta - np.mean(theta, axis=0)
            cov = np.cov(tc, rowvar=False)
            try:
                ev, evec = linalg.eigh(cov)
            except linalg.LinAlgError:
                ev, evec = np.ones(nf), np.eye(nf)
        else:
            ev, evec = np.ones(nf), np.eye(nf)
        return beta, ev, evec

    def _hurst(self, feat_by_scale: Dict[int, np.ndarray]) -> float:
        scales = sorted(feat_by_scale.keys())
        if len(scales) < 2:
            return 0.5
        sigs = np.array([feat_by_scale[s][1] for s in scales])
        H = np.polyfit(np.log(scales), np.log(np.maximum(sigs, 1e-10)), 1)[0]
        return float(np.clip(H, -0.5, 1.5))

    def predict(self, prices: np.ndarray, horizon_steps: int,
                oi_data: Optional[np.ndarray] = None,
                funding: Optional[np.ndarray] = None) -> Tuple[float, float, float, Dict]:
        n = len(prices)
        p = np.asarray(prices, dtype=np.float64).flatten()
        if n < 100:
            return float(p[-1]), float(p[-1]) * 0.85, float(p[-1]) * 1.15, {"status": "insufficient_data"}

        log_p = np.log(np.maximum(p, 1e-15))
        lr = np.diff(log_p)

        # Coarse-graining at block sizes 2^k
        block_sizes = [2 ** k for k in range(1, self.max_levels + 1)]
        feat_by_scale: Dict[int, np.ndarray] = {}
        usable = []
        for bs in block_sizes:
            cr = self._coarse(lr, bs)
            if len(cr) >= 10:
                feat_by_scale[bs] = self._features(cr)
                usable.append(bs)

        if len(usable) < 2:
            S0 = p[-1]
            sig = np.std(lr) + 0.001
            mu = np.mean(lr)
            mean = float(S0 * np.exp(mu * horizon_steps))
            z = 1.645 * sig * np.sqrt(horizon_steps)
            return mean, float(mean * np.exp(-z)), float(mean * np.exp(z)), {
                "status": "single_scale", "n_scales": len(usable)
            }

        beta, eigvals, eigvecs = self._beta_fn(feat_by_scale)
        H = self._hurst(feat_by_scale)

        # Extrapolate to target scale
        max_s = max(usable)
        f_at_max = feat_by_scale[max_s]
        log_ratio = np.log(horizon_steps / max_s)
        f_target = f_at_max + beta * log_ratio

        mu_T = f_target[0]
        sig_nat = np.std(lr) + 0.001
        sig_hurst = sig_nat * (horizon_steps ** H)
        sig_T = max(0.5 * f_target[1] + 0.5 * sig_hurst, 0.001)

        sk_T, ku_T = f_target[2], f_target[3]

        S0 = p[-1]
        mean = float(S0 * np.exp(mu_T))
        al = stats.norm.ppf(0.05) - sk_T * 0.3
        ah = stats.norm.ppf(0.95) + sk_T * 0.3
        expand = 1.0 + max(ku_T, 0) * 0.15
        lo = float(mean * np.exp(al * sig_T * expand))
        hi = float(mean * np.exp(ah * sig_T * expand))

        ev_norm = eigvals / (np.max(np.abs(eigvals)) + 1e-8)
        is_crit = np.any(np.abs(ev_norm) < 0.1)
        if is_crit:
            regime = "critical"
        elif H > 0.55:
            regime = "persistent_fractal"
        elif H < 0.45:
            regime = "antipersistent"
        else:
            regime = "random_walk_fractal"

        # Scale-invariant features
        invar = []
        names = ["mean", "volatility", "skewness", "kurtosis"]
        for i in range(len(f_at_max)):
            vals = [feat_by_scale[s][i] for s in usable if s in feat_by_scale]
            cv = np.std(vals) / (np.abs(np.mean(vals)) + 1e-8)
            if cv < 0.3:
                invar.append({"name": names[i], "CV": float(cv),
                              "mean": float(np.mean(vals))})

        params = {
            "hurst_exponent": float(H),
            "beta_function": beta.tolist(),
            "eigenvalues": eigvals.tolist(),
            "scale_invariant_features": invar,
            "features_target": f_target.tolist(),
            "max_scale_used": int(max_s),
            "n_scales_effective": len(usable),
            "regime": regime,
        }
        return mean, lo, hi, params


# ═══════════════════════════════════════════════════════════════
# Registry & Aggregate Interfaces
# ═══════════════════════════════════════════════════════════════

PHYSICS_MODEL_REGISTRY = {
    "feynman_path_integral": FeynmanPathIntegralPredictor,
    "fluid_dynamics": FluidDynamicsPredictor,
    "ising_regime": IsingRegimePredictor,
    "stochastic_resonance": StochasticResonancePredictor,
    "renormalization_group": RenormalizationGroupPredictor,
}

HORIZON_MAP = {"1D": 96, "3D": 288, "1W": 672, "1M": 2880}


def predict_all_physics(prices: np.ndarray, horizon: str = "1D",
                        oi_data: Optional[np.ndarray] = None,
                        funding: Optional[np.ndarray] = None) -> Dict[str, dict]:
    """Run all 5 physics models, return dict of results."""
    steps = HORIZON_MAP.get(horizon, 96)
    p = np.asarray(prices, dtype=np.float64).flatten()
    results = {}
    for name, cls in PHYSICS_MODEL_REGISTRY.items():
        try:
            m = cls()
            mean, lo, hi, params = m.predict(p, steps, oi_data, funding)
            results[name] = {"mean": mean, "lower_bound": lo,
                             "upper_bound": hi, "physics_params": params}
        except Exception as e:
            results[name] = {"mean": float(p[-1]),
                             "lower_bound": float(p[-1] * 0.9),
                             "upper_bound": float(p[-1] * 1.1),
                             "physics_params": {"error": str(e)}}
    return results


def ensemble_physics_predict(prices: np.ndarray, horizon: str = "1D",
                              oi_data: Optional[np.ndarray] = None,
                              funding: Optional[np.ndarray] = None) \
        -> Tuple[float, float, float, Dict]:
    """Ensemble all physics models with inverse-width weighting."""
    results = predict_all_physics(prices, horizon, oi_data, funding)
    valid = {k: v for k, v in results.items()
             if "error" not in str(v["physics_params"])}

    if not valid:
        p = float(np.asarray(prices).flatten()[-1])
        return p, p * 0.9, p * 1.1, {"ensemble_status": "all_failed"}

    means = np.array([v["mean"] for v in valid.values()])
    lowers = np.array([v["lower_bound"] for v in valid.values()])
    uppers = np.array([v["upper_bound"] for v in valid.values()])
    widths = uppers - lowers

    w = 1.0 / (widths + 1e-15)
    w = w / w.sum()

    median_m = np.median(means)
    mad = np.median(np.abs(means - median_m)) + 1e-10
    keep = np.abs(means - median_m) < 3 * mad
    if keep.sum() < 2:
        keep = np.ones(len(means), dtype=bool)
    wk = w[keep] / w[keep].sum()

    ensemble_mean = float(np.sum(means[keep] * wk))
    ensemble_lo = float(np.sum(lowers[keep] * wk))
    ensemble_hi = float(np.sum(uppers[keep] * wk))

    regimes = {n: v["physics_params"].get("regime", "?") for n, v in valid.items()}
    consensus = {
        "regimes": regimes,
        "n_models_used": int(np.sum(keep)),
        "model_weights": {n: float(wk[i]) for i, n in enumerate(
            [k for k, _ in zip(valid.keys(), range(len(means))) if keep[i]])},
    }
    return ensemble_mean, ensemble_lo, ensemble_hi, consensus


# ─────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(42)
    N = 800
    t = np.arange(N)
    # Complex price: trend + regime switch + noise
    log_p = np.zeros(N)
    log_p[0] = 10.0
    for i in range(1, 200):
        log_p[i] = log_p[i - 1] + 0.0005 + 0.02 * np.random.randn()
    for i in range(200, 400):
        mr = 0.05 * (log_p[199] - log_p[i - 1])
        log_p[i] = log_p[i - 1] + mr + 0.015 * np.random.randn()
    for i in range(400, 600):
        log_p[i] = log_p[i - 1] - 0.0003 + 0.025 * np.random.randn()
    for i in range(600, N):
        cy = 0.03 * np.sin(2 * np.pi * i / 100)
        log_p[i] = log_p[i - 1] + cy + 0.03 * np.random.randn()
    prices = np.exp(log_p)
    oi = prices * 1000 * (1 + 0.2 * np.random.randn(N))
    funding = 0.001 * np.sin(2 * np.pi * t / 200) + 0.0005 * np.random.randn(N)

    print("=" * 60)
    print(f"physics_core.py Self-test (N={N}, price=[{prices.min():.2f},{prices.max():.2f}])")
    print("=" * 60)

    for name, cls in PHYSICS_MODEL_REGISTRY.items():
        try:
            m = cls()
            mean, lo, hi, params = m.predict(prices, 96, oi, funding)
            chg = (mean - prices[-1]) / prices[-1] * 100
            w = (hi - lo) / prices[-1] * 100
            r = params.get("regime", "?")
            print(f"  [{name:25s}] mean={mean:.4f} ({chg:+.2f}%) "
                  f"[{lo:.4f},{hi:.4f}] w={w:.2f}% regime={r}")
        except Exception as e:
            print(f"  [{name:25s}] ERROR: {e}")

    em, el, eh, cp = ensemble_physics_predict(prices, "1D", oi, funding)
    chg_e = (em - prices[-1]) / prices[-1] * 100
    print(f"  [ENSEMBLE] mean={em:.4f} ({chg_e:+.2f}%) [{el:.4f},{eh:.4f}]")
    print("=" * 60)
    print("physics_core.py self-test complete ✓")
    print("=" * 60)

class PhysicsPredictor:
    """集成所有物理预测器"""
    def __init__(self):
        self.models = [
            ('FeynmanPI', FeynmanPathIntegralPredictor()),
            ('FluidDyn', FluidDynamicsPredictor()),
            ('Ising', IsingRegimePredictor()),
            ('StochRes', StochasticResonancePredictor()),
            ('Renorm', RenormalizationGroupPredictor()),
        ]
    def predict(self, prices, horizon_steps, weights=None):
        if weights is None: weights = [0.2, 0.2, 0.2, 0.2, 0.2]
        all_preds, all_params = [], {}
        import numpy as np
        for (name, model), w in zip(self.models, weights):
            min_l = 999999
            try:
                pred, lo, hi, regime, params = model.predict(prices, horizon_steps)
                if len(pred) < min_l: min_l = len(pred)
                all_preds.append(pred)
                all_params[name] = {'regime': regime}
            except: pass
        if not all_preds: return np.ones(horizon_steps)*prices[-1], np.ones(horizon_steps)*prices[-1]*0.9, np.ones(horizon_steps)*prices[-1]*1.1, {}
        all_preds = [p[:min(min_l, len(p))] for p in all_preds]
        ensemble = np.average(all_preds, axis=0, weights=weights[:len(all_preds)])
        ensemble_lo = np.min(all_preds, axis=0) * 0.9
        ensemble_hi = np.max(all_preds, axis=0) * 1.1
        return ensemble, ensemble_lo, ensemble_hi, all_params
