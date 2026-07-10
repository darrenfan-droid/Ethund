"""
高阶数学预测核心 — 分数阶微积分/Langevin/Edgeworth/熵/微分几何
修复版: 用累积收益替代直接外推，防数值溢出
"""
import numpy as np
from scipy import ndimage, stats
from scipy.special import gamma as gamma_func

def safe_pred(price, log_ret, cum=False):
    """安全的预测转换: log→price, 限制±50%范围"""
    if not cum:
        p = price * np.exp(np.clip(np.cumsum(log_ret), -0.7, 0.7))
    else:
        p = price * np.exp(np.clip(log_ret, -0.7, 0.7))
    return np.clip(p, price*0.5, price*2.0)

class FractionalPredictor:
    """分数阶微积分 — Grunwald-Letnikov + Hurst指数"""
    def predict(self, prices, horizon=96, window=500):
        prices = np.asarray(prices[-window:])
        log_p = np.log(prices)
        hurst = self._hurst(log_p)
        d = hurst - 0.5
        frac_deriv = self._grunwald_letnikov(log_p, d, n_terms=30)
        # Extrapolate fractional trend
        last_deriv = frac_deriv[-min(10,len(frac_deriv)):].mean()
        # Build step returns
        step_ret = last_deriv * np.ones(horizon) / len(prices) * horizon * 0.5
        pred = safe_pred(prices[-1], step_ret)
        # Confidence bands
        resid_std = np.std(np.diff(frac_deriv[-100:])) * 3
        upper_ret = step_ret + resid_std
        lower_ret = step_ret - resid_std
        lower = safe_pred(prices[-1], lower_ret)
        upper = safe_pred(prices[-1], upper_ret)
        regime = 'LONG_MEMORY' if hurst > 0.55 else ('MEAN_REVERT' if hurst < 0.45 else 'RANDOM')
        return pred, lower, upper, regime, {'hurst': hurst, 'd': d}

    def _hurst(self, ts):
        lags = range(2, min(len(ts)//2, 80))
        rs = []
        for lag in lags:
            segs = len(ts)//lag
            if segs < 2: break
            rs_seg = []
            for i in range(segs):
                seg = ts[i*lag:(i+1)*lag]
                if len(seg)<4: continue
                dev = seg-np.mean(seg)
                cumdev = np.cumsum(dev)
                R = max(cumdev)-min(cumdev)
                S = np.std(seg)
                if S>1e-10: rs_seg.append(R/S)
            if rs_seg: rs.append(np.mean(rs_seg))
        if len(rs)<4: return 0.5
        return np.polyfit(np.log(lags[:len(rs)]), np.log(rs),1)[0]

    def _grunwald_letnikov(self, x, alpha, n_terms=30):
        n = min(n_terms, len(x)-1)
        result = np.zeros(len(x)-n)
        for k in range(n):
            w = (-1)**k * gamma_func(alpha+1)/(gamma_func(k+1)*gamma_func(alpha-k+1))
            if not np.isnan(w) and not np.isinf(w):
                result += w * np.roll(x, k)[n:]
        return result / (1.0**alpha)


class LangevinPredictor:
    """Langevin: dS=-∇V(S)dt+√(2D)dW, KDE势函数"""
    def predict(self, prices, horizon=96, window=500):
        p = np.asarray(prices[-window:])
        rets = np.diff(np.log(p))
        D = max(np.var(rets)/2, 1e-8)
        # KDE potential
        log_p = np.log(p)
        kde = stats.gaussian_kde(log_p[-200:], bw_method='scott')
        x_grid = np.linspace(log_p[-200:].min()-0.05, log_p[-200:].max()+0.05, 100)
        V = -np.log(np.maximum(kde(x_grid), 1e-10))
        dV = np.gradient(V, x_grid[1]-x_grid[0])
        cur_idx = np.argmin(np.abs(x_grid-log_p[-1]))
        drift = -dV[cur_idx]
        # Daily drift scaled to step size
        mu_step = drift / len(prices) * horizon * 0.3
        sigma_step = np.sqrt(2*D) * np.sqrt(1/len(prices)*horizon) * 0.3
        step_rets = np.random.RandomState(42).randn(horizon)*sigma_step + mu_step
        pred = safe_pred(prices[-1], step_rets)
        sigma_path = sigma_step*np.sqrt(np.arange(1,horizon+1))
        lower = safe_pred(prices[-1], step_rets-2*sigma_path)
        upper = safe_pred(prices[-1], step_rets+2*sigma_path)
        well_depth = V.max()-V.min()
        regime = 'STRONG_MEAN' if well_depth>3 else ('WEAK_MEAN' if well_depth>1 else 'DIFFUSIVE')
        return pred, lower, upper, regime, {'D': D, 'well_depth': well_depth, 'drift': drift}


class EdgeworthPredictor:
    """Edgeworth展开→非正态分布→概率区间"""
    def predict(self, prices, horizon=96, window=500):
        p = np.asarray(prices[-window:])
        rets = np.diff(np.log(p))
        mu_d = np.mean(rets); sigma_d = np.std(rets)
        skew = stats.skew(rets); kurt = stats.kurtosis(rets, fisher=True)
        # Edgeworth density
        z_range = np.linspace(-4, 4, 400)
        pdf = stats.norm.pdf(z_range)*(1+skew/6*(z_range**3-3*z_range)
               +kurt/24*(z_range**4-6*z_range**2+3)
               +skew**2/72*(z_range**6-15*z_range**4+45*z_range**2-15))
        pdf = np.maximum(pdf, 0); pdf /= np.trapz(pdf, z_range)
        cdf = np.cumsum(pdf)*(z_range[1]-z_range[0]); cdf /= cdf[-1]
        q025 = z_range[np.argmin(np.abs(cdf-0.025))]
        q500 = z_range[np.argmin(np.abs(cdf-0.5))]
        q975 = z_range[np.argmin(np.abs(cdf-0.975))]
        # Scale to horizon
        T_scale = np.sqrt(horizon)
        step_ret_mu = (mu_d + q500*sigma_d/T_scale) * np.ones(horizon)
        step_ret_lo = (mu_d + q025*sigma_d/T_scale) * np.ones(horizon)
        step_ret_hi = (mu_d + q975*sigma_d/T_scale) * np.ones(horizon)
        pred = safe_pred(prices[-1], step_ret_mu)
        lower = safe_pred(prices[-1], step_ret_lo)
        upper = safe_pred(prices[-1], step_ret_hi)
        regime = 'FAT_TAIL' if kurt>2 else ('SKEWED' if abs(skew)>0.5 else 'NORMAL')
        return pred, lower, upper, regime, {'skew': skew, 'kurt': kurt}


class EntropyRegimePredictor:
    """信息熵→体制检测→自适应预测"""
    def predict(self, prices, horizon=96, window=500):
        p = np.asarray(prices[-window:])
        rets = np.diff(np.log(p))
        ent_window = min(50, len(rets)//4)
        entropies = []
        for i in range(ent_window, len(rets)):
            seg = rets[i-ent_window:i]
            hist,_ = np.histogram(seg, bins=15, density=True)
            hist_pos = hist[hist>0]
            entropies.append(-np.sum(hist_pos*np.log(hist_pos))/np.log(15))
        entropies = np.array(entropies)
        ent_med = np.median(entropies); ent_std = np.std(entropies)
        is_high = entropies[-1]>ent_med+ent_std
        is_low = entropies[-1]<ent_med-ent_std
        recent_mu = np.mean(rets[-50:]); recent_sig = np.std(rets[-50:])
        if is_high: recent_sig*=1.5; regime='CHAOTIC'
        elif is_low: recent_sig*=0.7; regime='ORDERED'
        else: regime='STATIONARY'
        step_rets = recent_mu*np.ones(horizon) + np.random.RandomState(42).randn(horizon)*recent_sig
        pred = safe_pred(prices[-1], step_rets)
        sigma_path = recent_sig*np.sqrt(np.arange(1,horizon+1))
        lower = safe_pred(prices[-1], step_rets-2*sigma_path)
        upper = safe_pred(prices[-1], step_rets+2*sigma_path)
        return pred, lower, upper, regime, {'entropy': entropies[-1], 'regime': regime}


class SDEGeometryPredictor:
    """微分几何—曲率→拐点"""
    def predict(self, prices, horizon=96, window=500):
        p = np.asarray(prices[-window:])
        log_p = np.log(p)
        dp = np.gradient(log_p); d2p = np.gradient(dp)
        curvature = d2p/(1+dp**2)**1.5
        cur_smooth = ndimage.gaussian_filter1d(curvature, sigma=8)
        recent_cur = np.mean(cur_smooth[-20:])
        sign_changes = np.sum(np.abs(np.diff(np.sign(cur_smooth[-30:]))))/2
        # Momentum from curvature
        momentum = dp[-1] + 0.5*recent_cur
        step_rets = momentum*np.ones(horizon)*0.3
        pred = safe_pred(prices[-1], step_rets)
        sig = np.std(dp[-100:])
        sigma_path = sig*np.sqrt(np.arange(1,horizon+1))*0.3
        lower = safe_pred(prices[-1], step_rets-2*sigma_path)
        upper = safe_pred(prices[-1], step_rets+2*sigma_path)
        regime = 'REVERSAL' if sign_changes>3 else ('TRENDING' if abs(recent_cur)>0.003 else 'FLAT')
        return pred, lower, upper, regime, {'curvature': recent_cur, 'reversals': sign_changes}


class MathPredictor:
    def __init__(self):
        self.models = [
            ('FractionalCalc', FractionalPredictor()),
            ('Langevin', LangevinPredictor()),
            ('Edgeworth', EdgeworthPredictor()),
            ('EntropyRegime', EntropyRegimePredictor()),
            ('SDEGeometry', SDEGeometryPredictor()),
        ]
    def predict(self, prices, horizon_steps, weights=None):
        if weights is None: weights = [0.25, 0.2, 0.2, 0.2, 0.15]
        all_preds, all_params = [], {}
        min_len = horizon_steps
        for (name, model), w in zip(self.models, weights):
            pred, lo, hi, regime, params = model.predict(prices, horizon_steps)
            if len(pred) < min_len: min_len = len(pred)
            all_preds.append(pred)
            all_params[name] = {'regime': regime, **{k:float(v) if isinstance(v,(np.floating,np.integer)) else v for k,v in params.items()}}
        # Trim to common length
        all_preds = [p[:min_len] for p in all_preds]
        ensemble = np.average(all_preds, axis=0, weights=weights)
        ensemble_lo = np.min(all_preds, axis=0)
        ensemble_hi = np.max(all_preds, axis=0)
        return ensemble, ensemble_lo, ensemble_hi, all_params
