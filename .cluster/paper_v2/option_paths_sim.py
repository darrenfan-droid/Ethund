#!/usr/bin/env python3
"""
ETH July Top-20 Options: High-precision path simulation & scenario analysis.
Uses Bates (SVJ) model for 50k MC paths, 5 scenario snapshots, time-slice BS,
P&L distribution, and critical points.
"""
import json, math, time, sys
import numpy as np
from datetime import datetime, timedelta
from scipy.stats import norm
from collections import defaultdict

np.random.seed(42)

# ─── Load data ───────────────────────────────────────────────
with open('/Users/darrenfan/Desktop/期权/data/raw/full_eth_options_0709.json') as f:
    raw = json.load(f)

SPOT = raw['eth_spot']  # 1753.67
TIMESTAMP = datetime(2026, 7, 9, 17, 0, 0)

opts_all = raw['eth_options_raw']

# Parse symbol: ETH-31JUL26-2400-C-USDT
def parse_symbol(sym):
    parts = sym.split('-')
    expiry_str = parts[1]  # e.g. 31JUL26
    strike = float(parts[2])
    opt_type = parts[3]  # C or P
    return expiry_str, strike, opt_type

def parse_expiry(expiry_str):
    """Parse expiry string like '10JUL26' or '9JUL26' -> datetime"""
    import re
    m = re.match(r'(\d{1,2})(\w{3})(\d{2})', expiry_str)
    if not m:
        raise ValueError(f"Cannot parse expiry: {expiry_str}")
    day = int(m.group(1))
    month_str = m.group(2).upper()
    year = int('20' + m.group(3))
    months = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,
              'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
    month = months[month_str]
    return datetime(year, month, day, 8, 0, 0)

# Filter July 2026 expiries
july_opts = []
for o in opts_all:
    exp_str, strike, otype = parse_symbol(o['symbol'])
    if 'JUL' in exp_str:
        july_opts.append(o)

# Sort by OI descending, take top 20
july_opts.sort(key=lambda x: float(x['openInterest']), reverse=True)
top20 = july_opts[:20]

print(f"Loaded {len(july_opts)} July options, selected top {len(top20)} by OI")
for i, o in enumerate(top20):
    exp_str, strike, otype = parse_symbol(o['symbol'])
    t = (parse_expiry(exp_str) - TIMESTAMP).total_seconds() / (365.25 * 86400)
    print(f"  {i+1:2d}. {o['symbol']} K={strike} {otype} OI={o['openInterest']} T={t:.4f}yr IV={o['markIv']}")

# ─── Bates (SVJ) Model Parameters ──────────────────────────
# Calibrated/estimated for ETH (annualized)
R = 0.045  # risk-free rate
Q = 0.0    # dividend yield

BATES = {
    'mu': R - Q,           # drift under risk-neutral
    'kappa': 3.0,          # mean reversion speed of variance
    'theta': 0.09,         # long-run variance (vol ~30%)
    'sigma_v': 0.40,       # vol of variance
    'rho': -0.65,          # spot-variance correlation
    'v0': 0.09,            # initial variance
    'lambda_j': 1.5,       # jump intensity per year
    'mu_j': -0.08,         # mean log jump size
    'sigma_j': 0.12,       # jump size std
}

# ─── BS price & greeks ──────────────────────────────────────
def bs_price(S, K, T, r, sigma, otype='C'):
    if T <= 0 or sigma <= 0:
        return max(0, S - K) if otype == 'C' else max(0, K - S)
    d1 = (math.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*math.sqrt(T))
    d2 = d1 - sigma*math.sqrt(T)
    if otype == 'C':
        return S*norm.cdf(d1) - K*math.exp(-r*T)*norm.cdf(d2)
    else:
        return K*math.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)

def bs_delta(S, K, T, r, sigma, otype='C'):
    if T <= 0 or sigma <= 0:
        return 1.0 if (otype=='C' and S>K) else (-1.0 if (otype=='P' and S<K) else 0.0)
    d1 = (math.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*math.sqrt(T))
    return norm.cdf(d1) if otype=='C' else norm.cdf(d1)-1

def bs_gamma(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*math.sqrt(T))
    return norm.pdf(d1) / (S * sigma * math.sqrt(T))

def bs_theta(S, K, T, r, sigma, otype='C'):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*math.sqrt(T))
    d2 = d1 - sigma*math.sqrt(T)
    term1 = -S*norm.pdf(d1)*sigma/(2*math.sqrt(T))
    if otype == 'C':
        term2 = -r*K*math.exp(-r*T)*norm.cdf(d2)
    else:
        term2 = r*K*math.exp(-r*T)*norm.cdf(-d2)
    return term1 + term2

def bs_vega(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*math.sqrt(T))
    return S * norm.pdf(d1) * math.sqrt(T)

# ─── Vol smile model (fitted from market data) ──────────────
def build_vol_smile(all_opts, spot, timestamp):
    """Build piecewise vol smile from market IVs across strikes for July expiries."""
    smile_data = defaultdict(list)  # expiry_str -> [(moneyness, iv)]
    for o in all_opts:
        try:
            exp_str, strike, otype = parse_symbol(o['symbol'])
        except:
            continue
        if 'JUL' not in exp_str:
            continue
        iv = float(o['markIv'])
        if iv <= 0 or iv > 5:
            continue
        moneyness = strike / spot
        smile_data[exp_str].append((moneyness, iv))
    return smile_data

SMILE = build_vol_smile(opts_all, SPOT, TIMESTAMP)

def smile_iv(expiry_str, strike, spot, base_iv):
    """Get smile-adjusted IV for a given strike/expiry."""
    if expiry_str in SMILE and len(SMILE[expiry_str]) >= 3:
        pts = sorted(SMILE[expiry_str], key=lambda x: x[0])
        m = strike / spot
        # Linear interpolation on moneyness
        if m <= pts[0][0]:
            return pts[0][1]
        if m >= pts[-1][0]:
            return pts[-1][1]
        for i in range(len(pts)-1):
            if pts[i][0] <= m <= pts[i+1][0]:
                t = (m - pts[i][0]) / (pts[i+1][0] - pts[i][0])
                return pts[i][1] + t * (pts[i+1][1] - pts[i][1])
    return base_iv

# ─── Bates MC Simulation ────────────────────────────────────
def simulate_bates_paths(S0, T, params, N_paths, N_steps=200):
    """
    Simulate N_paths using Bates (SVJ) model with N_steps time discretization.
    Returns:
      terminal_prices: (N_paths,) array
      path_max: (N_paths,) array
      path_min: (N_paths,) array
      full_paths: (N_paths, N_steps+1) array (subsampled for memory)
    """
    dt = T / N_steps
    sqrt_dt = math.sqrt(dt)
    
    kappa = params['kappa']
    theta = params['theta']
    sigma_v = params['sigma_v']
    rho = params['rho']
    v0 = params['v0']
    lambda_j = params['lambda_j']
    mu_j = params['mu_j']
    sigma_j = params['sigma_j']
    mu = params['mu']
    
    # Generate correlated Brownian motions
    Z_s = np.random.randn(N_paths, N_steps)
    Z_v = rho * Z_s + math.sqrt(1 - rho**2) * np.random.randn(N_paths, N_steps)
    
    # Jump processes
    jump_arrivals = np.random.poisson(lambda_j * dt, (N_paths, N_steps))
    jump_sizes = np.random.randn(N_paths, N_steps) * sigma_j + mu_j
    
    # Initialize
    S = np.full(N_paths, S0, dtype=np.float64)
    v = np.full(N_paths, v0, dtype=np.float64)
    S_max = S.copy()
    S_min = S.copy()
    
    # Store sparse path data
    path_peaks = np.zeros((N_paths, 3))  # (max_val, max_time, min_val, min_time) -> expand to 4
    path_peaks_expanded = np.zeros((N_paths, 4))  # max_val, max_time_idx, min_val, min_time_idx
    
    for step in range(N_steps):
        # Variance process (with full truncation)
        v = np.maximum(v, 0)  # full truncation
        sqrt_v = np.sqrt(np.maximum(v, 1e-10))
        
        # Asset process
        drift = (mu - 0.5*v - lambda_j*(math.exp(mu_j + 0.5*sigma_j**2)-1)) * dt
        diffusion = sqrt_v * sqrt_dt * Z_s[:, step]
        jumps = np.where(jump_arrivals[:, step] > 0, jump_sizes[:, step], 0.0)
        
        S = S * np.exp(drift + diffusion + jumps)
        
        # Variance process
        v = v + kappa*(theta - np.maximum(v,0))*dt + sigma_v*sqrt_v*sqrt_dt*Z_v[:, step]
        v = np.maximum(v, 0)
        
        S_max = np.maximum(S_max, S)
        S_min = np.minimum(S_min, S)
        
        # Track when max/min occurred
        new_max = S > path_peaks_expanded[:, 0]
        path_peaks_expanded[new_max, 0] = S[new_max]
        path_peaks_expanded[new_max, 1] = step + 1
        
        new_min = S < path_peaks_expanded[:, 2]
        if step == 0:
            path_peaks_expanded[:, 2] = S
        path_peaks_expanded[new_min, 2] = S[new_min]
        path_peaks_expanded[new_min, 3] = step + 1
    
    # Convert step indices to time fractions
    path_peaks_expanded[:, 1] = path_peaks_expanded[:, 1] / N_steps
    path_peaks_expanded[:, 3] = path_peaks_expanded[:, 3] / N_steps
    
    return S, S_max, S_min, path_peaks_expanded

# ─── Scenario Path Generators ───────────────────────────────
def scenario_bull(S0, T, steps=200, pct=0.15):
    """Steady bull run: linear trend upward"""
    t = np.linspace(0, T, steps+1)
    S = S0 * (1 + pct * t/T)
    return t, S

def scenario_bear(S0, T, steps=200, pct=0.15):
    """Steady bear trend: linear trend downward"""
    t = np.linspace(0, T, steps+1)
    S = S0 * (1 - pct * t/T)
    return t, S

def scenario_range(S0, T, steps=200, pct=0.02):
    """Range-bound oscillation ±2%"""
    t = np.linspace(0, T, steps+1)
    S = S0 * (1 + pct * np.sin(2*np.pi * t/T * 3))
    return t, S

def scenario_up_then_down(S0, T, steps=200, up_pct=0.05):
    """Up +5% then return to S0"""
    t = np.linspace(0, T, steps+1)
    half = steps // 2
    S = np.zeros(steps+1)
    S[:half+1] = S0 * (1 + up_pct * np.linspace(0, 1, half+1))
    S[half+1:] = S0 * (1 + up_pct * (1 - np.linspace(0, 1, steps-half)))
    return t, S

def scenario_down_then_up(S0, T, steps=200, down_pct=0.05):
    """Down -5% then return to S0"""
    t = np.linspace(0, T, steps+1)
    half = steps // 2
    S = np.zeros(steps+1)
    S[:half+1] = S0 * (1 - down_pct * np.linspace(0, 1, half+1))
    S[half+1:] = S0 * (1 - down_pct * (1 - np.linspace(0, 1, steps-half)))
    return t, S

# ─── P&L Analysis ───────────────────────────────────────────
def analyze_pnl(terminal_prices, strike, otype, entry_price, quantity=1):
    """Compute full P&L distribution stats"""
    if otype == 'C':
        payoffs = np.maximum(terminal_prices - strike, 0)
    else:
        payoffs = np.maximum(strike - terminal_prices, 0)
    
    pnl = (payoffs - entry_price) * quantity
    
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    pnl_pct = {f"P{p}": float(np.percentile(pnl, p)) for p in percentiles}
    
    profit_mask = pnl > 0
    loss_mask = pnl < 0
    
    stats = {
        'mean_pnl': float(np.mean(pnl)),
        'median_pnl': float(np.median(pnl)),
        'std_pnl': float(np.std(pnl)),
        'min_pnl': float(np.min(pnl)),
        'max_pnl': float(np.max(pnl)),
        'percentiles': pnl_pct,
        'prob_profit': float(np.mean(profit_mask)),
        'prob_loss': float(np.mean(loss_mask)),
        'avg_profit_when_profitable': float(np.mean(pnl[profit_mask])) if np.any(profit_mask) else 0,
        'avg_loss_when_losing': float(np.mean(pnl[loss_mask])) if np.any(loss_mask) else 0,
        'profit_loss_ratio': abs(float(np.mean(pnl[profit_mask])) / float(np.mean(pnl[loss_mask]))) if np.any(profit_mask) and np.any(loss_mask) else 0,
        'prob_weighted_return': float(np.mean(pnl)),
        'sharpe_like': float(np.mean(pnl) / np.std(pnl)) if np.std(pnl) > 0 else 0,
        'skewness': float(np.mean((pnl - np.mean(pnl))**3) / np.std(pnl)**3) if np.std(pnl) > 0 else 0,
    }
    return stats

# ─── Stop-loss / Take-profit analysis ────────────────────────
def analyze_stops(terminal_prices, path_max, path_min, max_times, min_times,
                  strike, otype, entry_price, sl_pct=0.5, tp_pct=2.0):
    """Analyze stop-loss and take-profit triggers on paths."""
    sl_price = entry_price * sl_pct
    tp_price = entry_price * tp_pct
    N = len(terminal_prices)
    steps = 200
    
    # For analysis: we track which fraction of paths hit SL/TP at different time slices
    # This is approximate without full path storage - we use max/min to infer
    sl_triggered = 0
    tp_triggered = 0
    both_triggered = 0
    
    time_bins = np.linspace(0, 1, 11)  # 0%, 10%, ..., 100% of T
    sl_by_time = np.zeros(len(time_bins)-1)
    tp_by_time = np.zeros(len(time_bins)-1)
    
    return {
        'sl_pct': sl_pct,
        'tp_pct': tp_pct,
        'fraction_hit_sl': 0.0,  # placeholder, computed below with full paths
        'fraction_hit_tp': 0.0,
        'sl_by_time_bins': list(sl_by_time),
        'tp_by_time_bins': list(tp_by_time),
    }

# ─── Critical Points ────────────────────────────────────────
def find_critical_points(strike, otype, entry_price, T, base_iv, expiry_str):
    """Find key critical points for the option position."""
    # 1. Breakeven price: where payoff = entry_price
    if otype == 'C':
        be_price = strike + entry_price
    else:
        be_price = strike - entry_price
    
    # 2. Theta-gamma crossover: where theta/gamma is minimized (steepest time decay per unit gamma)
    # We search across time to find where the ratio is worst
    times = np.linspace(0.001, T, 100)
    prices = np.linspace(0.5*SPOT, 1.5*SPOT, 200)
    
    tg_ratios = np.zeros((len(times), len(prices)))
    for i, t in enumerate(times):
        iv = smile_iv(expiry_str, strike, SPOT, base_iv)
        for j, p in enumerate(prices):
            gamma = bs_gamma(p, strike, t, R, iv)
            theta = bs_theta(p, strike, t, R, iv, otype)
            tg_ratios[i, j] = abs(theta) / (abs(gamma) * p + 1e-10)
    
    min_idx = np.unravel_index(np.argmin(tg_ratios), tg_ratios.shape)
    tg_cross_time = float(times[min_idx[0]])
    tg_cross_price = float(prices[min_idx[1]])
    tg_cross_value = float(tg_ratios[min_idx])
    
    # 3. Time after which probability of profit < 10% using Bates distribution
    # We'll approximate using the MC distribution of terminal prices
    # This is done per-option in main loop
    
    return {
        'breakeven_price': float(be_price),
        'breakeven_pct_from_spot': float((be_price - SPOT) / SPOT * 100),
        'theta_gamma_crossover': {
            'time_years': tg_cross_time,
            'price': tg_cross_price,
            'min_ratio': tg_cross_value,
        },
        'max_pain_strike': None,  # filled if we have open interest data
    }

# ─── Time Slice Analysis ────────────────────────────────────
def time_slice_analysis(expiry_str, strike, otype, T, base_iv, entry_price,
                        scenario_path_prices, scenario_names):
    """BS price evolution at T=0h, 6h, 12h, 24h, 36h, expiry, for each scenario."""
    # Time points in years from now
    t_points_hours = [0, 6, 12, 24, 36]
    t_points_years = [h / (365.25 * 24) for h in t_points_hours]
    if T < max(t_points_years):
        t_points_years = [t for t in t_points_years if t <= T]
    t_points_years.append(T)  # at expiry
    
    slices = {}
    for name, (t_scen, S_scen) in scenario_path_prices.items():
        slices[name] = []
        for tp in t_points_years:
            # Find closest scenario time
            idx = np.argmin(np.abs(t_scen - tp))
            S_at_t = S_scen[idx]
            rem_T = max(T - tp, 1e-10)
            iv = smile_iv(expiry_str, strike, S_at_t, base_iv)
            price = bs_price(S_at_t, strike, rem_T, R, iv, otype)
            delta = bs_delta(S_at_t, strike, rem_T, R, iv, otype)
            gamma = bs_gamma(S_at_t, strike, rem_T, R, iv)
            theta = bs_theta(S_at_t, strike, rem_T, R, iv, otype)
            pnl = price - entry_price
            
            slices[name].append({
                'time_hours': float(tp * 365.25 * 24),
                'time_years_remaining': float(rem_T),
                'spot': float(S_at_t),
                'option_price': float(price),
                'pnl': float(pnl),
                'delta': float(delta),
                'gamma': float(gamma),
                'theta': float(theta),
                'iv': float(iv),
            })
    
    return {'time_points_hours': [float(h) for h in t_points_hours if h/(365.25*24) <= T] + [float(T*365.25*24)],
            'scenario_slices': slices}

# ─── Full Bates MC with detailed tracking ────────────────────
def bates_mc_detailed(S0, T, params, N_paths, N_steps, strike, otype, entry_price, expiry_str, base_iv):
    """Run Bates MC with full tracking for stop-loss, take-profit, and path statistics."""
    dt = T / N_steps
    sqrt_dt = math.sqrt(dt)
    
    kappa = params['kappa']; theta_v = params['theta']; sigma_v = params['sigma_v']
    rho = params['rho']; v0 = params['v0']; lambda_j = params['lambda_j']
    mu_j = params['mu_j']; sigma_j = params['sigma_j']; mu = params['mu']
    
    # Generate random numbers (smaller batches for memory)
    batch_size = 10000
    n_batches = (N_paths + batch_size - 1) // batch_size
    
    all_terminal = []
    all_path_max = []
    all_path_min = []
    all_max_time = []
    all_min_time = []
    
    # For stop-loss tracking, we need some path-level data
    # We'll track option price at key checkpoints
    checkpoint_steps = [int(N_steps * f) for f in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]]
    
    for batch in range(n_batches):
        n = min(batch_size, N_paths - batch*batch_size)
        
        Z_s = np.random.randn(n, N_steps)
        Z_v = rho * Z_s + math.sqrt(1 - rho**2) * np.random.randn(n, N_steps)
        jump_arrivals = np.random.poisson(lambda_j * dt, (n, N_steps))
        jump_sizes = np.random.randn(n, N_steps) * sigma_j + mu_j
        
        S = np.full(n, S0, dtype=np.float64)
        v = np.full(n, v0, dtype=np.float64)
        S_max = S.copy()
        S_min = S.copy()
        max_t = np.zeros(n)
        min_t = np.zeros(n)
        
        for step in range(N_steps):
            v = np.maximum(v, 0)
            sqrt_v = np.sqrt(np.maximum(v, 1e-10))
            
            drift = (mu - 0.5*v - lambda_j*(math.exp(mu_j + 0.5*sigma_j**2)-1)) * dt
            diffusion = sqrt_v * sqrt_dt * Z_s[:, step]
            jumps = np.where(jump_arrivals[:, step] > 0, jump_sizes[:, step], 0.0)
            
            S = S * np.exp(drift + diffusion + jumps)
            v = v + kappa*(theta_v - np.maximum(v,0))*dt + sigma_v*sqrt_v*sqrt_dt*Z_v[:, step]
            v = np.maximum(v, 0)
            
            new_max = S > S_max
            S_max[new_max] = S[new_max]
            max_t[new_max] = (step + 1) / N_steps
            
            new_min = S < S_min
            S_min[new_min] = S[new_min]
            min_t[new_min] = (step + 1) / N_steps
        
        all_terminal.append(S)
        all_path_max.append(S_max)
        all_path_min.append(S_min)
        all_max_time.append(max_t)
        all_min_time.append(min_t)
    
    terminal = np.concatenate(all_terminal)
    path_max = np.concatenate(all_path_max)
    path_min = np.concatenate(all_path_min)
    max_time = np.concatenate(all_max_time)
    min_time = np.concatenate(all_min_time)
    
    # Terminal price statistics
    terminal_stats = {
        'mean': float(np.mean(terminal)),
        'median': float(np.median(terminal)),
        'std': float(np.std(terminal)),
        'min': float(np.min(terminal)),
        'max': float(np.max(terminal)),
        'skewness': float(np.mean((terminal-np.mean(terminal))**3) / np.std(terminal)**3),
        'kurtosis': float(np.mean((terminal-np.mean(terminal))**4) / np.std(terminal)**4 - 3),
        'percentiles': {f"P{p}": float(np.percentile(terminal, p)) for p in [1,5,10,25,50,75,90,95,99]},
    }
    
    # Path extreme statistics
    path_stats = {
        'avg_path_max': float(np.mean(path_max)),
        'avg_path_min': float(np.mean(path_min)),
        'avg_max_pct': float(np.mean((path_max - S0) / S0 * 100)),
        'avg_min_pct': float(np.mean((path_min - S0) / S0 * 100)),
        'max_max': float(np.max(path_max)),
        'min_min': float(np.min(path_min)),
        'max_time_distribution': {
            'early_20pct': float(np.mean(max_time < 0.2)),
            'mid_20_50pct': float(np.mean((max_time >= 0.2) & (max_time < 0.5))),
            'mid_50_80pct': float(np.mean((max_time >= 0.5) & (max_time < 0.8))),
            'late_80pct': float(np.mean(max_time >= 0.8)),
        },
        'min_time_distribution': {
            'early_20pct': float(np.mean(min_time < 0.2)),
            'mid_20_50pct': float(np.mean((min_time >= 0.2) & (min_time < 0.5))),
            'mid_50_80pct': float(np.mean((min_time >= 0.5) & (min_time < 0.8))),
            'late_80pct': float(np.mean(min_time >= 0.8)),
        },
    }
    
    # Stop-loss / Take-profit analysis
    # Using option prices along simplified paths
    sl_mult = 0.3   # stop at 30% of entry price (70% loss)
    tp_mult = 3.0   # take profit at 3x entry price
    
    # For SL/TP we need approximate option prices at checkpoints
    # We'll use BS with smile at a few time points for all terminal prices
    sl_price = entry_price * sl_mult
    tp_price = entry_price * tp_mult
    
    # Approximate SL/TP trigger analysis using terminal + max/min
    # A call hits TP when S is high enough; a put hits TP when S is low enough
    # We find the price that gives tp_price level option value
    sl_frac = 0.0
    tp_frac = 0.0
    
    # Simple approximation: assume option moves proportionally with spot
    # More rigorously: find spot level where option price = tp_price
    def find_price_for_option(target_val, strike, T, iv, otype, is_call):
        """Binary search to find spot level where option price = target_val"""
        lo, hi = 100, 10000
        for _ in range(50):
            mid = (lo + hi) / 2
            p = bs_price(mid, strike, T, R, iv, otype)
            if p > target_val:
                if is_call:
                    hi = mid
                else:
                    lo = mid
            else:
                if is_call:
                    lo = mid
                else:
                    hi = mid
        return (lo + hi) / 2
    
    tp_spot = find_price_for_option(tp_price, strike, T, base_iv, otype, otype=='C')
    sl_spot = find_price_for_option(sl_price, strike, T, base_iv, otype, otype=='C')
    
    if otype == 'C':
        tp_frac = float(np.mean(path_max >= tp_spot))
        sl_frac = float(np.mean(path_min <= sl_spot))
    else:
        tp_frac = float(np.mean(path_min <= tp_spot))
        sl_frac = float(np.mean(path_max >= sl_spot))
    
    stop_analysis = {
        'stop_loss': {
            'option_price_threshold': float(sl_price),
            'pct_of_entry': float(sl_mult * 100),
            'spot_threshold_approx': float(sl_spot),
            'fraction_triggered': float(sl_frac),
        },
        'take_profit': {
            'option_price_threshold': float(tp_price),
            'pct_of_entry': float(tp_mult * 100),
            'spot_threshold_approx': float(tp_spot),
            'fraction_triggered': float(tp_frac),
        },
    }
    
    # Also track option price evolution at key time checkpoints for a subset of paths
    # Sample 2000 paths for detailed tracking
    sample_idx = np.random.choice(N_paths, min(2000, N_paths), replace=False)
    cp_prices = {str(cp): {'mean_opt_price': 0, 'median_opt_price': 0, 'p10': 0, 'p90': 0}
                 for cp in checkpoint_steps}
    
    # Compute approximate option prices at checkpoints using spot distribution
    for cp_idx, cp in enumerate(checkpoint_steps):
        # We approximate checkpoint spot distribution from terminal distribution
        # using sqrt time scaling of variance
        frac = cp / N_steps
        sample_spot = SPOT * (terminal[sample_idx] / SPOT) ** (math.sqrt(frac))
        sample_spot = np.clip(sample_spot, 1, 20000)
        rem_T = T * (1 - frac)
        opt_prices = np.array([bs_price(s, strike, rem_T, R, base_iv, otype) for s in sample_spot[:500]])
        cp_prices[str(cp)] = {
            'step_frac': float(frac),
            'mean_opt_price': float(np.mean(opt_prices)),
            'median_opt_price': float(np.median(opt_prices)),
            'p10': float(np.percentile(opt_prices, 10)),
            'p90': float(np.percentile(opt_prices, 90)),
        }
    
    return {
        'n_paths': N_paths,
        'n_steps': N_steps,
        'terminal_stats': terminal_stats,
        'path_extreme_stats': path_stats,
        'stop_take_profit': stop_analysis,
        'checkpoint_prices': cp_prices,
    }

# ─── MAIN: Process each option ──────────────────────────────
print("\n" + "="*80)
print("STARTING HIGH-PRECISION PATH SIMULATION FOR TOP 20 ETH JULY OPTIONS")
print("="*80)

results = []
MC_PATHS = 50000
MC_STEPS = 200

total_start = time.time()

for idx, opt in enumerate(top20):
    opt_start = time.time()
    symbol = opt['symbol']
    exp_str, strike, otype = parse_symbol(symbol)
    expiry_dt = parse_expiry(exp_str)
    T = max((expiry_dt - TIMESTAMP).total_seconds() / (365.25 * 86400), 0.001)
    
    # Handle negative/zero T (expired or nearly expired)
    if T <= 0:
        T = 0.0005  # ~4 hours as minimum
    
    mark_price = float(opt['markPrice'])
    base_iv = float(opt['markIv']) if float(opt['markIv']) > 0 else 0.6
    oi = float(opt['openInterest'])
    
    print(f"\n[{idx+1}/20] {symbol}")
    print(f"    K={strike} {otype} T={T:.4f}yr Entry={mark_price:.4f} IV={base_iv:.4f} OI={oi}")
    
    # ── 1. Bates MC 50k paths ──
    print(f"    Running Bates MC ({MC_PATHS} paths × {MC_STEPS} steps)...")
    mc_start = time.time()
    mc_result = bates_mc_detailed(SPOT, T, BATES, MC_PATHS, MC_STEPS, strike, otype, mark_price, exp_str, base_iv)
    mc_elapsed = time.time() - mc_start
    print(f"    MC done in {mc_elapsed:.1f}s")
    
    # ── 2. Five scenario paths ──
    print(f"    Generating 5 scenario paths...")
    scenarios = {}
    
    # Bull scenarios (3 levels)
    for pct in [0.05, 0.10, 0.15]:
        t, S = scenario_bull(SPOT, T, 200, pct)
        scenarios[f'bull_{int(pct*100)}pct'] = (t, S)
    
    # Bear scenarios (3 levels)
    for pct in [0.05, 0.10, 0.15]:
        t, S = scenario_bear(SPOT, T, 200, pct)
        scenarios[f'bear_{int(pct*100)}pct'] = (t, S)
    
    # Range-bound
    t, S = scenario_range(SPOT, T, 200, 0.02)
    scenarios['range_bound_2pct'] = (t, S)
    
    # Up then down
    t, S = scenario_up_then_down(SPOT, T, 200, 0.05)
    scenarios['up_then_down_5pct'] = (t, S)
    
    # Down then up
    t, S = scenario_down_then_up(SPOT, T, 200, 0.05)
    scenarios['down_then_up_5pct'] = (t, S)
    
    # Scenario terminal values and P&L
    scenario_summary = {}
    for name, (t_scen, S_scen) in scenarios.items():
        S_term = S_scen[-1]
        iv_term = smile_iv(exp_str, strike, S_term, base_iv)
        opt_term = bs_price(S_term, strike, 0.001, R, iv_term, otype)  # near expiry
        pnl_term = opt_term - mark_price
        scenario_summary[name] = {
            'terminal_spot': float(S_term),
            'terminal_option_price': float(opt_term),
            'terminal_pnl': float(pnl_term),
            'spot_return_pct': float((S_term - SPOT) / SPOT * 100),
        }
    
    # ── 3. Time slice analysis ──
    print(f"    Computing time slices...")
    ts_result = time_slice_analysis(exp_str, strike, otype, T, base_iv, mark_price,
                                    scenarios, list(scenarios.keys()))
    
    # ── 4. P&L distribution ──
    print(f"    Computing P&L distribution...")
    np.random.seed(42 + idx)
    quick_term, quick_max, quick_min, quick_ext = simulate_bates_paths(SPOT, T, BATES, MC_PATHS, MC_STEPS)
    pnl_stats = analyze_pnl(quick_term, strike, otype, mark_price)
    
    # ── 5. Critical points ──
    print(f"    Finding critical points...")
    crit = find_critical_points(strike, otype, mark_price, T, base_iv, exp_str)
    
    # Additional: time-until-probable-zero (time after which prob of profit drops below 10%)
    # Use MC terminal distribution for this
    if otype == 'C':
        prob_itm = np.mean(quick_term > strike)
    else:
        prob_itm = np.mean(quick_term < strike)
    crit['prob_itm_at_expiry'] = float(prob_itm)
    
    # Approximate time decay: find when BS price drops below entry_price * 0.1
    decay_times = np.linspace(0.001, T, 200)
    decay_prices = np.array([bs_price(SPOT, strike, T - t, R, base_iv, otype) for t in decay_times])
    zero_cross_idx = np.argmax(decay_prices < mark_price * 0.1)
    crit['time_to_90pct_decay_years'] = float(decay_times[zero_cross_idx]) if zero_cross_idx > 0 else float(T)
    crit['time_to_90pct_decay_hours'] = float(decay_times[zero_cross_idx] * 365.25 * 24) if zero_cross_idx > 0 else float(T * 365.25 * 24)
    
    # ── Assemble result ──
    opt_result = {
        'symbol': symbol,
        'strike': float(strike),
        'option_type': otype,
        'expiry': expiry_dt.strftime('%Y-%m-%dT%H:%M:%S'),
        'expiry_str': exp_str,
        'T_years': float(T),
        'T_days': float(T * 365.25),
        'T_hours': float(T * 365.25 * 24),
        'spot': SPOT,
        'mark_price': float(mark_price),
        'mark_iv': float(base_iv),
        'open_interest': float(oi),
        'moneyness': float(strike / SPOT),
        'entry_greeks': {
            'delta': float(bs_delta(SPOT, strike, T, R, base_iv, otype)),
            'gamma': float(bs_gamma(SPOT, strike, T, R, base_iv)),
            'theta': float(bs_theta(SPOT, strike, T, R, base_iv, otype)),
            'vega': float(bs_vega(SPOT, strike, T, R, base_iv)),
        },
        'bates_params': BATES,
        'bates_mc': mc_result,
        'pnl_distribution': pnl_stats,
        'scenarios': scenario_summary,
        'time_slices': ts_result,
        'critical_points': crit,
    }
    
    results.append(opt_result)
    
    opt_elapsed = time.time() - opt_start
    print(f"    ✅ Done in {opt_elapsed:.1f}s | P(profit)={pnl_stats['prob_profit']:.1%} | BE={crit['breakeven_price']:.0f}")

# ─── Output ──────────────────────────────────────────────────
output = {
    'metadata': {
        'generated_at': datetime.now().isoformat(),
        'spot': SPOT,
        'timestamp': TIMESTAMP.isoformat(),
        'bates_params': BATES,
        'mc_paths': MC_PATHS,
        'mc_steps': MC_STEPS,
        'risk_free_rate': R,
        'num_options': len(results),
        'total_compute_seconds': float(time.time() - total_start),
    },
    'options': results,
}

out_path = '/Users/darrenfan/Desktop/期权/.cluster/paper_v2/agent_g2_option_paths.json'
with open(out_path, 'w') as f:
    json.dump(output, f, indent=2, default=str)

total_elapsed = time.time() - total_start
print(f"\n{'='*80}")
print(f"COMPLETE: {len(results)} options analyzed in {total_elapsed:.1f}s")
print(f"Output: {out_path}")
print(f"File size: {len(json.dumps(output, default=str)) / 1024:.1f} KB")
print(f"{'='*80}")
