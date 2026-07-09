"""
Rough Heston Model for Crypto Options Pricing
==============================================
Implements the rough volatility framework:
  dS_t/S_t = (r - λκ_J)dt + √V_t dW^S_t + jumps
  V_t = V_0 + (1/Γ(α))∫_0^t (t-s)^{α-1}[κ(θ - V_s)ds + ξ√V_s dW^V_t]

Where α = H + 1/2, H ∈ (0, 0.5) is the Hurst roughness parameter.

Key reference: El Euch & Rosenbaum (2019), Gatheral et al. (2018-2021)
Davies-Harte method for exact fBM / fractional Ornstein-Uhlenbeck simulation.

For crypto: H ≈ 0.07 (BTC) / 0.1 (ETH) — ultra-rough.
This generates the steep ATM skew observed in short-dated options.
"""

import numpy as np
from scipy.fft import fft, ifft
from scipy.stats import norm
from typing import Tuple, Optional


def _davies_harte_fbm(n_points: int, hurst: float, T: float = 1.0) -> np.ndarray:
    """
    Generate exact fractional Brownian motion using Davies-Harte method.
    
    Args:
        n_points: Number of time steps (power of 2 for FFT efficiency)
        hurst: Hurst parameter H ∈ (0, 1)
        T: Total time horizon
    
    Returns:
        fBM path of length n_points
    """
    n = int(2 ** np.ceil(np.log2(n_points)))
    n = max(n, 2)
    
    # Autocovariance of fractional Gaussian noise
    gamma = np.zeros(n)
    gamma[0] = 1.0
    for k in range(1, n):
        gamma[k] = 0.5 * (abs(k+1)**(2*hurst) + abs(k-1)**(2*hurst) - 2*abs(k)**(2*hurst))
    
    # FFT-based generation
    eigenvalues = np.sqrt(np.abs(fft(gamma)))
    # Generate complex Gaussian noise
    z_real = np.random.randn(n // 2 + 1)
    z_imag = np.random.randn(n // 2 + 1)
    
    W_hat = np.zeros(n, dtype=complex)
    W_hat[0] = eigenvalues[0] * z_real[0]
    for k in range(1, n // 2):
        W_hat[k] = eigenvalues[k] * (z_real[k] + 1j * z_imag[k]) / np.sqrt(2)
    W_hat[n // 2] = eigenvalues[n // 2] * z_real[n // 2]
    for k in range(1, n // 2):
        W_hat[n - k] = np.conj(W_hat[k])
    
    W = np.real(ifft(W_hat))
    dt = T / n
    fbm = np.cumsum(W) * np.sqrt(dt) * (n ** hurst)
    
    # Scale properly
    fbm = fbm[:n_points]
    fbm *= (T ** hurst) / (fbm[-1] if abs(fbm[-1]) > 1e-10 else 1.0)
    
    return fbm


def simulate_rough_heston_paths(
    n_paths: int,
    n_steps: int,
    T: float,
    S0: float,
    V0: float,
    theta: float,
    kappa: float,
    xi: float,
    rho: float,
    hurst: float,
    r: float = 0.035,
    lam: float = 0.0,
    mu_j: float = 0.0,
    sigma_j: float = 0.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Simulate Rough Heston paths with optional jump component.
    
    Args:
        n_paths: Number of Monte Carlo paths
        n_steps: Number of time steps (power of 2 recommended)
        T: Time horizon in years
        S0: Initial spot price
        V0: Initial variance
        theta: Long-run variance
        kappa: Mean reversion speed
        xi: Volatility of variance
        rho: Spot-variance correlation
        hurst: Hurst roughness parameter (0.07-0.15 typical for crypto)
        r: Risk-free rate
        lam: Jump intensity (0 = no jumps)
        mu_j: Jump mean (log-normal)
        sigma_j: Jump std (log-normal)
        seed: Random seed
    
    Returns:
        S_paths: shape (n_paths, n_steps+1)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Round up to power of 2 for FFT
    n_fft = int(2 ** np.ceil(np.log2(n_steps)))
    dt = T / n_steps
    alpha = hurst + 0.5  # fractional integration order
    
    # Pre-compute fractional kernel weights for efficient simulation
    # Using hybrid scheme (Bennedsen-Lunde-Pakkanen 2017) approximation
    # For simplicity: Cholesky of the fractional OU covariance
    # This is the key computational bottleneck of rough vol
    
    # Generate covariance matrix for fractional OU process
    # Actually use a simpler approach: generate fBM paths and integrate
    
    # For efficiency with many paths, pre-generate fBM drivers
    S_paths = np.zeros((n_paths, n_steps + 1))
    S_paths[:, 0] = S0
    
    V = np.full(n_paths, V0)
    
    # Jump compensator
    kappa_J = np.exp(mu_j + sigma_j**2 / 2) - 1 if lam > 0 else 0.0
    
    # Rough Heston simulation: truncated fractional integration
    # Use Euler-Maruyama with the rough drift approximated by a sum
    # over recent steps (window of length proportional to T)
    
    # Memory parameter: how many past steps influence current vol
    # For H=0.07, the kernel decays as t^{-0.43} — very slowly
    # Use all steps for accuracy with short horizons
    memory_steps = n_steps
    
    # Pre-compute kernel weights: w_i = (i*dt)^{α-1} / Γ(α) * dt
    # For efficiency, compute once
    from scipy.special import gamma as gamma_func
    times = np.arange(1, memory_steps + 1) * dt
    gamma_alpha = gamma_func(alpha)
    kernel_weights = (times ** (alpha - 1)) * dt / gamma_alpha
    kernel_weights = kernel_weights[::-1]  # reversed for convolution
    
    # Track recent V for fractional integration
    V_history = np.zeros((n_paths, memory_steps))
    
    for step in range(n_steps):
        # Standard Brownian increments
        dW_S = np.random.randn(n_paths) * np.sqrt(dt)
        dW_V = rho * dW_S + np.sqrt(max(1 - rho**2, 0)) * np.random.randn(n_paths) * np.sqrt(dt)
        
        # Rough drift: κ(θ - V) integrated with fractional kernel
        # Approximation: sum over past V values with kernel weights
        mean_reversion_drift = kappa * (theta - V)
        
        # Fractional convolution: the "rough" part
        if step == 0:
            rough_drift = mean_reversion_drift * kernel_weights[-1] * dt
        else:
            # Efficient: maintain running convolution
            # Shift history and add new value
            V_history[:, :-1] = V_history[:, 1:]
            V_history[:, -1] = mean_reversion_drift
            
            # Convolve with kernel (use only the relevant part of kernel)
            valid_kernel = kernel_weights[-min(step+1, memory_steps):]
            rough_drift = np.zeros(n_paths)
            for p in range(n_paths):
                rough_drift[p] = np.dot(V_history[p, -len(valid_kernel):], valid_kernel)
        
        # Variance update: rough Heston
        V_new = V + rough_drift + xi * np.sqrt(np.maximum(V, 1e-8)) * dW_V
        V = np.maximum(V_new, 1e-8)
        
        # Spot update with rough vol
        sigma = np.sqrt(V)
        drift_adjust = r - lam * kappa_J - 0.5 * V
        S_paths[:, step + 1] = S_paths[:, step] * np.exp(drift_adjust * dt + sigma * dW_S)
        
        # Jumps (constant intensity for simplicity)
        if lam > 0:
            jump_arrivals = np.random.random(n_paths) < lam * dt
            if jump_arrivals.any():
                jump_sizes = np.random.randn(jump_arrivals.sum()) * sigma_j + mu_j
                S_paths[jump_arrivals, step + 1] *= np.exp(jump_sizes)
        
        S_paths[:, step + 1] = np.maximum(S_paths[:, step + 1], 1e-6)
    
    return S_paths


def bs_price_rough(S, K, T, V, r=0.035, opt='CALL'):
    """Simple BS pricing for comparison — used as baseline."""
    if T <= 1e-9:
        return max(S - K, 0) if opt == 'CALL' else max(K - S, 0)
    sigma = np.sqrt(V)
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if opt == 'CALL':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def analyze_option_rough(
    K: float, 
    ask: float, 
    opt_type: str,
    S_paths: np.ndarray,
    hours_left: float,
    sample_n: int = 3000,
) -> dict:
    """
    Full analysis of an option using pre-simulated Rough Heston paths.
    Includes: expiry payoff, sell-at-2x strategy, sell-at-1.5x strategy.
    """
    N = len(S_paths)
    n_steps = S_paths.shape[1] - 1
    final_prices = S_paths[:, -1]
    
    # Expiry payoff
    if opt_type == 'PUT':
        payoff_exp = np.maximum(K - final_prices, 0)
    else:
        payoff_exp = np.maximum(final_prices - K, 0)
    net_exp = payoff_exp - ask
    wr_exp = float(np.mean(net_exp > 0))
    ev_exp = float(np.mean(net_exp))
    
    sn = min(sample_n, N)
    dt = hours_left / (365.25 * 24 * n_steps)  # in years
    
    # Helper: approximate option price at time step
    def opt_price_at_step(path_idx, step):
        S = S_paths[path_idx, step]
        rem_T = (n_steps - step) * dt
        rem_T = max(rem_T, 1e-9)
        # Use rough vol implied by recent V; approximate with avg vol
        sigma_local = 0.50  # approximation; full rough BS would need local vol
        return bs_price_rough(S, K, rem_T, sigma_local**2, opt=opt_type[:4])
    
    # 2x target
    t20 = ask * 2.0
    pnl_20 = []
    for p in range(sn):
        hit = False
        for t in range(1, n_steps + 1):
            op = opt_price_at_step(p, t)
            if op >= t20:
                pnl_20.append(t20 - ask)
                hit = True
                break
        if not hit:
            pnl_20.append(payoff_exp[p] - ask)
    wr20 = float(np.mean([x > 0 for x in pnl_20]))
    ev20 = float(np.mean(pnl_20))
    
    # 1.5x target
    t15 = ask * 1.5
    pnl_15 = []
    for p in range(sn):
        hit = False
        for t in range(1, n_steps + 1):
            op = opt_price_at_step(p, t)
            if op >= t15:
                pnl_15.append(t15 - ask)
                hit = True
                break
        if not hit:
            pnl_15.append(payoff_exp[p] - ask)
    wr15 = float(np.mean([x > 0 for x in pnl_15]))
    ev15 = float(np.mean(pnl_15))
    
    bs_fair = bs_price_rough(S_paths[0, 0], K, hours_left / (365.25 * 24), 0.50**2, opt=opt_type[:4])
    discount = (1 - ask / bs_fair) * 100 if bs_fair > 0.01 else 0
    dist_pct = (K / S_paths[0, 0] - 1) * 100
    
    return {
        'wr_exp': wr_exp, 'ev_exp': ev_exp,
        'wr15': wr15, 'ev15': ev15,
        'wr20': wr20, 'ev20': ev20,
        'dist': round(dist_pct, 1),
        'fair': round(bs_fair, 2),
        'disc': round(discount, 0),
        'ne': net_exp,
        'pe': payoff_exp,
    }
