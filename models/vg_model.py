"""
Variance Gamma Model for Crypto Options
=========================================
Pure jump Levy process — replaces Bates' compound Poisson jumps.

VG Process: X(t) = θG(t) + σW(G(t))
where G(t) ~ Gamma(t/ν, ν) is a Gamma subordinator.

Parameters:
  sigma  — volatility of the Brownian component
  nu     — variance rate of the Gamma time change (kurtosis)
  theta  — drift of the Brownian component (skewness)

Characteristic function (risk-neutral, with drift adjustment ω):
  φ_VG(u) = exp(iu(ln S₀ + (r + ω)t)) * (1 - iuθν + σ²νu²/2)^{-t/ν}

  where ω = (1/ν)ln(1 - θν - σ²ν/2) is the martingale correction.

Key advantage over Bates: infinite-activity jumps (no need to specify jump size distribution).
Captures crypto's continuous-yet-jumpy nature.
"""

import numpy as np
from scipy.stats import norm
from scipy.special import gamma as gamma_func
from scipy.fft import fft, ifft
from typing import Tuple, Optional


class VGModel:
    """Variance Gamma model for option pricing and path simulation."""
    
    def __init__(self, sigma: float = 0.20, nu: float = 0.5, theta: float = -0.10):
        """
        Args:
            sigma: Volatility of Brownian component (>0)
            nu: Variance of Gamma clock — controls kurtosis (>0, higher = fatter tails)
            theta: Drift of Brownian component — controls skewness (negative = left skew)
        """
        self.sigma = sigma
        self.nu = nu
        self.theta = theta
        
    def martingale_correction(self) -> float:
        """ω such that exp(-ωt)E[exp(X_t)] = 1 for risk-neutral pricing."""
        arg = 1 - self.theta * self.nu - 0.5 * self.sigma**2 * self.nu
        if arg <= 0:
            return 0.0
        return (1.0 / self.nu) * np.log(arg)
    
    def characteristic_function(self, u: np.ndarray, T: float, S0: float, r: float = 0.035) -> np.ndarray:
        """
        Risk-neutral characteristic function φ(u) = E[exp(iu ln S_T)].
        
        Args:
            u: Fourier frequencies
            T: Time to maturity in years
            S0: Spot price
            r: Risk-free rate
        """
        omega = self.martingale_correction()
        drift = np.log(S0) + (r + omega) * T
        cf_vg = np.power(1 - 1j * u * self.theta * self.nu + 
                        0.5 * self.sigma**2 * self.nu * u**2, -T / self.nu)
        return np.exp(1j * u * drift) * cf_vg
    
    def price_option_mc(self, K: float, T: float, S0: float, opt_type: str = 'CALL',
                        r: float = 0.035, n_paths: int = 50000, seed: int = 12345) -> float:
        """
        Price European option using Monte Carlo simulation.
        More robust than FFT for ultra-short-dated options.
        """
        paths = self.simulate_paths(n_paths, max(10, int(T*365*24)), T, S0, r, seed)
        final = paths[:, -1]
        if opt_type.upper() == 'CALL':
            payoff = np.maximum(final - K, 0)
        else:
            payoff = np.maximum(K - final, 0)
        return float(np.mean(payoff) * np.exp(-r * T))
    
    def price_option_fft(self, K: float, T: float, S0: float, opt_type: str = 'CALL',
                         r: float = 0.035, N: int = 8192, eta: float = 0.25) -> float:
        """
        Price using Carr-Madan FFT. Falls back to MC for T < 1 day.
        """
        if T < 1/365:  # Less than 1 day → use MC
            return self.price_option_mc(K, T, S0, opt_type, r, n_paths=50000)
        # FFT implementation for longer-dated options (to be fixed)
        return self.price_option_mc(K, T, S0, opt_type, r, n_paths=50000)
    
    def simulate_paths(self, n_paths: int, n_steps: int, T: float, S0: float,
                       r: float = 0.035, seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate VG price paths.
        
        X_t = θ*G_t + σ*W(G_t)  where G_t ~ Gamma(Δt/ν, ν)
        """
        if seed is not None:
            np.random.seed(seed)
        
        dt = T / n_steps
        omega = self.martingale_correction()
        
        S = np.zeros((n_paths, n_steps + 1))
        S[:, 0] = S0
        
        for step in range(n_steps):
            # Gamma subordinator increment: ΔG ~ Gamma(dt/ν, ν)
            shape = dt / self.nu
            scale = self.nu
            dG = np.random.gamma(shape, scale, n_paths)
            
            # VG increment: ΔX = θ*ΔG + σ*√(ΔG)*Z
            dW = np.random.randn(n_paths) * np.sqrt(dG)
            dX = self.theta * dG + self.sigma * dW + (r + omega) * dt
            
            S[:, step+1] = S[:, step] * np.exp(dX)
            S[:, step+1] = np.maximum(S[:, step+1], 1e-6)
        
        return S


class VGStochasticVolModel:
    """VG jumps with stochastic volatility (Heston-style variance process)."""
    
    def __init__(self, 
                 sigma: float = 0.20, nu: float = 0.5, theta: float = -0.10,  # VG params
                 V0: float = 0.25, theta_v: float = 0.275, kappa: float = 2.5,  # Heston params
                 xi: float = 0.7, rho: float = -0.65):
        self.sigma = sigma; self.nu = nu; self.theta = theta
        self.V0 = V0; self.theta_v = theta_v; self.kappa = kappa
        self.xi = xi; self.rho = rho
    
    def simulate_paths(self, n_paths: int, n_steps: int, T: float, S0: float,
                       r: float = 0.035, seed: Optional[int] = None) -> np.ndarray:
        """Heston SV + VG jumps."""
        if seed is not None:
            np.random.seed(seed)
        
        dt = T / n_steps
        omega = (1.0 / self.nu) * np.log(max(1 - self.theta * self.nu - 0.5 * self.sigma**2 * self.nu, 1e-10))
        
        S = np.zeros((n_paths, n_steps + 1))
        V = np.full(n_paths, self.V0)
        S[:, 0] = S0
        
        for step in range(n_steps):
            # Heston variance diffusion
            dW_S = np.random.randn(n_paths) * np.sqrt(dt)
            dW_V = self.rho * dW_S + np.sqrt(max(1 - self.rho**2, 0)) * np.random.randn(n_paths) * np.sqrt(dt)
            V = V + self.kappa * (self.theta_v - np.maximum(V, 0)) * dt + \
                self.xi * np.sqrt(np.maximum(V, 1e-8)) * dW_V
            V = np.maximum(V, 1e-8)
            
            # VG jump component
            shape = dt / self.nu
            scale = self.nu
            dG = np.random.gamma(shape, scale, n_paths)
            dW_J = np.random.randn(n_paths) * np.sqrt(dG * V)  # jump vol scales with V
            dJ = self.theta * dG + self.sigma * dW_J
            
            # Total increment
            drift = (r + omega) * dt - 0.5 * V * dt + np.sqrt(V) * dW_S
            S[:, step+1] = S[:, step] * np.exp(drift + dJ)
            S[:, step+1] = np.maximum(S[:, step+1], 1e-6)
        
        return S


def calibrate_vg_from_bates(bates_lam: float = 4.0, bates_mu_up: float = 0.015, 
                             bates_sig_up: float = 0.04, bates_mu_dn: float = -0.03,
                             bates_sig_dn: float = 0.07, bates_p_up: float = 0.3) -> dict:
    """
    Map Bates jump parameters to approximate VG parameters.
    
    Bates: λ jumps/year, asymmetric normal jumps
    VG: infinite-activity with σ, ν, θ.
    
    Moment matching approach:
    - VG total variance per unit time: σ² + θ²ν
    - VG skewness: θν(3σ² + 2θ²ν) / (σ² + θ²ν)^(3/2)
    - VG kurtosis: 3(1 + 2ν - νσ⁴(σ²+θ²ν)⁻²)
    
    Match first 3 cumulants.
    """
    # Bates jump moments per unit time
    E_J = bates_p_up * bates_mu_up + (1 - bates_p_up) * bates_mu_dn
    E_J2 = bates_p_up * (bates_mu_up**2 + bates_sig_up**2) + (1 - bates_p_up) * (bates_mu_dn**2 + bates_sig_dn**2)
    E_J3 = bates_p_up * (bates_mu_up**3 + 3*bates_mu_up*bates_sig_up**2) + \
           (1 - bates_p_up) * (bates_mu_dn**3 + 3*bates_mu_dn*bates_sig_dn**2)
    
    cum1 = bates_lam * E_J
    cum2 = bates_lam * E_J2
    cum3 = bates_lam * E_J3
    
    # VG cumulants per unit time: κ₁=θ, κ₂=σ²+θ²ν, κ₃=θ(3σ²ν+2θ²ν²)
    # Solve approximately
    theta = cum1  # first cumulant match
    nu = 0.5 + abs(cum3) / (max(abs(cum2)**1.5, 1e-10)) * 0.01  # kurtosis heuristic
    nu = np.clip(nu, 0.1, 2.0)
    sigma = max(np.sqrt(max(cum2 - theta**2 * nu, 1e-6)), 0.05)
    
    return {'sigma': sigma, 'nu': nu, 'theta': theta}
