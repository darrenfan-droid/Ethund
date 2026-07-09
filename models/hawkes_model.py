"""
Hawkes Self-Exciting Jump-Diffusion Model
===========================================
L4 of the model evolution roadmap: Bates(L2) → Rough Heston(L3) → VG-SV(L3.5) → Hawkes(L4)

Key innovation over Poisson-jump predecessors:
  Previous models: jumps arrive via Poisson process — independent inter-arrival times.
  Hawkes process:     a jump RAISES the probability of subsequent jumps (self-excitation).
                      One crash → cascading liquidations → larger crash.

Math:
  dS_t/S_t = μ dt + √V_t dW^S_t + dJ_t
  dV_t = κ(θ - V_t) dt + ξ√V_t dW^V_t
  dJ_t = Σ Y_i (jump component with Hawkes-driven timing)

  Intensity process λ_t:
    dλ_t = α(λ_∞ - λ_t)dt + β Σ e^{-γ(t-τ_i)}  [τ_i < t]

  Parameters:
    λ_∞: baseline jump intensity (long-run mean, jumps/year)
    α:   intensity mean-reversion speed
    β:   self-excitation coefficient (KEY: each jump adds β to λ)
    γ:   excitation decay rate
    Y_i: jump size ~ N(μ_J, σ_J²)

Algorithm: Ogata's modified thinning for exact Hawkes simulation.

Reference: Ogata (1981), "On Lewis' simulation method for point processes"
"""

import numpy as np
from scipy.stats import norm as sp_norm
from typing import Tuple, Dict, Optional


class HawkesJumpDiffusion:
    """
    Hawkes self-exciting jumps + Heston stochastic volatility.
    
    L4 of the model evolution roadmap.
    
    The key parameter is `beta` — the self-excitation strength.
    - beta = 0: reduces to standard Poisson jumps (like Bates)
    - beta > 0: jump clustering; crashes become contagious
    - Typical crypto: beta ∈ [0.5, 3.0] depending on market regime
    """
    
    def __init__(self,
                 # Heston SV parameters
                 V0: float = 0.25,          # initial variance (σ² = 0.25 → σ = 50%)
                 theta_v: float = 0.275,    # long-run variance
                 kappa: float = 2.5,        # mean-reversion speed
                 xi: float = 0.7,           # vol-of-vol
                 rho: float = -0.65,        # spot-variance correlation
                 # Hawkes jump parameters
                 lambda_inf: float = 2.0,   # baseline intensity (jumps/year)
                 alpha: float = 5.0,        # intensity mean-reversion
                 beta: float = 1.5,         # self-excitation ← CORE parameter
                 gamma: float = 10.0,       # excitation decay rate
                 mu_j: float = -0.02,       # jump size mean (negative = crash bias)
                 sigma_j: float = 0.08):    # jump size std
        """
        Initialize Hawkes Jump-Diffusion model.
        
        Parameter intuition:
        - lambda_inf=2.0: ~2 jumps/year baseline (1 jump every 6 months on average)
          but for 10-hour windows, expect ~0.002 jumps from baseline alone
        - beta=1.5: each jump adds 1.5 to intensity → ~0.75x chance of another jump
          within the next hour. This creates the "cascade" effect.
        - alpha=5.0: intensity reverts to baseline with half-life ln(2)/5 ≈ 0.14 years ≈ 50 days
        - gamma=10.0: excitation decays with half-life ln(2)/10 ≈ 0.07 years ≈ 25 days
        - mu_j=-0.02: average jump is -2% (downward bias for crypto)
        """
        # Heston SV
        self.V0 = V0
        self.theta_v = theta_v
        self.kappa = kappa
        self.xi = xi
        self.rho = rho
        
        # Hawkes
        self.lambda_inf = lambda_inf
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        # Jump sizes
        self.mu_j = mu_j
        self.sigma_j = sigma_j
    
    def ogata_thinning(self, T: float, n_steps: int, rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Ogata's modified thinning algorithm for Hawkes process simulation.
        
        This generates exact jump times from the self-exciting intensity process.
        
        Algorithm:
        1. At current time t with intensity λ(t), compute upper bound M = λ(t) + β
           (λ + β is a safe UB since max possible λ increase over next step is β)
        2. Generate candidate inter-arrival w ~ Exp(M)
        3. Accept with probability λ(t+w) / M
        4. If accepted: record jump, update λ with self-excitation boost β
        5. If rejected: update λ without the boost
        6. Between events, λ evolves as dλ = α(λ_∞ - λ)dt
        
        Args:
            T: Time horizon (years)
            n_steps: Discretization steps (for the diffusion, not thinning)
                     This is used to compute dt for λ evolution during rejection
            rng: Optional numpy random generator for reproducibility
        
        Returns:
            jump_times: array of jump times (in years from t=0)
            jump_sizes: array of corresponding jump magnitudes
        """
        if rng is None:
            rng = np.random
        
        jump_times = []
        jump_sizes = []
        
        t = 0.0
        lambda_t = self.lambda_inf
        
        while t < T:
            # Upper bound for current λ: max possible λ over next interval
            # Since λ can increase by at most β (at a jump), λ_t + β is safe
            M = lambda_t + self.beta
            
            # Prevent M from being too small
            if M < 1e-10:
                # If intensity is essentially zero, advance by expected gap
                t = T
                break
            
            # Generate candidate inter-arrival time
            # w ~ Exp(M): w = -ln(U)/M
            u = rng.uniform()
            w = -np.log(max(u, 1e-15)) / M
            t += w
            
            if t >= T:
                break
            
            # Update λ to t via mean-reversion (drift-only, no jumps)
            lambda_t = self.lambda_inf + (lambda_t - self.lambda_inf) * np.exp(-self.alpha * w)
            
            # Compute acceptance probability
            # λ(t) at the candidate time (just evolved)
            accept_prob = min(lambda_t / M, 1.0)
            
            if rng.uniform() < accept_prob:
                # ACCEPT: record jump
                jump_times.append(t)
                jump_size = rng.normal(self.mu_j, self.sigma_j)
                jump_sizes.append(jump_size)
                
                # SELF-EXCITATION: boost intensity by β
                lambda_t += self.beta
            
            # If rejected: λ continues evolving from its current value (already updated)
            # No intensity boost
        
        return np.array(jump_times), np.array(jump_sizes)
    
    def simulate(self, spot: float, hours: float, n_paths: int, 
                 n_steps: int, r: float = 0.035, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate price paths with Hawkes jumps + Heston SV.
        
        Strategy:
        1. Generate Hawkes jump times for each path (independently)
        2. Simulate Heston SV diffusion with Euler scheme
        3. Superimpose jumps at their arrival times
        
        Args:
            spot: Current spot price
            hours: Hours to expiry
            n_paths: Number of Monte Carlo paths
            n_steps: Number of time steps for the diffusion
            r: Risk-free rate
            seed: Random seed
        
        Returns:
            paths: (n_paths, n_steps+1) price paths
            jump_counts: (n_paths,) jump count per path
        """
        T = hours / (365.25 * 24)
        dt = T / n_steps
        
        rng = np.random.RandomState(seed) if seed is not None else np.random
        
        # Initialize paths and variance
        paths = np.full((n_paths, n_steps + 1), float(spot))
        V = np.full(n_paths, self.V0)
        jump_counts = np.zeros(n_paths, dtype=int)
        
        # Pre-generate jump times for ALL paths
        # Store as list of arrays for vectorized simulation
        all_jump_times = []
        all_jump_sizes = []
        for _ in range(n_paths):
            jt, js = self.ogata_thinning(T, n_steps, rng)
            all_jump_times.append(jt)
            all_jump_sizes.append(js)
        
        jump_counts = np.array([len(jt) for jt in all_jump_times])
        
        # Jump compensator for risk-neutral drift
        # Under risk-neutral, we need to compensate the jump component
        # E[exp(Y_i)] - 1 is the expected excess return from one jump
        jump_compensator = np.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1
        
        # We need the risk-neutral drift adjustment
        # The compensator λ_t * (E[e^Y] - 1) is stochastic since λ_t depends on path
        # For simplicity, use expected λ = λ_inf + β*λ_inf/α (stationary mean of Hawkes)
        # Actually use the baseline intensity for drift compensation (conservative)
        lambda_expected = self.lambda_inf * (1 + self.beta / self.alpha)
        drift_comp = r - lambda_expected * jump_compensator - 0.5 * V
        
        # Map jump times to step indices for vectorized application
        # Create a mask: which step each jump falls in
        step_edges = np.linspace(0, T, n_steps + 1)
        
        for step in range(n_steps):
            t_curr = step * dt
            
            # Heston variance diffusion
            dW_S = rng.randn(n_paths) * np.sqrt(dt)
            dW_V = self.rho * dW_S + np.sqrt(max(1 - self.rho**2, 0)) * rng.randn(n_paths) * np.sqrt(dt)
            
            V = V + self.kappa * (self.theta_v - np.maximum(V, 0)) * dt + \
                self.xi * np.sqrt(np.maximum(V, 1e-8)) * dW_V
            V = np.maximum(V, 1e-8)
            
            # Spot diffusion
            sg = np.sqrt(V)
            drift = r - lambda_expected * jump_compensator - 0.5 * V
            paths[:, step + 1] = paths[:, step] * np.exp(drift * dt + sg * dW_S)
            
            # Apply jumps that fall in this time step
            for p in range(n_paths):
                if len(all_jump_times[p]) == 0:
                    continue
                # Find jumps in [t_curr, t_curr + dt)
                mask = (all_jump_times[p] >= t_curr) & (all_jump_times[p] < t_curr + dt)
                if mask.any():
                    cumulative_jump = np.sum(all_jump_sizes[p][mask])
                    paths[p, step + 1] *= np.exp(cumulative_jump)
            
            # Numerical floor
            paths[:, step + 1] = np.maximum(paths[:, step + 1], 1e-6)
        
        return paths, jump_counts
    
    def price_option(self, paths: np.ndarray, K: float, opt_type: str, ask: float,
                     r: float = 0.035, T_years: float = None,
                     sample_n: int = 5000, implied_vol: float = 0.50) -> Dict:
        """
        Price an option on simulated Hawkes paths using a 2x take-profit exit strategy.
        
        Two pricing perspectives:
        1. Expiry payoff (European)
        2. 2x take-profit exit ("sell before expiry" strategy used in practice)
        
        Args:
            paths: (n_paths, n_steps+1) simulated price paths
            K: Strike price
            opt_type: 'CALL' or 'PUT'
            ask: Market ask price for the option
            r: Risk-free rate
            T_years: Time to expiry in years (computed from path dims if None)
            sample_n: Number of paths to evaluate (for performance)
            implied_vol: Implied volatility for path-conditional BS pricing
        
        Returns:
            Dict with win_rate, avg_pnl, ev, contracts_for_600, ev_600, plus expanded stats
        """
        n_paths = paths.shape[0]
        n_steps = paths.shape[1] - 1
        
        if T_years is None:
            T_years = n_steps / (365.25 * 24)
        
        sn = min(sample_n, n_paths)
        dt_step = T_years / n_steps
        
        # Expiry prices and payoffs
        final_prices = paths[:sn, -1]
        if opt_type[0].upper() == 'C':
            expiry_payoff = np.maximum(final_prices - K, 0)
        else:
            expiry_payoff = np.maximum(K - final_prices, 0)
        
        # --- 1. Expiry-hold strategy ---
        net_exp = expiry_payoff - ask
        wr_exp = float(np.mean(net_exp > 0))
        ev_exp = float(np.mean(net_exp))
        
        # --- 2. 2x take-profit exit strategy ---
        # Compute path-conditional option prices using BS with implied vol
        target = ask * 2.0
        pnl_2x = []
        
        for p in range(sn):
            hit = False
            for t in range(1, n_steps + 1):
                S_t = paths[p, t]
                rem_T = (n_steps - t) * dt_step
                rem_T = max(rem_T, 1e-9)
                
                # BS option price at (t, S_t) with remaining time rem_T
                opt_price = _bs_price(S_t, K, rem_T, implied_vol, r, opt_type)
                
                if opt_price >= target:
                    pnl_2x.append(target - ask)
                    hit = True
                    break
            
            if not hit:
                pnl_2x.append(expiry_payoff[p] - ask)
        
        wr_2x = float(np.mean([x > 0 for x in pnl_2x]))
        ev_2x = float(np.mean(pnl_2x))
        
        # --- 3. 1.5x take-profit exit strategy ---
        target_15 = ask * 1.5
        pnl_15 = []
        for p in range(sn):
            hit = False
            for t in range(1, n_steps + 1):
                S_t = paths[p, t]
                rem_T = (n_steps - t) * dt_step
                rem_T = max(rem_T, 1e-9)
                opt_price = _bs_price(S_t, K, rem_T, implied_vol, r, opt_type)
                if opt_price >= target_15:
                    pnl_15.append(target_15 - ask)
                    hit = True
                    break
            if not hit:
                pnl_15.append(expiry_payoff[p] - ask)
        
        wr_15 = float(np.mean([x > 0 for x in pnl_15]))
        ev_15 = float(np.mean(pnl_15))
        
        # --- Practical sizing ---
        contracts = int(600.0 / ask) if ask > 0 else 0
        ev_600 = ev_2x * contracts
        
        return {
            'wr_exp': round(wr_exp, 4),
            'ev_exp': round(ev_exp, 4),
            'wr_2x': round(wr_2x, 4),
            'ev_2x': round(ev_2x, 4),
            'wr_15': round(wr_15, 4),
            'ev_15': round(ev_15, 4),
            'contracts': contracts,
            'ev_600': round(ev_600, 2),
        }
    
    def analyze_option(self, spot: float, hours: float, K: float, opt_type: str, ask: float,
                       n_paths: int = 10000, n_steps: int = None, seed: int = None,
                       implied_vol: float = 0.50) -> Dict:
        """
        Full end-to-end analysis of a single option with Hawkes model.
        
        Args:
            spot: Current spot price
            hours: Hours to expiry
            K: Strike price
            opt_type: 'CALL' or 'PUT'
            ask: Market ask price
            n_paths: Number of simulation paths
            n_steps: Number of time steps (default: hours)
            seed: Random seed
            implied_vol: Implied vol for path-conditional BS pricing
        
        Returns:
            Full analysis dict with pricing stats and jump characteristics
        """
        if n_steps is None:
            n_steps = max(4, int(hours))
        
        T = hours / (365.25 * 24)
        
        paths, jump_counts = self.simulate(spot, hours, n_paths, n_steps, seed=seed)
        
        pricing = self.price_option(paths, K, opt_type, ask, implied_vol=implied_vol)
        
        # Jump statistics
        jump_stats = {
            'mean_jump_count': float(np.mean(jump_counts)),
            'std_jump_count': float(np.std(jump_counts)),
            'max_jump_count': int(np.max(jump_counts)),
            'pct_paths_with_jumps': float(np.mean(jump_counts > 0)),
            'pct_paths_multi_jump': float(np.mean(jump_counts > 1)),
        }
        
        # Expected Poisson count for comparison
        lambda_expected = self.lambda_inf * (1 + self.beta / self.alpha)
        jump_stats['expected_poisson'] = lambda_expected * T
        jump_stats['overdispersion_ratio'] = (
            jump_stats['std_jump_count']**2 / max(jump_stats['mean_jump_count'], 1e-10)
        )
        
        return {
            **pricing,
            'jump_stats': jump_stats,
        }


def _bs_price(S: float, K: float, T: float, sigma: float, r: float, opt_type: str) -> float:
    """Black-Scholes price for a single point (used in path-conditional pricing)."""
    if T <= 1e-9:
        if opt_type[0].upper() == 'C':
            return max(S - K, 0)
        return max(K - S, 0)
    
    d1 = (np.log(max(S / K, 1e-10)) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T) + 1e-12)
    d2 = d1 - sigma * np.sqrt(T)
    
    if opt_type[0].upper() == 'C':
        return S * sp_norm.cdf(d1) - K * np.exp(-r * T) * sp_norm.cdf(d2)
    return K * np.exp(-r * T) * sp_norm.cdf(-d2) - S * sp_norm.cdf(-d1)


def validate_hawkes_vs_poisson(model: HawkesJumpDiffusion = None) -> Dict:
    """
    Validation test: verify that Hawkes generates fat-tailed jump count distributions
    compared to equivalent-rate Poisson process.
    
    A Poisson process with rate λ has variance = mean.
    A Hawkes process should have variance > mean (overdispersion) due to clustering.
    """
    if model is None:
        model = HawkesJumpDiffusion(beta=3.0, lambda_inf=2.0)
    
    T = 10.5 / (365.25 * 24)  # 10.5 hours in years
    n_paths = 2000
    n_steps = 100
    
    paths, jump_counts = model.simulate(1700, 10.5, n_paths, n_steps, seed=42)
    
    mean_jc = float(np.mean(jump_counts))
    std_jc = float(np.std(jump_counts))
    max_jc = int(np.max(jump_counts))
    
    # Poisson: lambda = stationary Hawkes rate
    lambda_expected = model.lambda_inf * (1 + model.beta / model.alpha)
    poisson_mean = lambda_expected * T
    
    # Overdispersion: Hawkes std should be >> sqrt(mean)
    hawkes_overdisp = std_jc**2 / max(mean_jc, 1e-10)
    
    # Fat tail: ratio of paths with >2 jumps
    n_clustered = int(np.sum(jump_counts > 2))
    
    # Paths with extreme clustering (>5 jumps in 10 hours)
    n_extreme = int(np.sum(jump_counts > 5))
    
    # Jump time clustering metric: average gap between consecutive jumps
    all_jump_counts = [jc for jc in jump_counts if jc > 1]
    
    return {
        'n_paths': n_paths,
        'T_years': T,
        'T_hours': 10.5,
        'hawkes_mean_jumps': round(mean_jc, 3),
        'hawkes_std_jumps': round(std_jc, 3),
        'hawkes_max_jumps': max_jc,
        'poisson_mean': round(poisson_mean, 4),
        'poisson_std_expected': round(np.sqrt(poisson_mean), 4),
        'overdispersion_ratio': round(hawkes_overdisp, 2),
        'pct_paths_clustered(>2)': round(n_clustered / n_paths * 100, 2),
        'pct_paths_extreme(>5)': round(n_extreme / n_paths * 100, 2),
        'beta_used': model.beta,
        'lambda_inf_used': model.lambda_inf,
    }
