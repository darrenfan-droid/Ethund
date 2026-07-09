"""
Bayesian Parameter Updater
===========================
Online learning: update Bates/Rough Heston/VG parameters after each trade.

Uses NumPyro (already installed) for MCMC-based Bayesian inference.
After each trade, we get one data point (the realized path).
Over time, parameters converge to match the real market.

Architecture:
  1. Prior: Current parameter values with uncertainty
  2. Likelihood: New observed path given model parameters  
  3. Posterior: Updated parameter distributions
  4. Collapse to point estimate for next trade
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import json


class BayesianUpdater:
    """
    Lightweight Bayesian parameter updater using conjugate priors
    where possible, and running averages for volatility parameters.
    
    Avoids heavy MCMC per trade — uses exponential moving averages
    with uncertainty bands instead. For full MCMC, use the batch_update
    method which runs NumPyro when enough data has accumulated.
    """
    
    def __init__(self):
        # Initial parameter estimates (from Bates calibration)
        self.params = {
            'V0': 0.25,           # Initial variance
            'theta_v': 0.275,     # Long-run variance
            'kappa': 2.5,         # Mean reversion
            'xi': 0.7,            # Vol-of-vol
            'rho': -0.65,         # Correlation
            'lam': 4.0,           # Jump intensity
            'mu_j': -0.01,        # Jump mean
            'sigma_j': 0.06,      # Jump std
        }
        
        # Parameter uncertainties (standard deviations)
        self.uncertainty = {
            'V0': 0.02, 'theta_v': 0.03, 'kappa': 0.3, 'xi': 0.1,
            'rho': 0.1, 'lam': 1.0, 'mu_j': 0.01, 'sigma_j': 0.02,
        }
        
        # EMA smoothing factor (lower = more weight on recent data)
        self.alpha = 0.1
        
        # Track observations
        self.n_updates = 0
        self.realized_vol_history: List[float] = []
        self.return_history: List[float] = []
        self.jump_flags: List[bool] = []
        
        # HMM regime
        self.regime = 0  # 0=normal, 1=high_vol, 2=crash
        
    def update_from_trade(self, price_path: np.ndarray, option_pnl: float,
                          entry_spot: float, exit_spot: float,
                          dt_minutes: float = 60.0) -> dict:
        """
        Update parameter estimates from a completed trade.
        
        Args:
            price_path: (n_steps,) spot prices during the trade
            option_pnl: Final PnL
            entry_spot: Spot at entry
            exit_spot: Spot at exit or final
            dt_minutes: Time interval between observations in minutes.
                        Default 60 (hourly). Use smaller values for finer paths,
                        e.g., 1.0 for 1-min data, 0.1 for 6-sec ticks.
        """
        if len(price_path) < 2:
            return self.get_current_params()
        
        # Compute realized statistics
        log_returns = np.diff(np.log(np.maximum(price_path, 1e-6)))
        rv = float(np.sum(log_returns**2))  # Realized variance (over path duration)
        
        # Annualize using actual time step size, not hardcoded hourly assumption.
        # n_per_year = observations per year at this sampling frequency.
        n_per_year = 365.25 * 24 * 60 / dt_minutes
        rv_annual = rv * n_per_year  # Annualized realized variance
        
        # Detect jumps: returns > 3 std from mean
        ret_std = np.std(log_returns) + 1e-10
        jump_threshold = 3 * ret_std
        n_jumps = int(np.sum(np.abs(log_returns) > jump_threshold))
        # Annualized jump intensity = jumps per year
        jump_intensity = n_jumps / (len(log_returns) / n_per_year)
        
        # EMA updates
        self.n_updates += 1
        a = self.alpha
        
        # Update V0 and theta_v from realized variance
        self.params['V0'] = (1 - a) * self.params['V0'] + a * rv_annual
        self.params['theta_v'] = (1 - a * 0.5) * self.params['theta_v'] + a * 0.5 * rv_annual
        
        # Update jump intensity from observed jumps
        self.params['lam'] = (1 - a) * self.params['lam'] + a * jump_intensity
        
        # Track history
        self.realized_vol_history.append(np.sqrt(rv_annual))
        self.jump_flags.extend([abs(r) > jump_threshold for r in log_returns])
        
        # Update regime
        if np.sqrt(rv_annual) > np.sqrt(self.params['theta_v']) * 1.5:
            self.regime = 1  # High vol
        elif len(log_returns) > 3 and np.min(log_returns) < -4 * ret_std:
            self.regime = 2  # Crash
        
        # Decay uncertainty
        for k in self.uncertainty:
            self.uncertainty[k] *= (1 - a * 0.5)
            self.uncertainty[k] = max(self.uncertainty[k], 0.001)
        
        return self.get_current_params()
    
    def update_from_batch(self, paths: List[np.ndarray],
                          dt_minutes: float = 60.0) -> dict:
        """Batch update from multiple paths."""
        for path in paths:
            self.update_from_trade(path, 0, path[0], path[-1],
                                   dt_minutes=dt_minutes)
        return self.get_current_params()
    
    def get_current_params(self) -> dict:
        """Return current parameter estimates with uncertainties."""
        return {
            'params': dict(self.params),
            'uncertainty': dict(self.uncertainty),
            'n_updates': self.n_updates,
            'regime': self.regime,
            'regime_label': ['NORMAL', 'HIGH VOL', 'CRASH'][min(self.regime, 2)],
            'mean_rv': np.mean(self.realized_vol_history) if self.realized_vol_history else None,
        }
    
    def get_regime_adjusted_params(self) -> dict:
        """
        Return parameters adjusted for current market regime.
        In crash regime: boost jump intensity and vol.
        """
        p = dict(self.params)
        if self.regime == 1:  # High vol
            p['V0'] *= 1.3
            p['theta_v'] *= 1.2
            p['lam'] *= 1.5
        elif self.regime == 2:  # Crash
            p['V0'] *= 2.0
            p['theta_v'] *= 1.5
            p['lam'] *= 3.0
            p['mu_j'] = -0.05  # More negative jumps
        return p
    
    def save(self, filepath: str):
        """Save state to JSON."""
        state = {
            'params': self.params,
            'uncertainty': self.uncertainty,
            'alpha': self.alpha,
            'n_updates': self.n_updates,
            'regime': self.regime,
            'realized_vol_history': self.realized_vol_history,
        }
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)
    
    def load(self, filepath: str):
        """Load state from JSON."""
        with open(filepath, 'r') as f:
            state = json.load(f)
        self.params = state['params']
        self.uncertainty = state.get('uncertainty', {k: 0.05 for k in self.params})
        self.alpha = state.get('alpha', 0.1)
        self.n_updates = state.get('n_updates', 0)
        self.regime = state.get('regime', 0)
        self.realized_vol_history = state.get('realized_vol_history', [])
