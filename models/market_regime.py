"""
Market Regime Detection with Hidden Markov Model
==================================================
Lightweight 3-state HMM for identifying bull/bear/range regimes.

States:
  0 = LOW VOL (range/consolidation) — small moves, low realized vol
  1 = TRENDING (bull or bear trend) — directional, moderate vol
  2 = HIGH VOL/TURMOIL (crash or spike) — extreme moves, high vol

Uses a simple Viterbi-like approach with exponential smoothing
to avoid heavy sklearn/hmmlearn dependency.
"""

import numpy as np
from typing import List, Tuple


class MarketRegimeHMM:
    """
    Lightweight 3-state regime detector based on price and volume data.
    
    Features used:
    - Log return magnitude (|r|)
    - Direction persistence (consecutive same-sign returns)
    - Return volatility ratio (short-term / long-term)
    - Jump detect (returns > 3 sigma)
    """
    
    def __init__(self, n_regimes: int = 3):
        self.n_regimes = n_regimes
        self.regime_labels = ['RANGE', 'TREND', 'TURMOIL']
        
        # Transition matrix (prior)
        # Higher self-transition probability = sticky regimes
        self.transition = np.array([
            [0.85, 0.12, 0.03],  # RANGE → RANGE/TREND/TURMOIL
            [0.08, 0.85, 0.07],  # TREND → RANGE/TREND/TURMOIL
            [0.05, 0.15, 0.80],  # TURMOIL → RANGE/TREND/TURMOIL
        ])
        
        # Current regime probabilities
        self.regime_probs = np.array([0.6, 0.3, 0.1])  # Start in RANGE
        
        # Feature scaling
        self.ret_short_window = 4    # hours for short-term vol
        self.ret_long_window = 24    # hours for long-term vol
        
    def extract_features(self, prices: np.ndarray) -> np.ndarray:
        """
        Extract regime-relevant features from price history.
        
        Returns: [|ret|, direction_persistence, vol_ratio, jump_flag]
        """
        if len(prices) < 5:
            return np.zeros(4)
        
        returns = np.diff(np.log(np.maximum(prices, 1e-6)))
        
        # Feature 1: Recent return magnitude (standardized)
        recent_ret = returns[-min(self.ret_short_window, len(returns)):]
        ret_mag = np.abs(np.mean(recent_ret)) / (np.std(returns) + 1e-10)
        
        # Feature 2: Direction persistence (consecutive same-sign)
        persistent = 0
        recent_signs = np.sign(recent_ret)
        for i in range(1, len(recent_signs)):
            if recent_signs[i] == recent_signs[i-1]:
                persistent += 1
        persistence = persistent / max(len(recent_signs) - 1, 1)
        
        # Feature 3: Short/long vol ratio
        short_vol = np.std(returns[-min(self.ret_short_window, len(returns)):])
        long_vol = np.std(returns[-min(self.ret_long_window, len(returns)):])
        vol_ratio = short_vol / (long_vol + 1e-10)
        
        # Feature 4: Jump presence
        sigma = np.std(returns) + 1e-10
        jump_flag = 1.0 if np.any(np.abs(recent_ret) > 3 * sigma) else 0.0
        
        return np.array([ret_mag, persistence, vol_ratio, jump_flag])
    
    def observation_likelihood(self, features: np.ndarray, regime: int) -> float:
        """
        Compute P(features | regime) using simple Gaussian likelihoods.
        Each regime has a characteristic feature pattern.
        """
        ret_mag, persistence, vol_ratio, jump_flag = features
        
        if regime == 0:  # RANGE: low vol, low persistence, vol_ratio ~ 1
            ll = -((ret_mag - 0.5)**2) / 2 - ((persistence - 0.4)**2) / 2 \
                 - ((vol_ratio - 0.8)**2) / 2
        elif regime == 1:  # TREND: moderate vol, high persistence, vol_ratio > 1
            ll = -((ret_mag - 1.5)**2) / 2 - ((persistence - 0.7)**2) / 2 \
                 - ((vol_ratio - 1.5)**2) / 2
        else:  # TURMOIL: high vol, vol_ratio >> 1, jumps present
            ll = -((ret_mag - 3.0)**2) / 4 - ((vol_ratio - 2.5)**2) / 4 \
                 - (1.0 - jump_flag) * 2.0  # Penalize if no jumps
        return float(np.exp(ll))
    
    def update(self, prices: np.ndarray) -> dict:
        """
        Update regime probabilities based on new price data.
        
        Returns current regime and probabilities.
        """
        features = self.extract_features(prices)
        
        # Forward step: predict next state
        predicted = self.transition.T @ self.regime_probs
        
        # Update step: weight by observation likelihood
        likelihoods = np.array([
            self.observation_likelihood(features, r) for r in range(self.n_regimes)
        ])
        
        posterior = predicted * likelihoods
        posterior /= posterior.sum() + 1e-10
        
        self.regime_probs = posterior
        current_regime = int(np.argmax(posterior))
        
        return {
            'regime': current_regime,
            'regime_label': self.regime_labels[current_regime],
            'probabilities': {
                'RANGE': round(float(posterior[0]), 3),
                'TREND': round(float(posterior[1]), 3),
                'TURMOIL': round(float(posterior[2]), 3),
            },
            'features': {
                'ret_magnitude': round(float(features[0]), 3),
                'direction_persistence': round(float(features[1]), 3),
                'vol_ratio': round(float(features[2]), 3),
                'jump_detected': bool(features[3] > 0.5),
            }
        }
    
    def detect_regime_history(self, price_history: np.ndarray, 
                              window: int = 50) -> List[dict]:
        """Analyze regime changes over a long price history."""
        if len(price_history) < window + 5:
            return []
        
        regimes = []
        for i in range(window, len(price_history)):
            window_prices = price_history[max(0, i-100):i+1]
            r = self.update(window_prices)
            regimes.append({
                'index': i,
                'price': float(price_history[i]),
                **r,
            })
        return regimes
    
    def get_trade_adjustment(self) -> dict:
        """
        Get trade strategy adjustments based on current regime.
        """
        regime = int(np.argmax(self.regime_probs))
        prob = float(self.regime_probs[regime])
        
        adjustments = {
            'position_size_multiplier': 1.0,
            'prefer_puts': False,
            'prefer_calls': False,
            'avoid_trading': False,
            'strategy_note': '',
        }
        
        if regime == 0:  # RANGE
            adjustments['position_size_multiplier'] = 0.7
            adjustments['strategy_note'] = 'Range market: reduce size, prefer OTM both sides'
        elif regime == 1:  # TREND
            adjustments['position_size_multiplier'] = 1.0
            adjustments['strategy_note'] = 'Trending: full size, follow direction'
        else:  # TURMOIL
            adjustments['position_size_multiplier'] = 0.3
            adjustments['strategy_note'] = 'Turmoil: tiny size or skip, IV too high'
            if prob > 0.7:
                adjustments['avoid_trading'] = True
        
        return adjustments
