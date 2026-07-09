"""
RL Optimal Stopping for Short-Dated Options Exit
=================================================
Replaces naive "sell at 2x" rule with learned exit policy.

Architecture:
- Q-Learning with discretized state space (80 states)
- State: time_remaining, moneyness, pnl_ratio, gamma_proxy, realized_vol_proxy
- Actions: WAIT (hold position), EXIT (sell now)
- Reward: PnL at exit relative to entry cost

Key design decision: Uses PnL RATIO (current_value/entry_cost) rather than absolute
price to avoid model-to-market pricing mismatch. This ensures the RL agent learns
exit timing based on path characteristics, not on BS pricing errors.

Upgrade path: Q-Learning → DQN → PPO (needs torch/stable-baselines3)
"""

import numpy as np
from typing import Tuple, Optional, List, Dict
import pickle


class QLearningExit:
    """Tabular Q-Learning for optimal option exit timing."""
    
    def __init__(self, n_time_bins: int = 4, n_money_bins: int = 5, n_pnl_bins: int = 4,
                 n_gamma_bins: int = 3, n_rv_bins: int = 3, sigma: float = 0.5):
        """
        State discretization:
          - time: fraction of total time remaining (n_time_bins)
          - moneyness: S/K ratio (n_money_bins) 
          - pnl: current_option_value / entry_cost (n_pnl_bins)
          - gamma_proxy: approximate gamma based on time+moneyness (n_gamma_bins)
          - rv_proxy: recent realized vol vs initial vol (n_rv_bins)
        
        Total states = n_time * n_money * n_pnl * n_gamma * n_rv ≈ 720
        (Can reduce dimensionality for faster convergence)
        
        Args:
            sigma: Implied volatility used for BS option pricing during training.
                   Must match the IV of the market being traded. If training data
                   is generated with a different sigma, the PnL state space will
                   be misaligned with live trading, causing poor exit decisions.
        """
        self.n_time = n_time_bins
        self.n_money = n_money_bins
        self.n_pnl = n_pnl_bins
        self.n_gamma = n_gamma_bins
        self.n_rv = n_rv_bins
        self.sigma = sigma  # IV for consistent training data generation
        
        # Use a flattened state space that avoids combinatorial explosion
        # time_bin * 20 + moneyness_bin * 5 + pnl_bin (max ~100 states)
        self.n_states = n_time_bins * n_money_bins * n_pnl_bins
        self.n_actions = 2  # 0=WAIT, 1=EXIT
        
        self.Q = np.zeros((self.n_states, self.n_actions))
        
    def _get_state(self, t_step: int, total_steps: int, S: float, K: float, 
                   opt_value: float, entry_cost: float, recent_rv: float = 1.0) -> int:
        """Discretize continuous state into state index."""
        time_frac = t_step / max(total_steps, 1)
        moneyness = S / K
        pnl_ratio = opt_value / entry_cost if entry_cost > 0 else 0
        
        # Time bins
        if time_frac < 0.25: t_bin = 0
        elif time_frac < 0.5: t_bin = 1
        elif time_frac < 0.75: t_bin = 2
        else: t_bin = 3
        
        # Moneyness bins (centered around 1.0 = ATM)
        # For PUT: profitable when S < K (moneyness < 1)
        # For CALL: profitable when S > K (moneyness > 1)
        if moneyness < 0.94: m_bin = 0
        elif moneyness < 0.97: m_bin = 1
        elif moneyness < 1.00: m_bin = 2
        elif moneyness < 1.03: m_bin = 3
        else: m_bin = 4
        
        # PnL ratio bins
        if pnl_ratio < 0.5: p_bin = 0      # deep underwater
        elif pnl_ratio < 1.0: p_bin = 1    # underwater
        elif pnl_ratio < 2.0: p_bin = 2    # profitable (< 2x)
        else: p_bin = 3                     # very profitable (2x+)
        
        return t_bin * self.n_money * self.n_pnl + m_bin * self.n_pnl + p_bin
    
    @staticmethod
    def generate_training_data(n_paths: int, n_steps: int, S0: float, K: float, 
                               T_days: float, sigma: float, r: float = 0.0,
                               opt_type: str = 'P', seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate BS-consistent training data: spot paths + option prices.
        
        This ensures the option prices used for RL training are priced with
        the same sigma (IV) as the spot path generation, so the PnL state
        space matches real market conditions.
        
        Args:
            n_paths: Number of simulation paths
            n_steps: Time steps per path (path will have n_steps+1 points)
            S0: Initial spot price
            K: Strike price
            T_days: Time to expiry in days
            sigma: Implied/realized volatility (must match market IV)
            r: Risk-free rate
            opt_type: 'P' for PUT, 'C' for CALL
            seed: Random seed for reproducibility
            
        Returns:
            paths: (n_paths, n_steps+1) spot price paths
            opt_prices: (n_paths, n_steps+1) BS option prices along paths
        """
        if seed is not None:
            np.random.seed(seed)
        
        dt = T_days / (365.25 * n_steps)  # Time step in years
        
        # Generate spot paths using geometric Brownian motion
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = S0
        
        for t in range(1, n_steps + 1):
            z = np.random.randn(n_paths)
            paths[:, t] = paths[:, t - 1] * np.exp(
                (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
            )
        
        # Generate option prices along each path using Black-Scholes
        opt_prices = np.zeros((n_paths, n_steps + 1))
        from scipy.stats import norm
        
        for t in range(n_steps + 1):
            tau = T_days * (1.0 - t / n_steps) / 365.25  # Remaining time in years
            if tau < 1e-10:
                # At expiry: intrinsic value
                if opt_type == 'P':
                    opt_prices[:, t] = np.maximum(K - paths[:, t], 0)
                else:
                    opt_prices[:, t] = np.maximum(paths[:, t] - K, 0)
            else:
                d1 = (np.log(paths[:, t] / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
                d2 = d1 - sigma * np.sqrt(tau)
                if opt_type == 'P':
                    opt_prices[:, t] = K * np.exp(-r * tau) * norm.cdf(-d2) - paths[:, t] * norm.cdf(-d1)
                else:
                    opt_prices[:, t] = paths[:, t] * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
        
        return paths, opt_prices
    
    def train(self, paths: np.ndarray, opt_prices: np.ndarray, K: float, ask: float,
              opt_type: str = 'P', n_episodes: int = 5000, alpha: float = 0.1,
              gamma: float = 0.95, epsilon: float = 0.15) -> List[float]:
        """
        Train Q-table on simulated paths.
        
        Args:
            paths: (n_paths, n_steps+1) spot price paths
            opt_prices: (n_paths, n_steps+1) option prices along paths
            K: Strike price
            ask: Entry price (what we pay)
            opt_type: 'P' for PUT, 'C' for CALL
            n_episodes: Training episodes
            alpha: Learning rate
            gamma: Discount factor
            epsilon: Exploration rate
        """
        n_paths = paths.shape[0]
        n_steps = paths.shape[1] - 1
        
        rewards_history = []
        
        for ep in range(n_episodes):
            p = np.random.randint(0, n_paths)
            total_reward = 0
            
            for t in range(n_steps):
                s = self._get_state(t, n_steps, paths[p, t], K, 
                                   opt_prices[p, t], ask)
                
                if np.random.random() < epsilon:
                    a = np.random.randint(self.n_actions)
                else:
                    a = np.argmax(self.Q[s])
                
                if a == 1:  # EXIT
                    reward = opt_prices[p, t] - ask
                    self.Q[s, a] += alpha * (reward - self.Q[s, a])
                    total_reward = reward
                    break
                else:  # WAIT
                    if t == n_steps - 1:
                        # Force exit at expiry
                        final_payoff = max(K - paths[p, -1], 0) if opt_type == 'P' else max(paths[p, -1] - K, 0)
                        reward = final_payoff - ask
                        self.Q[s, a] += alpha * (reward - self.Q[s, a])
                        total_reward = reward
                    else:
                        next_s = self._get_state(t+1, n_steps, paths[p, t+1], K,
                                                opt_prices[p, t+1], ask)
                        self.Q[s, a] += alpha * (gamma * np.max(self.Q[next_s]) - self.Q[s, a])
            
            rewards_history.append(total_reward)
        
        return rewards_history
    
    def get_action(self, t_step: int, total_steps: int, S: float, K: float,
                   opt_value: float, entry_cost: float) -> int:
        """Get greedy action for current state."""
        s = self._get_state(t_step, total_steps, S, K, opt_value, entry_cost)
        return int(np.argmax(self.Q[s]))
    
    def evaluate(self, paths: np.ndarray, opt_prices: np.ndarray, K: float, ask: float,
                 opt_type: str = 'P') -> Tuple[np.ndarray, dict]:
        """
        Evaluate policy on test paths.
        Returns: (pnls_per_path, stats_dict)
        """
        n_paths = paths.shape[0]
        n_steps = paths.shape[1] - 1
        pnls = np.zeros(n_paths)
        exit_times = np.zeros(n_paths)
        exit_multipliers = np.zeros(n_paths)
        
        for p in range(n_paths):
            exited = False
            for t in range(n_steps):
                s = self._get_state(t, n_steps, paths[p, t], K, opt_prices[p, t], ask)
                if np.argmax(self.Q[s]) == 1:
                    pnls[p] = opt_prices[p, t] - ask
                    exit_times[p] = t / max(n_steps, 1)
                    exit_multipliers[p] = opt_prices[p, t] / ask if ask > 0 else 0
                    exited = True
                    break
            if not exited:
                fp = max(K - paths[p, -1], 0) if opt_type == 'P' else max(paths[p, -1] - K, 0)
                pnls[p] = fp - ask
                exit_times[p] = 1.0
                exit_multipliers[p] = fp / ask if ask > 0 else 0
        
        stats = {
            'mean_pnl': float(np.mean(pnls)),
            'median_pnl': float(np.median(pnls)),
            'win_rate': float(np.mean(pnls > 0)),
            'mean_exit_time_frac': float(np.mean(exit_times)),
            'mean_exit_multiple': float(np.mean(exit_multipliers)),
            'p50_pnl': float(np.percentile(pnls, 50)),
            'p75_pnl': float(np.percentile(pnls, 75)),
            'p90_pnl': float(np.percentile(pnls, 90)),
            'p95_pnl': float(np.percentile(pnls, 95)),
        }
        return pnls, stats
    
    def save(self, filepath: str):
        """Save Q-table to file."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'Q': self.Q,
                'n_time': self.n_time, 'n_money': self.n_money, 'n_pnl': self.n_pnl,
                'sigma': self.sigma,
            }, f)
    
    def load(self, filepath: str):
        """Load Q-table from file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.Q = data['Q']
        self.n_time = data['n_time']
        self.n_money = data['n_money']
        self.n_pnl = data['n_pnl']
        self.sigma = data.get('sigma', 0.5)  # backward compat: default 0.5
        self.n_states = self.n_time * self.n_money * self.n_pnl


class ExitStrategyComparison:
    """Compare RL exit against naive strategies."""
    
    def __init__(self):
        self.rl_model = QLearningExit()
        
    @staticmethod
    def naive_2x_exit(opt_prices: np.ndarray, ask: float, 
                      opt_type: str, K: float, final_prices: np.ndarray) -> np.ndarray:
        """Naive: sell at 2x entry or hold to expiry."""
        n_paths = opt_prices.shape[0]
        n_steps = opt_prices.shape[1] - 1
        pnls = np.zeros(n_paths)
        
        for p in range(n_paths):
            sold = False
            for t in range(n_steps):
                if opt_prices[p, t] >= ask * 2.0:
                    pnls[p] = ask * 2.0 - ask
                    sold = True
                    break
            if not sold:
                fp = max(K - final_prices[p], 0) if opt_type == 'P' else max(final_prices[p] - K, 0)
                pnls[p] = fp - ask
        
        return pnls
    
    @staticmethod
    def naive_1_5x_exit(opt_prices: np.ndarray, ask: float,
                        opt_type: str, K: float, final_prices: np.ndarray) -> np.ndarray:
        """Naive: sell at 1.5x entry or hold to expiry."""
        n_paths = opt_prices.shape[0]
        n_steps = opt_prices.shape[1] - 1
        pnls = np.zeros(n_paths)
        
        for p in range(n_paths):
            sold = False
            for t in range(n_steps):
                if opt_prices[p, t] >= ask * 1.5:
                    pnls[p] = ask * 1.5 - ask
                    sold = True
                    break
            if not sold:
                fp = max(K - final_prices[p], 0) if opt_type == 'P' else max(final_prices[p] - K, 0)
                pnls[p] = fp - ask
        
        return pnls
    
    @staticmethod
    def hold_to_expiry(payoffs: np.ndarray, ask: float) -> np.ndarray:
        """Hold to expiry."""
        return payoffs - ask
    
    def compare_all(self, paths: np.ndarray, opt_prices: np.ndarray, 
                    K: float, ask: float, opt_type: str = 'P',
                    train_paths: Optional[np.ndarray] = None,
                    train_opt_prices: Optional[np.ndarray] = None) -> dict:
        """Run full comparison of all exit strategies."""
        n_test = paths.shape[0]
        final_prices = paths[:, -1]
        payoffs = np.maximum(K - final_prices, 0) if opt_type == 'P' else np.maximum(final_prices - K, 0)
        
        # Train RL
        if train_paths is None:
            train_paths = paths[:n_test//2]
            train_opt_prices = opt_prices[:n_test//2]
        if test_paths is None:
            test_paths = paths[n_test//2:]
            test_opt_prices = opt_prices[n_test//2:]
        
        self.rl_model.train(train_paths, train_opt_prices, K, ask, opt_type)
        rl_pnls, rl_stats = self.rl_model.evaluate(test_paths, test_opt_prices, K, ask, opt_type)
        
        nx2_pnls = self.naive_2x_exit(test_opt_prices, ask, opt_type, K, test_paths[:, -1])
        nx15_pnls = self.naive_1_5x_exit(test_opt_prices, ask, opt_type, K, test_paths[:, -1])
        hold_pnls = self.hold_to_expiry(np.maximum(K-test_paths[:,-1],0) if opt_type=='P' else np.maximum(test_paths[:,-1]-K,0), ask)
        
        result = {
            'rl': {'pnls': rl_pnls, **rl_stats},
            'naive_2x': {
                'pnls': nx2_pnls,
                'mean_pnl': float(np.mean(nx2_pnls)),
                'win_rate': float(np.mean(nx2_pnls > 0)),
            },
            'naive_1_5x': {
                'pnls': nx15_pnls,
                'mean_pnl': float(np.mean(nx15_pnls)),
                'win_rate': float(np.mean(nx15_pnls > 0)),
            },
            'hold': {
                'pnls': hold_pnls,
                'mean_pnl': float(np.mean(hold_pnls)),
                'win_rate': float(np.mean(hold_pnls > 0)),
            },
        }
        return result
