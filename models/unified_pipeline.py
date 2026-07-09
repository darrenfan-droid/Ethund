"""
Unified Options Analysis Pipeline
==================================
Combines Bates + Rough Heston + VG + RL Exit + Signature Filtering
into a single analysis workflow.

Usage:
    pipeline = UnifiedPipeline()
    results = pipeline.analyze(options_list, spot_price, hours_to_expiry)
"""

import numpy as np
from datetime import datetime, timezone
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import json

from models.vg_model import VGModel, VGStochasticVolModel, calibrate_vg_from_bates
from models.rl_exit import QLearningExit, ExitStrategyComparison
from models.signature_features import extract_path_features, SignatureTradeFilter
from models.rough_heston import simulate_rough_heston_paths
from models.hawkes_model import HawkesJumpDiffusion
from models.risk_rules import RiskRuleEngine, check_single_option


@dataclass
class OptionSpec:
    """Specification of an option to analyze."""
    name: str
    opt_type: str   # 'PUT' or 'CALL'
    strike: float
    ask: float
    oi: float = 0.0


class UnifiedPipeline:
    """End-to-end option analysis with multiple models."""
    
    def __init__(self, spot: float, hours_to_expiry: float, budget: float = 600.0,
                 seed: int = 42):
        """
        Args:
            spot: Current spot price
            hours_to_expiry: Hours until expiration
            budget: Total budget in USD
            seed: Random seed
        """
        self.spot = spot
        self.T = hours_to_expiry / (365.25 * 24)
        self.budget = budget
        self.seed = seed
        
        # Bates parameters (crypto-calibrated)
        self.bates_params = {
            'V0': 0.50**2, 'theta_v': 0.50**2 * 1.1,
            'kappa': 2.5, 'xi': 0.7, 'rho': -0.65,
            'lam': 4.0, 'mu_up': 0.015, 'sig_up': 0.04,
            'mu_dn': -0.03, 'sig_dn': 0.07, 'p_up': 0.3,
        }
        
        # Rough Heston parameters
        self.rough_params = {
            'V0': 0.50**2, 'theta': 0.50**2 * 1.1,
            'kappa': 2.5, 'xi': 0.7, 'rho': -0.65,
            'hurst': 0.10, 'lam': 4.0,
            'mu_j': -0.01, 'sigma_j': 0.06,
        }
        
        # VG params (calibrated from Bates)
        self.vg_params = calibrate_vg_from_bates()
        
        # Hawkes params (crypto-calibrated: ~0.5-1 jump/day baseline, strong self-excitation)
        self.hawkes_model = HawkesJumpDiffusion(
            V0=0.50**2, theta_v=0.50**2 * 1.1,
            kappa=2.5, xi=0.7, rho=-0.65,
            lambda_inf=200.0,  # ~0.55 jumps/day baseline (~200/year)
            alpha=10.0,        # fast mean-reversion (half-life ~25 days)
            beta=80.0,         # strong self-excitation ← each jump triggers cascade risk
            gamma=20.0,        # rapid decay of excitation (hours-days scale)
            mu_j=-0.03,        # -3% average jump (crash bias)
            sigma_j=0.06       # 6% jump size std
        )
        
        # Path storage for signature learning
        self.path_history: List[Tuple[np.ndarray, bool]] = []
        self.sig_filter = SignatureTradeFilter()
        
        # Trained models (lazy)
        self._rl_model: Optional[QLearningExit] = None
        self._paths_bates: Optional[np.ndarray] = None
        self._paths_rough: Optional[np.ndarray] = None
        self._paths_vg: Optional[np.ndarray] = None
        self._paths_hawkes: Optional[np.ndarray] = None
        self._jump_counts_hawkes: Optional[np.ndarray] = None
    
    def _simulate_bates(self, n_paths: int = 20000) -> np.ndarray:
        """Simulate Bates paths."""
        if self._paths_bates is not None and self._paths_bates.shape[0] >= n_paths:
            return self._paths_bates[:n_paths]
        
        n_steps = max(4, int(self.T * 365.25 * 24))
        dt = 1 / 365.25 / 24
        bp = self.bates_params
        
        np.random.seed(self.seed)
        paths = np.full((n_paths, n_steps+1), float(self.spot))
        v = np.full(n_paths, bp['V0'])
        
        kj_b = bp['p_up']*(np.exp(bp['mu_up']+bp['sig_up']**2/2)-1) + \
               (1-bp['p_up'])*(np.exp(bp['mu_dn']+bp['sig_dn']**2/2)-1)
        
        for step in range(n_steps):
            dw = np.random.normal(0, 1, n_paths)
            dv = bp['rho']*dw + np.sqrt(max(1-bp['rho']**2, 0))*np.random.normal(0,1,n_paths)
            v = v + bp['kappa']*(bp['theta_v']-np.maximum(v,0))*dt + \
                bp['xi']*np.sqrt(np.maximum(v,1e-8))*np.sqrt(dt)*dv
            v = np.maximum(v, 1e-8); sg = np.sqrt(v)
            paths[:,step+1] = paths[:,step] * np.exp((0.035-bp['lam']*kj_b-0.5*v)*dt + sg*np.sqrt(dt)*dw)
            
            jm = np.random.random(n_paths) < bp['lam']*dt
            if jm.sum():
                iu = np.random.random(jm.sum()) < bp['p_up']
                js = np.where(iu, np.random.normal(bp['mu_up'],bp['sig_up'],jm.sum()),
                              np.random.normal(bp['mu_dn'],bp['sig_dn'],jm.sum()))
                paths[jm,step+1] *= np.exp(js)
            paths[:,step+1] = np.maximum(paths[:,step+1], 10)
        
        self._paths_bates = paths
        return paths
    
    def _simulate_rough_heston(self, n_paths: int = 10000) -> np.ndarray:
        """Simulate Rough Heston paths."""
        if self._paths_rough is not None and self._paths_rough.shape[0] >= n_paths:
            return self._paths_rough[:n_paths]
        
        n_steps = max(4, int(self.T * 365.25 * 24))
        rp = self.rough_params
        
        paths = simulate_rough_heston_paths(
            n_paths=n_paths, n_steps=n_steps, T=self.T,
            S0=self.spot, V0=rp['V0'], theta=rp['theta'],
            kappa=rp['kappa'], xi=rp['xi'], rho=rp['rho'],
            hurst=rp['hurst'], lam=rp['lam'],
            mu_j=rp['mu_j'], sigma_j=rp['sigma_j'],
            seed=self.seed + 1
        )
        
        self._paths_rough = paths
        return paths
    
    def _simulate_vg(self, n_paths: int = 10000) -> np.ndarray:
        """Simulate VG-SV paths."""
        if self._paths_vg is not None and self._paths_vg.shape[0] >= n_paths:
            return self._paths_vg[:n_paths]
        
        n_steps = max(4, int(self.T * 365.25 * 24))
        vp = self.vg_params
        
        model = VGStochasticVolModel(
            sigma=vp['sigma'], nu=vp['nu'], theta=vp['theta'],
            V0=self.bates_params['V0'], theta_v=self.bates_params['theta_v'],
            kappa=self.bates_params['kappa'], xi=self.bates_params['xi'],
            rho=self.bates_params['rho']
        )
        
        paths = model.simulate_paths(n_paths, n_steps, self.T, self.spot, seed=self.seed + 2)
        self._paths_vg = paths
        return paths
    
    def _simulate_hawkes(self, n_paths: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate Hawkes jump-diffusion paths."""
        if self._paths_hawkes is not None and self._paths_hawkes.shape[0] >= n_paths:
            return self._paths_hawkes[:n_paths], self._jump_counts_hawkes[:n_paths]
        
        n_steps = max(4, int(self.T * 365.25 * 24))
        hours = self.T * 365.25 * 24
        
        paths, jump_counts = self.hawkes_model.simulate(
            self.spot, hours, n_paths, n_steps, seed=self.seed + 3
        )
        
        self._paths_hawkes = paths
        self._jump_counts_hawkes = jump_counts
        return paths, jump_counts
    
    def _implied_volatility(self, S: float, K: float, T: float, 
                            market_price: float, opt_type: str,
                            max_iter: int = 50, tol: float = 1e-6) -> float:
        """
        Extract implied volatility from market price.
        Uses Newton-Raphson with bisection fallback.
        
        Args:
            S: Spot price
            K: Strike price
            T: Time to expiry (years)
            market_price: Observed option ask price
            opt_type: 'CALL' or 'PUT'
            
        Returns:
            Implied volatility (annualized). Defaults to 0.50 if cannot extract.
        """
        from scipy.stats import norm as sp_norm
        
        if market_price <= 0.005 or T <= 1e-9:
            return 0.50
        
        r = 0.035
        is_call = opt_type[0].upper() == 'C'
        
        # Newton-Raphson
        sigma = 0.80  # better initial guess for crypto
        for _ in range(max_iter):
            d1 = (np.log(max(S/K, 1e-10)) + (r + sigma**2/2) * T) / (sigma * np.sqrt(T) + 1e-12)
            d2 = d1 - sigma * np.sqrt(T)
            
            if is_call:
                price = S * sp_norm.cdf(d1) - K * np.exp(-r*T) * sp_norm.cdf(d2)
            else:
                price = K * np.exp(-r*T) * sp_norm.cdf(-d2) - S * sp_norm.cdf(-d1)
            
            diff = price - market_price
            if abs(diff) < tol:
                return max(sigma, 0.05)
            
            vega = S * np.sqrt(T) * sp_norm.pdf(d1)
            if vega < 1e-10:
                break
            
            sigma_new = sigma - diff / vega
            # Bound to reasonable crypto IV range
            if sigma_new <= 0.03:
                sigma_new = 0.10
            elif sigma_new > 6.0:
                sigma_new = 5.0
            
            if abs(sigma_new - sigma) < 1e-8:
                return max(sigma_new, 0.05)
            sigma = sigma_new
        
        # Bisection fallback
        lo, hi = 0.05, 5.0
        for _ in range(60):
            sigma = (lo + hi) / 2
            d1 = (np.log(max(S/K, 1e-10)) + (r + sigma**2/2) * T) / (sigma * np.sqrt(T) + 1e-12)
            d2 = d1 - sigma * np.sqrt(T)
            
            if is_call:
                price = S * sp_norm.cdf(d1) - K * np.exp(-r*T) * sp_norm.cdf(d2)
            else:
                price = K * np.exp(-r*T) * sp_norm.cdf(-d2) - S * sp_norm.cdf(-d1)
            
            if abs(price - market_price) < tol:
                return sigma
            if price > market_price:
                hi = sigma
            else:
                lo = sigma
        
        return max((lo + hi) / 2, 0.05)
    
    def _compute_option_prices(self, paths: np.ndarray, K: float, opt_type: str, ask: float = 0) -> np.ndarray:
        """
        Approximate option prices along MC paths using market-implied volatility.
        
        Uses the IV extracted from the market ask price for BS pricing on each path.
        This eliminates the previous bug where a fixed sigma=0.50 was used for all
        options regardless of actual market IV (which for ETH is typically 60-120%).
        """
        from scipy.stats import norm as sp_norm
        
        # Extract implied volatility from market ask price
        if ask > 0.005:
            iv = self._implied_volatility(self.spot, K, self.T, ask, opt_type)
        else:
            iv = 0.50
        
        n_paths, n_steps_p1 = paths.shape
        prices = np.zeros((n_paths, n_steps_p1))
        sn = min(n_paths, 5000)
        
        for p in range(sn):
            for t in range(n_steps_p1):
                rem_T = max((n_steps_p1 - 1 - t) / 365.25 / 24, 1e-9)
                S = paths[p, t]
                d1 = (np.log(max(S/K, 1e-10)) + 0.035*rem_T) / (iv*np.sqrt(rem_T)+1e-12) + iv*np.sqrt(rem_T)/2
                d2 = d1 - iv*np.sqrt(rem_T)
                if opt_type[0].upper() == 'C':
                    prices[p, t] = S*sp_norm.cdf(d1) - K*np.exp(-0.035*rem_T)*sp_norm.cdf(d2)
                else:
                    prices[p, t] = K*np.exp(-0.035*rem_T)*sp_norm.cdf(-d2) - S*sp_norm.cdf(-d1)
        
        return prices
    
    def analyze(self, options: List[OptionSpec], 
                n_bates: int = 20000, n_rough: int = 10000, n_vg: int = 10000,
                use_rl: bool = True, use_signature: bool = True) -> Dict:
        """
        Full multi-model analysis of option candidates.
        
        Returns:
            Dictionary with rankings, model consensus, and recommendations.
        """
        print(f"Unified Pipeline: {len(options)} options, {self.T*365.25*24:.1f}h to expiry")
        
        # 1. Simulate across all four models
        print("  Simulating Bates...")
        paths_b = self._simulate_bates(n_bates)
        print("  Simulating Rough Heston...")
        paths_r = self._simulate_rough_heston(n_rough)
        print("  Simulating VG-SV...")
        paths_v = self._simulate_vg(n_vg)
        print("  Simulating Hawkes...")
        paths_h, jump_counts_h = self._simulate_hawkes(n_rough)
        
        # 2. Signature-based filtering (if enabled and has history)
        if use_signature and len(self.path_history) > 10:
            # Use recent path to score candidates
            recent_path = paths_r[0, :50] if paths_r.shape[1] > 50 else paths_r[0, :]
            filtered = self.sig_filter.filter_candidates(
                recent_path, 
                [{'name': o.name, 'K': o.strike, 'ask': o.ask, 'type': o.opt_type} for o in options]
            )
            sig_scores = {c['name']: s for c, s in filtered}
        else:
            sig_scores = {o.name: 0.5 for o in options}
        
        # 3. Analyze each option across all three models
        results = []
        
        for opt in options:
            # Prepare paths & prices for each model (normalized to ask)
            opt_prices_b = self._compute_option_prices(paths_b, opt.strike, opt.opt_type, opt.ask)
            opt_prices_r = self._compute_option_prices(paths_r, opt.strike, opt.opt_type, opt.ask)
            opt_prices_v = self._compute_option_prices(paths_v, opt.strike, opt.opt_type, opt.ask)
            opt_prices_h = self._compute_option_prices(paths_h, opt.strike, opt.opt_type, opt.ask)
            
            final_b = paths_b[:, -1]
            final_r = paths_r[:, -1]
            final_v = paths_v[:, -1]
            final_h = paths_h[:, -1]
            
            # Bates: 2x exit strategy
            payoff_b = np.maximum(opt.strike-final_b,0) if opt.opt_type=='PUT' else np.maximum(final_b-opt.strike,0)
            b_wr, b_ev = self._eval_2x_exit(opt_prices_b, opt.ask, payoff_b, opt.opt_type)
            
            # Rough Heston: 2x exit
            payoff_r = np.maximum(opt.strike-final_r,0) if opt.opt_type=='PUT' else np.maximum(final_r-opt.strike,0)
            r_wr, r_ev = self._eval_2x_exit(opt_prices_r, opt.ask, payoff_r, opt.opt_type)
            
            # VG: 2x exit
            payoff_v = np.maximum(opt.strike-final_v,0) if opt.opt_type=='PUT' else np.maximum(final_v-opt.strike,0)
            v_wr, v_ev = self._eval_2x_exit(opt_prices_v, opt.ask, payoff_v, opt.opt_type)
            
            # Hawkes: 2x exit
            payoff_h = np.maximum(opt.strike-final_h,0) if opt.opt_type=='PUT' else np.maximum(final_h-opt.strike,0)
            h_wr, h_ev = self._eval_2x_exit(opt_prices_h, opt.ask, payoff_h, opt.opt_type)
            
            # BS fair price using market-implied IV (not fixed 0.50)
            opt_iv = self._implied_volatility(self.spot, opt.strike, self.T, opt.ask, opt.opt_type)
            bs_fair = self._bs_price(opt.strike, self.T, opt_iv, opt.opt_type)
            discount = (1 - opt.ask/bs_fair)*100 if bs_fair > 0.01 else 0
            dist_pct = (opt.strike/self.spot - 1) * 100
            
            # Model consensus
            evs = [b_ev, r_ev, v_ev, h_ev]
            positive_count = sum(1 for e in evs if e > 0)
            
            contracts = int(self.budget / opt.ask) if opt.ask > 0 else 0
            avg_ev = np.mean(evs)
            
            results.append({
                'name': opt.name,
                'type': opt.opt_type,
                'strike': opt.strike,
                'ask': opt.ask,
                'dist_pct': round(dist_pct, 1),
                'discount': round(discount, 0),
                'bs_fair': round(bs_fair, 2),
                # Per-model stats
                'bates_wr': round(b_wr, 3),
                'bates_ev': round(b_ev, 3),
                'rough_wr': round(r_wr, 3),
                'rough_ev': round(r_ev, 3),
                'vg_wr': round(v_wr, 3),
                'vg_ev': round(v_ev, 3),
                'hawkes_wr': round(h_wr, 3),
                'hawkes_ev': round(h_ev, 3),
                # Consensus
                'avg_ev': round(avg_ev, 3),
                'consensus': positive_count,
                'all_agree_positive': positive_count == 4,
                'all_agree_negative': positive_count == 0,
                # Practical
                'contracts': contracts,
                'ev_600': round(avg_ev * contracts, 0),
                'sig_score': round(sig_scores.get(opt.name, 0.5), 3),
                # OI
                'oi': opt.oi,
            })
        
        # 4. Rank by avg EV, then by consensus
        results.sort(key=lambda x: (x['all_agree_positive'], x['avg_ev'], x['consensus']), reverse=True)
        
        # 5. Risk checks on each option (single-leg hypothetical)
        hours = self.T * 365.25 * 24
        for r in results:
            opt_iv_pct = self._implied_volatility(self.spot, r['strike'], self.T, r['ask'], r['type']) * 100
            risk = check_single_option({
                'name': r['name'], 'type': r['type'], 'strike': r['strike'],
                'ask': r['ask'], 'iv': opt_iv_pct,
            }, self.spot, hours, self.budget)
            r['risk'] = {
                'passed': risk['passed'],
                'score': risk['score'],
                'violations': [v['rule'] for v in risk['violations']],
                'warnings': [w['rule'] for w in risk['warnings']],
            }

        # 6. Aggregate risk summary
        risk_summary = {
            'checked': len(results),
            'all_pass': all(r['risk']['passed'] for r in results),
            'avg_score': round(np.mean([r['risk']['score'] for r in results]), 0) if results else 0,
            'fail_count': sum(1 for r in results if not r['risk']['passed']),
            'top_trade_risk': results[0]['risk'] if results else None,
        }
        # Flag risky top trades in rank table
        if results and not results[0]['risk']['passed']:
            risk_summary['warning'] = (
                f"⚠️ Top-ranked trade ({results[0]['name']}) has risk violations: "
                f"{', '.join(results[0]['risk']['violations'])}"
            )

        # 7. Build summary
        top_trade = results[0] if results else None
        rank_table = self._build_rank_table(results)
        
        # Hawkes jump stats summary
        hawkes_jump_summary = {
            'mean_jumps_per_path': float(np.mean(jump_counts_h)),
            'std_jumps_per_path': float(np.std(jump_counts_h)),
            'max_jumps_per_path': int(np.max(jump_counts_h)),
            'pct_paths_with_jumps': float(np.mean(jump_counts_h > 0)),
            'pct_paths_multi_jump': float(np.mean(jump_counts_h > 1)),
        }
        
        return {
            'spot': self.spot,
            'hours_to_expiry': hours,
            'budget': self.budget,
            'n_options': len(options),
            'models': ['Bates', 'Rough Heston', 'VG-SV', 'Hawkes'],
            'results': results,
            'top_trade': top_trade,
            'rank_table': rank_table,
            'consensus_count': sum(1 for r in results if r['all_agree_positive']),
            'risk_checks': risk_summary,
            'hawkes_jump_stats': hawkes_jump_summary,
            'timestamp': datetime.now(timezone.utc).isoformat(),
        }
    
    def _eval_2x_exit(self, opt_prices, ask, expiry_payoff, opt_type):
        """Evaluate 2x exit strategy."""
        n_paths = opt_prices.shape[0]
        n_steps = opt_prices.shape[1] - 1
        pnls = []
        sn = min(3000, n_paths)
        
        for p in range(sn):
            sold = False
            for t in range(n_steps):
                if opt_prices[p, t] >= ask * 2.0:
                    pnls.append(ask)
                    sold = True
                    break
            if not sold:
                pnls.append(expiry_payoff[p] - ask)
        
        return float(np.mean([x > 0 for x in pnls])), float(np.mean(pnls))
    
    def _bs_price(self, K, T, sigma, opt_type):
        from scipy.stats import norm
        if T <= 1e-9:
            return max(self.spot-K,0) if opt_type=='CALL' else max(K-self.spot,0)
        d1 = (np.log(max(self.spot/K,1e-10))+(0.035+sigma**2/2)*T)/(sigma*np.sqrt(T)+1e-12)
        d2 = d1-sigma*np.sqrt(T)
        if opt_type=='CALL':
            return self.spot*norm.cdf(d1)-K*np.exp(-0.035*T)*norm.cdf(d2)
        return K*np.exp(-0.035*T)*norm.cdf(-d2)-self.spot*norm.cdf(-d1)
    
    def _build_rank_table(self, results):
        lines = []
        lines.append(f"{'#':>2s} {'Contract':>11s} {'T':>1s} {'Strike':>7s} {'Ask':>5s} "
                     f"{'BatesWR':>8s} {'RoughWR':>8s} {'VG-WR':>8s} {'HawkWR':>8s} "
                     f"{'AvgEV':>7s} {'$600':>8s} {'Risk':>5s} {'Cons':>4s}")
        lines.append("-" * 106)
        
        for i, r in enumerate(results[:15]):
            risk_flag = '✓' if r.get('risk', {}).get('passed', True) else '✗'
            risk_score = r.get('risk', {}).get('score', 100)
            lines.append(
                f"{i+1:>2d} {r['name']:>11s} {r['type'][0]:>1s} "
                f"${r['strike']:>6,.0f} ${r['ask']:<4.1f} "
                f"{r['bates_wr']:>7.1%} {r['rough_wr']:>7.1%} {r['vg_wr']:>7.1%} {r['hawkes_wr']:>7.1%} "
                f"${r['avg_ev']:>+6.2f} ${r['ev_600']:>+7,.0f} "
                f"{risk_flag}{risk_score:>3d} "
                f"{'✓' if r['all_agree_positive'] else ('✗' if r['all_agree_negative'] else '~'):>4s}"
            )
        
        return "\n".join(lines)
    
    def check_risk(self, positions: List[Dict], budget: float = None) -> Dict:
        """
        Run structural risk checks on a proposed multi-leg position.

        Args:
            positions: List of position dicts with keys:
                contract/name, type/CALL|PUT, strike, qty, entry_price, cost, iv(%)
            budget: Override budget (defaults to self.budget)

        Returns:
            Risk check result dict from RiskRuleEngine.check_position().
        """
        engine = RiskRuleEngine()
        hours = self.T * 365.25 * 24
        bdgt = budget if budget is not None else self.budget
        return engine.check_position(positions, self.spot, hours, bdgt)

    def suggest_risk_fix(self, positions: List[Dict], budget: float = None) -> List[str]:
        """Get fix suggestions for a violating position."""
        engine = RiskRuleEngine()
        hours = self.T * 365.25 * 24
        bdgt = budget if budget is not None else self.budget
        return engine.suggest_fix(positions, self.spot, hours, bdgt)

    def record_outcome(self, option_name: str, recent_path: np.ndarray, 
                       was_profitable: bool, pnl: float):
        """Record a trade outcome for signature learning."""
        self.path_history.append((recent_path, was_profitable))
        self.sig_filter.add_trade_result(recent_path, was_profitable)
        if len(self.path_history) > 1000:
            self.path_history = self.path_history[-1000:]
