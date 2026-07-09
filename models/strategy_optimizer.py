"""
Multi-Leg Strategy Search & Optimization Engine
================================================
Automatically enumerates, prices, and ranks option combinations
across straddles, strangles, spreads, butterflies, iron condors,
and risk reversals.

Usage:
    pipeline = UnifiedPipeline(spot=1706, hours_to_expiry=10.5)
    optimizer = StrategyOptimizer(pipeline, budget=600)
    results = optimizer.search(chain, max_combos=200)
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from itertools import combinations, product
from models.unified_pipeline import UnifiedPipeline, OptionSpec


# ──────────────────────────────────────────────────────────
# Strategy Type Definitions
# ──────────────────────────────────────────────────────────

class StrategyType:
    STRADDLE = 'straddle'             # 同价C+P
    STRANGLE = 'strangle'             # 异价C+P
    BULL_CALL_SPREAD = 'bull_call'    # 买低C + 卖高C
    BEAR_PUT_SPREAD = 'bear_put'      # 买高P + 卖低P
    BUTTERFLY_CALL = 'butterfly_call'  # CALL蝴蝶: 买两翼 + 卖中间
    BUTTERFLY_PUT = 'butterfly_put'    # PUT蝴蝶
    IRON_CONDOR = 'iron_condor'       # 卖两翼 + 买更远两翼
    RISK_REVERSAL_BULL = 'risk_rev_bull'  # 买C + 卖P (看多)
    RISK_REVERSAL_BEAR = 'risk_rev_bear'  # 卖C + 买P (看空)
    CALENDAR = 'calendar'             # 卖近期+买远期 (暂不实现)

    @classmethod
    def all_active(cls) -> List[str]:
        return [
            cls.STRADDLE, cls.STRANGLE,
            cls.BULL_CALL_SPREAD, cls.BEAR_PUT_SPREAD,
            cls.BUTTERFLY_CALL, cls.BUTTERFLY_PUT,
            cls.IRON_CONDOR,
            cls.RISK_REVERSAL_BULL, cls.RISK_REVERSAL_BEAR,
        ]


# ──────────────────────────────────────────────────────────
# Leg & Strategy Result
# ──────────────────────────────────────────────────────────

@dataclass
class Leg:
    """Single leg of a strategy."""
    name: str
    opt_type: str   # 'CALL' or 'PUT'
    strike: float
    ask: float
    quantity: int = 1  # positive=buy, negative=sell

    def payoff(self, spot_at_expiry):
        """Terminal payoff per unit (before quantity multiplier, before premium).
        Works with both scalar and numpy array inputs."""
        if self.opt_type == 'CALL':
            return np.maximum(spot_at_expiry - self.strike, 0.0)
        else:
            return np.maximum(self.strike - spot_at_expiry, 0.0)

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    def __repr__(self):
        side = 'buy' if self.quantity > 0 else 'sell'
        qty = abs(self.quantity)
        if qty == 1:
            return f"{self.name}({side})"
        return f"{qty}x{self.name}({side})"


# ──────────────────────────────────────────────────────────
# StrategyOptimizer
# ──────────────────────────────────────────────────────────

class StrategyOptimizer:
    """Search and optimize multi-leg option strategies."""

    def __init__(self, pipeline: UnifiedPipeline, budget: float = 600.0):
        """
        Args:
            pipeline: UnifiedPipeline instance (with spot, T, models)
            budget: Total budget in USD
        """
        self.pipeline = pipeline
        self.spot = pipeline.spot
        self.T = pipeline.T
        self.budget = budget
        self._mc_paths: Optional[np.ndarray] = None  # cached MC paths

    # ── MC Paths ──────────────────────────────────────

    def _get_mc_paths(self, n_paths: int = 2000) -> np.ndarray:
        """Lazy-load/cache MC simulation paths."""
        if self._mc_paths is not None and self._mc_paths.shape[0] >= n_paths:
            return self._mc_paths[:n_paths]
        self._mc_paths = self.pipeline._simulate_bates(max(n_paths, 2000))
        return self._mc_paths[:n_paths]

    # ── Strategy Payoff Functions ─────────────────────

    @staticmethod
    def _payoff_straddle(spot: np.ndarray, K: float) -> np.ndarray:
        return np.abs(spot - K)

    @staticmethod
    def _payoff_strangle(spot: np.ndarray, Kc: float, Kp: float) -> np.ndarray:
        return np.maximum(spot - Kc, 0) + np.maximum(Kp - spot, 0)

    @staticmethod
    def _payoff_bull_call(spot: np.ndarray, K1: float, K2: float) -> np.ndarray:
        return np.minimum(np.maximum(spot - K1, 0), K2 - K1)

    @staticmethod
    def _payoff_bear_put(spot: np.ndarray, K1: float, K2: float) -> np.ndarray:
        return np.minimum(np.maximum(K2 - spot, 0), K2 - K1)

    @staticmethod
    def _payoff_butterfly(spot: np.ndarray, K1: float, K2: float, K3: float) -> np.ndarray:
        return np.maximum(spot - K1, 0) - 2 * np.maximum(spot - K2, 0) + np.maximum(spot - K3, 0)

    @staticmethod
    def _payoff_iron_condor(spot: np.ndarray, K1: float, K2: float, K3: float, K4: float) -> np.ndarray:
        return (np.maximum(K1 - spot, 0) - np.maximum(K2 - spot, 0)
                - np.maximum(spot - K3, 0) + np.maximum(spot - K4, 0))

    @staticmethod
    def _payoff_risk_reversal_bull(spot: np.ndarray, Kc: float, Kp: float) -> np.ndarray:
        return np.maximum(spot - Kc, 0) - np.maximum(Kp - spot, 0)

    @staticmethod
    def _payoff_risk_reversal_bear(spot: np.ndarray, Kc: float, Kp: float) -> np.ndarray:
        return np.maximum(Kp - spot, 0) - np.maximum(spot - Kc, 0)

    # ── Combinatorial Enumeration ─────────────────────

    def _enum_straddles(self, chain: List[OptionSpec]) -> List[Dict]:
        """For each strike that has both CALL and PUT, create a straddle."""
        results = []
        calls = {o.strike: o for o in chain if o.opt_type == 'CALL'}
        puts = {o.strike: o for o in chain if o.opt_type == 'PUT'}

        for K in sorted(set(calls.keys()) & set(puts.keys())):
            c = calls[K]
            p = puts[K]
            cost = c.ask + p.ask
            if cost <= 0 or cost > self.budget:
                continue

            legs = [Leg(c.name, 'CALL', K, c.ask, 1),
                    Leg(p.name, 'PUT', K, p.ask, 1)]

            results.append({
                'type': StrategyType.STRADDLE,
                'legs': legs,
                'cost': cost,
                'max_profit': float('inf'),
                'max_loss': cost,
                'breakeven': [round(K - cost, 2), round(K + cost, 2)],
                'strikes': [K],
                'params': {'K': K},
            })
        return results

    def _enum_strangles(self, chain: List[OptionSpec]) -> List[Dict]:
        """All CALL-PUT pairs with call strike > put strike."""
        results = []
        calls = sorted([o for o in chain if o.opt_type == 'CALL'], key=lambda x: x.strike)
        puts = sorted([o for o in chain if o.opt_type == 'PUT'], key=lambda x: x.strike)

        for c in calls:
            for p in puts:
                if c.strike <= p.strike:
                    continue
                cost = c.ask + p.ask
                if cost <= 0 or cost > self.budget:
                    continue

                legs = [Leg(c.name, 'CALL', c.strike, c.ask, 1),
                        Leg(p.name, 'PUT', p.strike, p.ask, 1)]

                results.append({
                    'type': StrategyType.STRANGLE,
                    'legs': legs,
                    'cost': cost,
                    'max_profit': float('inf'),
                    'max_loss': cost,
                    'breakeven': [round(p.strike - cost, 2), round(c.strike + cost, 2)],
                    'strikes': [c.strike, p.strike],
                    'params': {'Kc': c.strike, 'Kp': p.strike},
                })
        return results

    def _enum_bull_call_spreads(self, chain: List[OptionSpec]) -> List[Dict]:
        """Buy lower-strike CALL, sell higher-strike CALL."""
        results = []
        calls = sorted([o for o in chain if o.opt_type == 'CALL'], key=lambda x: x.strike)

        for i, c1 in enumerate(calls):
            for c2 in calls[i + 1:]:
                cost = c1.ask - c2.ask  # buy low, sell high → debit (positive)
                if cost <= 0 or cost > self.budget:
                    continue
                max_profit = (c2.strike - c1.strike) - cost
                if max_profit <= 0:
                    continue

                legs = [Leg(c1.name, 'CALL', c1.strike, c1.ask, 1),
                        Leg(c2.name, 'CALL', c2.strike, c2.ask, -1)]

                results.append({
                    'type': StrategyType.BULL_CALL_SPREAD,
                    'legs': legs,
                    'cost': cost,
                    'max_profit': max_profit,
                    'max_loss': cost,
                    'breakeven': [round(c1.strike + cost, 2)],
                    'strikes': [c1.strike, c2.strike],
                    'params': {'K1': c1.strike, 'K2': c2.strike},
                })
        return results

    def _enum_bear_put_spreads(self, chain: List[OptionSpec]) -> List[Dict]:
        """Buy higher-strike PUT, sell lower-strike PUT."""
        results = []
        puts = sorted([o for o in chain if o.opt_type == 'PUT'], key=lambda x: x.strike)

        for i, p1 in enumerate(puts):
            for p2 in puts[i + 1:]:
                # p1 = lower strike (sell), p2 = higher strike (buy)
                cost = p2.ask - p1.ask  # buy high, sell low → debit
                if cost <= 0 or cost > self.budget:
                    continue
                max_profit = (p2.strike - p1.strike) - cost
                if max_profit <= 0:
                    continue

                legs = [Leg(p2.name, 'PUT', p2.strike, p2.ask, 1),
                        Leg(p1.name, 'PUT', p1.strike, p1.ask, -1)]

                results.append({
                    'type': StrategyType.BEAR_PUT_SPREAD,
                    'legs': legs,
                    'cost': cost,
                    'max_profit': max_profit,
                    'max_loss': cost,
                    'breakeven': [round(p2.strike - cost, 2)],
                    'strikes': [p1.strike, p2.strike],
                    'params': {'K1': p1.strike, 'K2': p2.strike},
                })
        return results

    def _enum_butterflies(self, chain: List[OptionSpec]) -> List[Dict]:
        """CALL and PUT butterflies: K1 < K2 < K3, symmetric spacing preferred."""
        results = []

        # CALL butterflies
        calls = sorted([o for o in chain if o.opt_type == 'CALL'], key=lambda x: x.strike)
        for i, c1 in enumerate(calls):
            for j, c2 in enumerate(calls[i + 1:], i + 1):
                for c3 in calls[j + 1:]:
                    wing_width = c2.strike - c1.strike
                    if abs((c3.strike - c2.strike) - wing_width) / wing_width > 0.1:
                        continue  # only symmetric butterflies
                    cost = c1.ask + c3.ask - 2 * c2.ask
                    if cost <= 0 or cost > self.budget:
                        continue
                    max_profit = wing_width - cost
                    if max_profit <= 0:
                        continue

                    legs = [Leg(c1.name, 'CALL', c1.strike, c1.ask, 1),
                            Leg(c2.name, 'CALL', c2.strike, c2.ask, -2),
                            Leg(c3.name, 'CALL', c3.strike, c3.ask, 1)]

                    results.append({
                        'type': StrategyType.BUTTERFLY_CALL,
                        'legs': legs,
                        'cost': cost,
                        'max_profit': max_profit,
                        'max_loss': cost,
                        'breakeven': [round(c1.strike + cost, 2), round(c3.strike - cost, 2)],
                        'strikes': [c1.strike, c2.strike, c3.strike],
                        'params': {'K1': c1.strike, 'K2': c2.strike, 'K3': c3.strike},
                    })

        # PUT butterflies
        puts = sorted([o for o in chain if o.opt_type == 'PUT'], key=lambda x: x.strike)
        for i, p1 in enumerate(puts):
            for j, p2 in enumerate(puts[i + 1:], i + 1):
                for p3 in puts[j + 1:]:
                    wing_width = p2.strike - p1.strike
                    if abs((p3.strike - p2.strike) - wing_width) / wing_width > 0.1:
                        continue
                    cost = p1.ask + p3.ask - 2 * p2.ask
                    if cost <= 0 or cost > self.budget:
                        continue
                    max_profit = wing_width - cost
                    if max_profit <= 0:
                        continue

                    legs = [Leg(p1.name, 'PUT', p1.strike, p1.ask, 1),
                            Leg(p2.name, 'PUT', p2.strike, p2.ask, -2),
                            Leg(p3.name, 'PUT', p3.strike, p3.ask, 1)]

                    results.append({
                        'type': StrategyType.BUTTERFLY_PUT,
                        'legs': legs,
                        'cost': cost,
                        'max_profit': max_profit,
                        'max_loss': cost,
                        'breakeven': [round(p1.strike + cost, 2), round(p3.strike - cost, 2)],
                        'strikes': [p1.strike, p2.strike, p3.strike],
                        'params': {'K1': p1.strike, 'K2': p2.strike, 'K3': p3.strike},
                    })
        return results

    def _enum_iron_condors(self, chain: List[OptionSpec]) -> List[Dict]:
        """Sell put spread + sell call spread: K1 < K2 < K3 < K4 (wings same width)."""
        results = []
        puts = sorted([o for o in chain if o.opt_type == 'PUT'], key=lambda x: x.strike)
        calls = sorted([o for o in chain if o.opt_type == 'CALL'], key=lambda x: x.strike)

        for i, p1 in enumerate(puts):  # buy lower PUT (wing)
            for p2 in puts[i + 1:]:    # sell higher PUT (body)
                put_width = p2.strike - p1.strike
                if put_width <= 0:
                    continue
                for c3 in calls:       # sell lower CALL (body)
                    if c3.strike <= p2.strike:
                        continue
                    for c4 in calls:   # buy higher CALL (wing)
                        if c4.strike <= c3.strike:
                            continue
                        call_width = c4.strike - c3.strike
                        if abs(call_width - put_width) / max(put_width, 1) > 0.15:
                            continue  # wings roughly symmetric

                        credit = p2.ask - p1.ask + c3.ask - c4.ask  # positive = credit received
                        if credit <= 0:
                            continue
                        max_loss = put_width - credit
                        cost = max_loss  # for budget check: cost = max_loss (margin)
                        if cost > self.budget:
                            continue

                        legs = [Leg(p1.name, 'PUT', p1.strike, p1.ask, 1),
                                Leg(p2.name, 'PUT', p2.strike, p2.ask, -1),
                                Leg(c3.name, 'CALL', c3.strike, c3.ask, -1),
                                Leg(c4.name, 'CALL', c4.strike, c4.ask, 1)]

                        results.append({
                            'type': StrategyType.IRON_CONDOR,
                            'legs': legs,
                            'cost': credit,  # premium received
                            'max_profit': credit,
                            'max_loss': max_loss,
                            'breakeven': [round(p2.strike - credit, 2), round(c3.strike + credit, 2)],
                            'strikes': [p1.strike, p2.strike, c3.strike, c4.strike],
                            'params': {'K1': p1.strike, 'K2': p2.strike, 'K3': c3.strike, 'K4': c4.strike},
                        })
        return results

    def _enum_risk_reversals(self, chain: List[OptionSpec]) -> List[Dict]:
        """Bull: buy CALL + sell PUT.  Bear: sell CALL + buy PUT."""
        results = []
        calls = sorted([o for o in chain if o.opt_type == 'CALL'], key=lambda x: x.strike)
        puts = sorted([o for o in chain if o.opt_type == 'PUT'], key=lambda x: x.strike)

        for c in calls:
            for p in puts:
                # Bullish: buy CALL + sell PUT
                cost_bull = c.ask - p.ask
                if 0 < cost_bull <= self.budget:
                    legs = [Leg(c.name, 'CALL', c.strike, c.ask, 1),
                            Leg(p.name, 'PUT', p.strike, p.ask, -1)]
                    results.append({
                        'type': StrategyType.RISK_REVERSAL_BULL,
                        'legs': legs,
                        'cost': cost_bull,
                        'max_profit': float('inf'),
                        'max_loss': p.strike + cost_bull,  # worst: spot→0, put assigned
                        'breakeven': [round(c.strike + cost_bull, 2)],
                        'strikes': [c.strike, p.strike],
                        'params': {'Kc': c.strike, 'Kp': p.strike},
                    })

                # Bearish: sell CALL + buy PUT
                cost_bear = p.ask - c.ask
                if 0 < cost_bear <= self.budget:
                    legs = [Leg(c.name, 'CALL', c.strike, c.ask, -1),
                            Leg(p.name, 'PUT', p.strike, p.ask, 1)]
                    results.append({
                        'type': StrategyType.RISK_REVERSAL_BEAR,
                        'legs': legs,
                        'cost': cost_bear,
                        'max_profit': p.strike - cost_bear,  # spot→0
                        'max_loss': float('inf'),  # call side unlimited
                        'breakeven': [round(p.strike - cost_bear, 2)],
                        'strikes': [c.strike, p.strike],
                        'params': {'Kc': c.strike, 'Kp': p.strike},
                    })
        return results

    # ── MC Strategy Pricing ───────────────────────────

    def price_strategy(self, strategy: Dict, n_paths: int = 2000) -> Dict:
        """
        Monte Carlo pricing for a multi-leg strategy.

        1. Generate n_paths spot price paths
        2. For each path, compute per-leg payoff × quantity
        3. Net payoff = sum(leg payoffs) - cost
        4. Statistics: win_rate, EV, Sharpe, VaR, CVaR

        Args:
            strategy: Dict with 'type', 'legs', 'cost', 'params'
            n_paths: Number of MC paths

        Returns:
            Dict with mc_win_rate, mc_avg_pnl, sharpe, var95, cvar95, etc.
        """
        paths = self._get_mc_paths(n_paths)
        final_spots = paths[:, -1]
        n = len(final_spots)

        # Compute terminal payoff for each leg, multiplied by quantity
        total_payoff = np.zeros(n)
        for leg in strategy['legs']:
            total_payoff += leg.payoff(final_spots) * leg.quantity

        cost = strategy['cost']
        pnl = total_payoff - cost

        win_rate = float(np.mean(pnl > 0))
        avg_pnl = float(np.mean(pnl))
        std_pnl = float(np.std(pnl))
        sharpe = avg_pnl / std_pnl if std_pnl > 1e-10 else 0.0

        # VaR and CVaR at 95%
        sorted_pnl = np.sort(pnl)
        var_idx = max(0, int(n * 0.05))
        var95 = float(sorted_pnl[var_idx])
        cvar95 = float(np.mean(sorted_pnl[:var_idx + 1]))

        # Max drawdown-like metric: worst case
        worst_case = float(sorted_pnl[0])

        # Risk-reward ratio: avg win / avg loss (absolute)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
        avg_loss = float(np.mean(np.abs(losses))) if len(losses) > 0 else 1.0
        risk_reward = avg_win / avg_loss if avg_loss > 0 else float('inf')

        # Cost efficiency: expected profit per dollar of cost
        cost_efficiency = avg_pnl / cost if cost > 0 else 0.0

        # Contracts affordable within budget
        contracts = int(self.budget / cost) if cost > 0 else 0

        return {
            'mc_win_rate': round(win_rate, 4),
            'mc_avg_pnl': round(avg_pnl, 2),
            'mc_std_pnl': round(std_pnl, 2),
            'sharpe': round(sharpe, 4),
            'var95': round(var95, 2),
            'cvar95': round(cvar95, 2),
            'worst_case': round(worst_case, 2),
            'risk_reward': round(risk_reward, 4) if risk_reward != float('inf') else risk_reward,
            'cost_efficiency': round(cost_efficiency, 4),
            'contracts_for_budget': contracts,
            'pnl_distribution': {
                'p10': round(float(np.percentile(pnl, 10)), 2),
                'p25': round(float(np.percentile(pnl, 25)), 2),
                'p50': round(float(np.percentile(pnl, 50)), 2),
                'p75': round(float(np.percentile(pnl, 75)), 2),
                'p90': round(float(np.percentile(pnl, 90)), 2),
            },
        }

    # ── Weight Optimization ───────────────────────────

    def optimize_weights(self, strategy: Dict, grid_size: int = 5) -> Dict:
        """
        Optimize leg quantities via grid search to maximize Sharpe.
        Constraint: total cost ≤ budget, all quantities ≥ 0 (buy-only) or
        allow shorts for spread legs.

        For spread-like strategies, we fix the short legs at -1 and
        optimize the long leg quantity. For straddle/strangle we
        optimize each leg independently.

        Args:
            strategy: Strategy dict with 'legs' and 'cost'
            grid_size: Number of grid points per dimension

        Returns:
            Dict with optimized weights, sharpe, and corresponding stats
        """
        base_cost = strategy['cost']  # cost per unit at quantity=1
        n_legs = len(strategy['legs'])
        leg_asks = [abs(l.ask) for l in strategy['legs']]

        best_sharpe = -float('inf')
        best_quantities = None
        best_stats = None

        # For strategies with short legs (negative quantity), treat them as fixed
        fixed_shorts = [(i, l) for i, l in enumerate(strategy['legs']) if l.quantity < 0]
        free_longs = [(i, l) for i, l in enumerate(strategy['legs']) if l.quantity > 0]

        if len(free_longs) <= 2:
            # Simple grid over long leg quantities
            ranges = [range(1, grid_size + 1) for _ in free_longs]

            for q_tuple in product(*ranges):
                # Build quantity vector
                quantities = [0] * n_legs
                for (idx, _), q in zip(free_longs, q_tuple):
                    quantities[idx] = q
                for idx, _ in fixed_shorts:
                    quantities[idx] = -1  # fixed

                # Compute total cost
                total_cost = sum(
                    strategy['legs'][i].ask * quantities[i]
                    for i in range(n_legs)
                )
                if total_cost > self.budget or total_cost <= 0:
                    continue

                # MC pricing with these quantities
                stats = self._price_with_quantities(strategy, quantities)
                if stats['sharpe'] > best_sharpe:
                    best_sharpe = stats['sharpe']
                    best_quantities = quantities.copy()
                    best_stats = stats

        if best_stats is None:
            # Fallback: use unit quantities
            best_quantities = [l.quantity for l in strategy['legs']]
            best_stats = self.price_strategy(strategy)

        return {
            'quantities': best_quantities,
            'total_cost': sum(strategy['legs'][i].ask * best_quantities[i] for i in range(n_legs)),
            'sharpe': best_stats['sharpe'],
            'mc_win_rate': best_stats['mc_win_rate'],
            'mc_avg_pnl': best_stats['mc_avg_pnl'],
            'stats': best_stats,
        }

    def _price_with_quantities(self, strategy: Dict, quantities: List[int],
                               n_paths: int = 2000) -> Dict:
        """MC pricing with custom leg quantities."""
        paths = self._get_mc_paths(n_paths)
        final_spots = paths[:, -1]
        n = len(final_spots)

        total_payoff = np.zeros(n)
        total_cost = 0.0
        for i, leg in enumerate(strategy['legs']):
            total_payoff += leg.payoff(final_spots) * quantities[i]
            total_cost += leg.ask * quantities[i]

        pnl = total_payoff - total_cost
        win_rate = float(np.mean(pnl > 0))
        avg_pnl = float(np.mean(pnl))
        std_pnl = float(np.std(pnl))
        sharpe = avg_pnl / std_pnl if std_pnl > 1e-10 else 0.0

        return {
            'sharpe': round(sharpe, 4),
            'mc_win_rate': round(win_rate, 4),
            'mc_avg_pnl': round(avg_pnl, 2),
            'mc_std_pnl': round(std_pnl, 2),
        }

    # ── Strategy Scoring ──────────────────────────────

    @staticmethod
    def score_strategy(strategy: Dict) -> float:
        """
        Composite score: higher = better.
        Sharpe dominates (30 pts), win_rate (20), cost_efficiency (20),
        risk_reward (15), low loss bonus (15).
        """
        score = 0.0
        rr = strategy.get('risk_reward', 0)
        if rr == float('inf'):
            rr = 10.0  # cap for scoring

        score += strategy.get('sharpe', 0) * 30
        score += strategy.get('mc_win_rate', 0) * 20
        score += min(strategy.get('cost_efficiency', 0) * 10, 20)
        score += min(rr, 5) * 3  # cap risk_reward contribution at 15
        if strategy.get('cost', float('inf')) < 600 * 0.5:  # default budget check
            score += 15
        return round(score, 2)

    # ── Main Search ───────────────────────────────────

    def search(self, option_chain: List[OptionSpec], max_combos: int = 500,
               n_mc_paths: int = 2000) -> List[Dict]:
        """
        Enumerate all multi-leg combinations, price them with MC,
        score, and rank.

        Args:
            option_chain: List of OptionSpec objects
            max_combos: Max combinations to enumerate per strategy type
            n_mc_paths: MC simulation paths for pricing

        Returns:
            Sorted list of strategy results (best first)
        """
        print(f"\n{'='*60}")
        print(f"Strategy Optimizer Search")
        print(f"{'='*60}")
        print(f"Spot=${self.spot:.0f}  T={self.T*365.25*24:.1f}h  Budget=${self.budget:.0f}")
        print(f"Chain: {len(option_chain)} options "
              f"({sum(1 for o in option_chain if o.opt_type=='CALL')}C / "
              f"{sum(1 for o in option_chain if o.opt_type=='PUT')}P)")

        # 1. Enumerate all strategies
        strategies = []
        strategies.extend(self._enum_straddles(option_chain))
        strategies.extend(self._enum_strangles(option_chain))
        strategies.extend(self._enum_bull_call_spreads(option_chain))
        strategies.extend(self._enum_bear_put_spreads(option_chain))
        strategies.extend(self._enum_butterflies(option_chain))
        strategies.extend(self._enum_iron_condors(option_chain))
        strategies.extend(self._enum_risk_reversals(option_chain))

        print(f"\n  Enumerated {len(strategies)} candidates across {len(StrategyType.all_active())} strategies")

        # 2. Limit combos if needed
        if len(strategies) > max_combos:
            # Keep diverse types: sample proportionally
            from collections import Counter
            type_counts = Counter(s['type'] for s in strategies)
            strategies_limited = []
            per_type = max(1, max_combos // len(type_counts))
            seen_types = set()
            for s in strategies:
                st = s['type']
                count = sum(1 for x in strategies_limited if x['type'] == st)
                if count < per_type:
                    strategies_limited.append(s)
            strategies = strategies_limited[:max_combos]
            print(f"  Limited to {len(strategies)} candidates")

        # 3. MC price each strategy
        print(f"\n  Pricing {len(strategies)} strategies with {n_mc_paths} MC paths...")
        results = []
        for i, s in enumerate(strategies):
            if (i + 1) % 50 == 0 or i == 0:
                print(f"    {i+1}/{len(strategies)}...")

            pricing = self.price_strategy(s, n_paths=n_mc_paths)

            # Merge strategy info with pricing
            merged = {**s, **pricing}

            # Add leg string for display
            merged['legs_str'] = ' + '.join(str(l) for l in s['legs'])

            # Compute score
            merged['score'] = self.score_strategy(merged)

            results.append(merged)

        # 4. Sort by score descending
        results.sort(key=lambda x: x['score'], reverse=True)

        # 5. Report
        print(f"\n  Top results by score:")
        self._print_top(results, 10)

        return results

    def _print_top(self, results: List[Dict], n: int = 10):
        """Pretty-print top N results."""
        header = (f"{'#':>2s} {'Type':>16s} {'Sharpe':>7s} {'WR%':>6s} "
                  f"{'EV($)':>7s} {'Cost($)':>8s} {'Score':>7s} {'Legs'}")
        print(header)
        print("-" * 100)
        for i, r in enumerate(results[:n]):
            legs_short = r['legs_str'][:50]
            print(f"{i+1:>2d} {r['type']:>16s} {r['sharpe']:>7.3f} "
                  f"{r['mc_win_rate']*100:>5.1f}% "
                  f"${r['mc_avg_pnl']:>+6.2f} ${r['cost']:>7.2f} "
                  f"{r['score']:>7.1f} {legs_short}")

    # ── Budget-Optimal Allocation ─────────────────────

    def find_best_for_budget(self, option_chain: List[OptionSpec],
                             n_mc_paths: int = 2000) -> Dict:
        """
        Find the single best multi-leg strategy for the given budget.
        Also tries weight optimization on the top candidate.

        Returns:
            Dict with recommended strategy, allocation, and rationale.
        """
        results = self.search(option_chain, max_combos=500, n_mc_paths=n_mc_paths)

        if not results:
            return {'error': 'No viable strategies found'}

        best = results[0]

        # Try weight optimization on the best strategy
        opt = self.optimize_weights(best)

        # Build recommendation
        recommendation = {
            'best_strategy': best,
            'optimized_weights': opt,
            'budget': self.budget,
            'spot': self.spot,
            'hours_to_expiry': self.T * 365.25 * 24,
            'top_3': results[:3],
            'rationale': self._build_rationale(best, opt),
        }

        return recommendation

    def _build_rationale(self, strategy: Dict, opt_weights: Dict) -> str:
        """Build a human-readable rationale for the recommendation."""
        lines = []
        stype = strategy['type'].replace('_', ' ').title()

        lines.append(f"推荐策略: {stype}")
        lines.append(f"腿: {strategy['legs_str']}")
        lines.append(f"成本: ${strategy['cost']:.1f}")
        lines.append(f"MC胜率: {strategy['mc_win_rate']*100:.1f}%")
        lines.append(f"MC期望收益: ${strategy['mc_avg_pnl']:+.2f}")
        lines.append(f"Sharpe: {strategy['sharpe']:.3f}")

        if strategy['max_profit'] != float('inf'):
            lines.append(f"最大利润: ${strategy['max_profit']:.1f}")
        else:
            lines.append(f"最大利润: 无限")

        lines.append(f"最大亏损: ${strategy['max_loss']:.1f}")
        lines.append(f"盈亏平衡点: {strategy['breakeven']}")
        lines.append(f"可买合约数: {strategy.get('contracts_for_budget', 'N/A')}")

        if opt_weights and opt_weights.get('quantities') != [l.quantity for l in strategy['legs']]:
            lines.append(f"\n优化后配比: {opt_weights['quantities']}")
            lines.append(f"优化后Sharpe: {opt_weights['sharpe']:.3f}")

        return "\n".join(lines)

    # ── Quick Analysis (for $600 question) ────────────

    def answer_budget_question(self, option_chain: List[OptionSpec]) -> Dict:
        """
        Quick answer to "how to spend my $600 budget?" using
        multi-leg strategy optimization.
        """
        recommendation = self.find_best_for_budget(option_chain)

        if 'error' in recommendation:
            return recommendation

        print(f"\n{'='*60}")
        print(f"💰 ${self.budget:.0f} 预算最优多腿配置")
        print(f"{'='*60}")
        print(recommendation['rationale'])

        # Also compare with top single-leg options
        single_results = self.pipeline.analyze(option_chain, use_rl=False, use_signature=False)
        if single_results.get('top_trade'):
            top_single = single_results['top_trade']
            print(f"\n📊 对比: 最优单腿")
            print(f"  {top_single['name']}: "
                  f"EV=${top_single['avg_ev']:+.3f}/合约, "
                  f"${self.budget:.0f}可买{top_single['contracts']}张, "
                  f"预计${top_single['ev_600']:+.0f}")

        return recommendation


# ──────────────────────────────────────────────────────────
# Demo / Test
# ──────────────────────────────────────────────────────────

def demo():
    """Run validation test with yesterday's real option chain."""
    from models.unified_pipeline import UnifiedPipeline

    pipeline = UnifiedPipeline(spot=1706, hours_to_expiry=10.5)

    chain = [
        OptionSpec('1700-P', 'PUT', 1700, 9.80, 0),
        OptionSpec('1725-P', 'PUT', 1725, 15.80, 0),
        OptionSpec('1750-P', 'PUT', 1750, 29.0, 0),
        OptionSpec('1675-P', 'PUT', 1675, 3.20, 0),
        OptionSpec('1750-C', 'CALL', 1750, 9.80, 0),
        OptionSpec('1775-C', 'CALL', 1775, 2.00, 0),
        OptionSpec('1725-C', 'CALL', 1725, 18.20, 0),
        OptionSpec('1800-C', 'CALL', 1800, 1.40, 0),
    ]

    optimizer = StrategyOptimizer(pipeline, budget=600)

    print("\n" + "=" * 60)
    print("  Strategy Optimizer Validation Test")
    print("=" * 60)

    # --- Run search ---
    results = optimizer.search(chain, max_combos=200)

    print(f"\n{'='*60}")
    print("🏆 TOP 10 多腿策略:")
    print(f"{'='*60}")
    for i, r in enumerate(results[:10]):
        print(f"  {i+1}. {r['type']:18s} {r['legs_str']:35s} "
              f"成本${r['cost']:>6.1f} Sharpe={r['sharpe']:>6.3f} "
              f"胜率={r['mc_win_rate']*100:>5.1f}% EV=${r['mc_avg_pnl']:>+7.1f} "
              f"Score={r['score']:>6.1f}")

    # --- Detailed view of top 3 ---
    print(f"\n{'='*60}")
    print("📋 前三名策略详情:")
    print(f"{'='*60}")
    for i, r in enumerate(results[:3]):
        print(f"\n--- #{i+1} {r['type'].replace('_',' ').title()} ---")
        print(f"  腿: {r['legs_str']}")
        max_profit_str = f"${r['max_profit']:.1f}" if r['max_profit'] != float('inf') else '无限'
        print(f"  成本: ${r['cost']:.2f}  最大利润: {max_profit_str}  最大亏损: ${r['max_loss']:.1f}")
        print(f"  盈亏平衡: {r['breakeven']}")
        print(f"  MC胜率: {r['mc_win_rate']*100:.1f}%  EV: ${r['mc_avg_pnl']:+.2f}  Sharpe: {r['sharpe']:.3f}")
        print(f"  VaR95: ${r['var95']:+.2f}  CVaR95: ${r['cvar95']:+.2f}")
        print(f"  风险收益比: {r.get('risk_reward','N/A')}  成本效率: {r.get('cost_efficiency','N/A')}")
        print(f"  ${optimizer.budget:.0f} 可买合约: {r['contracts_for_budget']} 张")
        print(f"  PnL分布: P10=${r['pnl_distribution']['p10']:+.1f} P50=${r['pnl_distribution']['p50']:+.1f} P90=${r['pnl_distribution']['p90']:+.1f}")

    # --- Answer the $600 question ---
    print(f"\n{'='*60}")
    print("💰 $600 预算最优多腿配置:")
    print(f"{'='*60}")
    rec = optimizer.answer_budget_question(chain)

    return results, rec


if __name__ == '__main__':
    demo()
