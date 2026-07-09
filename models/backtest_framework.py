"""
Systematic Backtest Framework
==============================
Validates the 3-model pipeline (Bates + Rough Heston + VG-SV) on historical/simulated data.

Usage:
    from models.backtest_framework import BacktestEngine, generate_historical_scenarios
    from models.unified_pipeline import UnifiedPipeline

    engine = BacktestEngine()
    scenarios = generate_historical_scenarios(50)
    results = engine.run(scenarios)
    engine.print_report(results)
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import json

from models.unified_pipeline import UnifiedPipeline, OptionSpec


# ---------------------------------------------------------------------------
# Scenario generation
# ---------------------------------------------------------------------------

def generate_historical_scenarios(n_scenarios: int = 50) -> List[Dict]:
    """
    Generate realistic synthetic historical option expiry scenarios.
    
    Each scenario simulates a market state at T-hours before expiry with an
    option chain, and a known actual outcome (spot price at expiry).
    
    Market regimes:
      - RANGE:   spot moves ±1%, low vol
      - TREND:   spot drifts +2% ± 2%, directional bias
      - TURMOIL: spot ±5% wild swings, high vol
    
    Returns:
        List of scenario dicts with keys:
            date, spot, hours, regime, options, actual_spot_at_expiry
    """
    scenarios = []
    np.random.seed(42)
    
    # Spot bins (ETH-like range: 1200–2400)
    spot_bins = [1200, 1400, 1600, 1800, 2000, 2200, 2400]
    hour_bins = [6, 12, 24, 48, 72]
    
    # Strike ladder multipliers relative to spot
    strike_deltas = [-120, -80, -50, -25, 0, 25, 50, 80, 120]
    
    for i in range(n_scenarios):
        # Diverse market conditions
        spot = float(np.random.choice(spot_bins))
        hours = int(np.random.choice(hour_bins))
        regime = np.random.choice(['RANGE', 'TREND', 'TURMOIL'], p=[0.4, 0.4, 0.2])
        
        # Generate option chain
        options = []
        strikes = [spot + d for d in strike_deltas]
        for k in strikes:
            for opt_type in ['CALL', 'PUT']:
                # Realistic option pricing
                intrinsic = max(k - spot, 0) if opt_type == 'PUT' else max(spot - k, 0)
                # Time value scales with moneyness distance and time
                dist_atm = abs(k - spot) / spot
                # Base IV ~ 70% for ATM, increases with distance (skew), decreases with OTM
                base_iv = 0.70 + 0.15 * dist_atm
                # Time value ~ IV * sqrt(T) * spot * f(distance)
                T_years = hours / (365.25 * 24)
                atm_factor = np.exp(-2.0 * dist_atm)  # OTM options have less time value
                time_value = base_iv * np.sqrt(T_years) * spot * atm_factor * 0.4
                time_value *= np.random.uniform(0.7, 1.3)  # market noise
                
                ask = round(max(intrinsic + time_value, 2.0), 2)  # minimum $2 ask
                bid = round(ask * 0.85, 2)
                oi = int(np.random.randint(10, 500))
                
                options.append(OptionSpec(
                    name=f'{int(k)}-{opt_type[0]}',
                    opt_type=opt_type,
                    strike=k,
                    ask=ask,
                    oi=oi,
                ))
        
        # Generate actual outcome (spot at expiry)
        if regime == 'RANGE':
            # Small mean-reverting move
            actual_spot = spot * (1 + np.random.normal(0, 0.008))
        elif regime == 'TREND':
            # Directional drift (random sign) + moderate noise
            drift_sign = np.random.choice([-1, 1])
            actual_spot = spot * (1 + drift_sign * np.random.normal(0.025, 0.015))
        else:  # TURMOIL
            # Large unpredictable move
            actual_spot = spot * (1 + np.random.normal(0, 0.04))
        
        # Floor at reasonable level
        actual_spot = max(actual_spot, spot * 0.7)
        actual_spot = min(actual_spot, spot * 1.3)
        
        scenarios.append({
            'date': f'2026-{(i // 9) + 1:02d}-{(i % 28) + 1:02d}',
            'spot': spot,
            'hours': hours,
            'regime': regime,
            'options': options,
            'actual_spot_at_expiry': float(round(actual_spot, 2)),
        })
    
    return scenarios


# ---------------------------------------------------------------------------
# Backtest Engine
# ---------------------------------------------------------------------------

@dataclass
class TradeResult:
    """Single trade outcome in backtest."""
    date: str
    regime: str
    spot: float
    hours: int
    option_name: str
    opt_type: str
    strike: float
    ask: float
    actual_spot_expiry: float
    # Per-model predictions
    bates_pred_win: bool
    rough_pred_win: bool
    vg_pred_win: bool
    bates_ev: float
    rough_ev: float
    vg_ev: float
    avg_ev: float
    # Actual outcome
    actual_payoff: float
    actual_pnl: float
    actual_win: bool
    # Model was correct?
    bates_correct: bool
    rough_correct: bool
    vg_correct: bool
    consensus_correct: bool


@dataclass
class BacktestSummary:
    """Aggregate backtest statistics."""
    total_scenarios: int = 0
    total_trades: int = 0  # one trade = top pick per scenario
    
    # Overall
    win_rate: float = 0.0
    total_pnl: float = 0.0
    avg_pnl_per_trade: float = 0.0
    total_ev: float = 0.0
    
    # Per-model accuracy: did model correctly predict win/loss?
    model_accuracy: Dict[str, float] = field(default_factory=lambda: {'bates': 0.0, 'rough': 0.0, 'vg': 0.0, 'consensus': 0.0})
    model_wr: Dict[str, float] = field(default_factory=lambda: {'bates': 0.0, 'rough': 0.0, 'vg': 0.0})
    
    # By regime
    by_regime: Dict[str, Dict] = field(default_factory=dict)
    
    # Confusion matrices: pred_win vs actual_win
    confusion: Dict[str, Dict] = field(default_factory=dict)
    
    # Top-pick quality
    top_pick_accuracy: float = 0.0
    top_pick_avg_pnl: float = 0.0


class BacktestEngine:
    """
    Systematic backtest engine for the 3-model option pricing pipeline.
    
    Runs the UnifiedPipeline on each historical scenario, records the top
    recommendation, and evaluates against actual expiry outcomes.
    """
    
    def __init__(self, budget: float = 600.0):
        """
        Args:
            budget: Trade budget per scenario (USD)
        """
        self.budget = budget
        self.results: List[TradeResult] = []
    
    def run(self, historical_data: List[Dict], verbose: bool = True) -> Dict:
        """
        Execute backtest across all historical scenarios.
        
        Args:
            historical_data: List of scenario dicts from generate_historical_scenarios()
            verbose: Print progress
        
        Returns:
            Full backtest report dict
        """
        self.results = []
        total = len(historical_data)
        
        for idx, scenario in enumerate(historical_data):
            if verbose and (idx % 10 == 0 or idx == total - 1):
                print(f"  Backtesting [{idx+1}/{total}] {scenario['date']} "
                      f"spot={scenario['spot']} regime={scenario['regime']}...")
            
            # Create pipeline for this scenario's spot + time
            try:
                pipeline = UnifiedPipeline(
                    spot=scenario['spot'],
                    hours_to_expiry=scenario['hours'],
                    budget=self.budget,
                    seed=42 + idx  # vary seed per scenario to avoid identical MC
                )
            except Exception as e:
                print(f"  ⚠ Failed to init pipeline for {scenario['date']}: {e}")
                continue
            
            # Run analysis (reduced paths for speed)
            try:
                analysis = pipeline.analyze(
                    scenario['options'],
                    n_bates=5000,
                    n_rough=2500,
                    n_vg=2500,
                    use_rl=False,
                    use_signature=False,
                )
            except Exception as e:
                print(f"  ⚠ Pipeline failed for {scenario['date']}: {e}")
                continue
            
            # Record all option results for this scenario
            actual_spot = scenario['actual_spot_at_expiry']
            
            for opt_result in analysis['results']:
                # Compute actual payoff at expiry
                opt_type = opt_result['type']
                strike = opt_result['strike']
                ask = opt_result['ask']
                
                if opt_type == 'PUT':
                    actual_payoff = max(strike - actual_spot, 0)
                else:
                    actual_payoff = max(actual_spot - strike, 0)
                
                actual_pnl = actual_payoff - ask
                actual_win = actual_payoff > ask  # did option expire ITM enough to profit?
                
                # Model predictions (did model say positive EV?)
                bates_pred_win = opt_result['bates_ev'] > 0
                rough_pred_win = opt_result['rough_ev'] > 0
                vg_pred_win = opt_result['vg_ev'] > 0
                
                # Model accuracy for this trade
                bates_correct = bates_pred_win == actual_win
                rough_correct = rough_pred_win == actual_win
                vg_correct = vg_pred_win == actual_win
                consensus_pred = (int(bates_pred_win) + int(rough_pred_win) + int(vg_pred_win)) >= 2
                consensus_correct = consensus_pred == actual_win
                
                self.results.append(TradeResult(
                    date=scenario['date'],
                    regime=scenario['regime'],
                    spot=scenario['spot'],
                    hours=scenario['hours'],
                    option_name=opt_result['name'],
                    opt_type=opt_type,
                    strike=strike,
                    ask=ask,
                    actual_spot_expiry=actual_spot,
                    bates_pred_win=bates_pred_win,
                    rough_pred_win=rough_pred_win,
                    vg_pred_win=vg_pred_win,
                    bates_ev=opt_result['bates_ev'],
                    rough_ev=opt_result['rough_ev'],
                    vg_ev=opt_result['vg_ev'],
                    avg_ev=opt_result['avg_ev'],
                    actual_payoff=actual_payoff,
                    actual_pnl=actual_pnl,
                    actual_win=actual_win,
                    bates_correct=bates_correct,
                    rough_correct=rough_correct,
                    vg_correct=vg_correct,
                    consensus_correct=consensus_correct,
                ))
        
        if verbose:
            print(f"\n  ✓ Backtest complete: {len(self.results)} trades recorded")
        
        return self._build_report()
    
    def _build_report(self) -> Dict:
        """Aggregate results into structured report."""
        if not self.results:
            return {'error': 'No trades recorded'}
        
        summary = BacktestSummary()
        summary.total_scenarios = len(set(r.date for r in self.results))
        summary.total_trades = len(self.results)
        
        # --- Overall metrics ---
        pnls = [r.actual_pnl for r in self.results]
        summary.win_rate = sum(1 for r in self.results if r.actual_win) / len(self.results)
        summary.total_pnl = sum(pnls)
        summary.avg_pnl_per_trade = np.mean(pnls)
        
        # --- Per-model accuracy ---
        for model_key, attr in [('bates', 'bates_correct'), ('rough', 'rough_correct'),
                                 ('vg', 'vg_correct'), ('consensus', 'consensus_correct')]:
            correct = sum(1 for r in self.results if getattr(r, attr))
            summary.model_accuracy[model_key] = correct / len(self.results)
        
        # Per-model win rate (what % of trades did model predict as winning?)
        for model_key, attr in [('bates', 'bates_pred_win'), ('rough', 'rough_pred_win'),
                                 ('vg', 'vg_pred_win')]:
            summary.model_wr[model_key] = sum(1 for r in self.results if getattr(r, attr)) / len(self.results)
        
        # --- By regime ---
        regimes = set(r.regime for r in self.results)
        for regime in sorted(regimes):
            regime_trades = [r for r in self.results if r.regime == regime]
            regime_pnls = [r.actual_pnl for r in regime_trades]
            
            reg_stats = {
                'count': len(regime_trades),
                'win_rate': sum(1 for r in regime_trades if r.actual_win) / len(regime_trades),
                'avg_pnl': float(np.mean(regime_pnls)),
                'total_pnl': float(sum(regime_pnls)),
                'model_accuracy': {},
            }
            
            for model_key, attr in [('bates', 'bates_correct'), ('rough', 'rough_correct'),
                                     ('vg', 'vg_correct'), ('consensus', 'consensus_correct')]:
                reg_stats['model_accuracy'][model_key] = (
                    sum(1 for r in regime_trades if getattr(r, attr)) / len(regime_trades)
                )
            
            summary.by_regime[regime] = reg_stats
        
        # --- Confusion matrices ---
        for model_key, pred_attr in [('bates', 'bates_pred_win'), ('rough', 'rough_pred_win'),
                                      ('vg', 'vg_pred_win'), ('consensus', None)]:
            if model_key == 'consensus':
                tp = sum(1 for r in self.results if r.consensus_correct and r.actual_win)
                fp = sum(1 for r in self.results if not r.consensus_correct and r.actual_win)
                tn = sum(1 for r in self.results if r.consensus_correct and not r.actual_win)
                fn = sum(1 for r in self.results if not r.consensus_correct and not r.actual_win)
            else:
                tp = sum(1 for r in self.results if getattr(r, pred_attr) and r.actual_win)
                fp = sum(1 for r in self.results if getattr(r, pred_attr) and not r.actual_win)
                tn = sum(1 for r in self.results if not getattr(r, pred_attr) and not r.actual_win)
                fn = sum(1 for r in self.results if not getattr(r, pred_attr) and r.actual_win)
            
            denom = tp + fp + tn + fn
            summary.confusion[model_key] = {
                'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
                'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
                'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
                'f1': 0.0,
                'accuracy': (tp + tn) / denom if denom > 0 else 0,
            }
            prec = summary.confusion[model_key]['precision']
            rec = summary.confusion[model_key]['recall']
            summary.confusion[model_key]['f1'] = (
                2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            )
        
        # --- Top-pick analysis ---
        # For each scenario, find the top-ranked option by avg_ev
        scenario_top_picks = []
        dates = sorted(set(r.date for r in self.results))
        for date in dates:
            day_trades = [r for r in self.results if r.date == date]
            if day_trades:
                # Top pick by avg_ev (matching pipeline rank)
                top = max(day_trades, key=lambda r: r.avg_ev)
                scenario_top_picks.append(top)
        
        if scenario_top_picks:
            summary.top_pick_accuracy = sum(1 for t in scenario_top_picks if t.actual_win) / len(scenario_top_picks)
            summary.top_pick_avg_pnl = float(np.mean([t.actual_pnl for t in scenario_top_picks]))
        
        # --- EV calibration ---
        # Compare predicted EV vs actual PnL for calibration
        ev_bias_bates = float(np.mean([r.bates_ev - r.actual_pnl for r in self.results]))
        ev_bias_rough = float(np.mean([r.rough_ev - r.actual_pnl for r in self.results]))
        ev_bias_vg = float(np.mean([r.vg_ev - r.actual_pnl for r in self.results]))
        
        # --- Detailed results ---
        details = []
        for r in self.results:
            details.append({
                'date': r.date,
                'regime': r.regime,
                'spot': r.spot,
                'hours': r.hours,
                'option': r.option_name,
                'type': r.opt_type,
                'strike': r.strike,
                'ask': r.ask,
                'actual_spot_expiry': r.actual_spot_expiry,
                'actual_payoff': round(r.actual_payoff, 2),
                'actual_pnl': round(r.actual_pnl, 2),
                'actual_win': r.actual_win,
                'bates': {'pred_win': r.bates_pred_win, 'ev': round(r.bates_ev, 3), 'correct': r.bates_correct},
                'rough': {'pred_win': r.rough_pred_win, 'ev': round(r.rough_ev, 3), 'correct': r.rough_correct},
                'vg': {'pred_win': r.vg_pred_win, 'ev': round(r.vg_ev, 3), 'correct': r.vg_correct},
                'consensus_correct': r.consensus_correct,
            })
        
        return {
            'summary': {
                'total_scenarios': summary.total_scenarios,
                'total_trades': summary.total_trades,
                'win_rate': round(summary.win_rate, 4),
                'total_pnl': round(summary.total_pnl, 2),
                'avg_pnl_per_trade': round(summary.avg_pnl_per_trade, 2),
                'top_pick_accuracy': round(summary.top_pick_accuracy, 4),
                'top_pick_avg_pnl': round(summary.top_pick_avg_pnl, 2),
            },
            'by_model': {
                'accuracy': {k: round(v, 4) for k, v in summary.model_accuracy.items()},
                'win_rate_predicted': {k: round(v, 4) for k, v in summary.model_wr.items()},
                'confusion': {
                    k: {sk: round(sv, 4) if isinstance(sv, float) else sv
                        for sk, sv in v.items()}
                    for k, v in summary.confusion.items()
                },
                'ev_bias': {
                    'bates': round(ev_bias_bates, 3),
                    'rough': round(ev_bias_rough, 3),
                    'vg': round(ev_bias_vg, 3),
                },
            },
            'by_regime': {
                regime: {
                    'count': s['count'],
                    'win_rate': round(s['win_rate'], 4),
                    'avg_pnl': round(s['avg_pnl'], 2),
                    'total_pnl': round(s['total_pnl'], 2),
                    'model_accuracy': {k: round(v, 4) for k, v in s['model_accuracy'].items()},
                }
                for regime, s in summary.by_regime.items()
            },
            'details': details,
        }
    
    def compare_models(self, results: Dict) -> Dict:
        """
        Compare model predictions to identify which model performs best
        under different conditions.
        
        Returns comparison matrix.
        """
        if not results.get('details'):
            return {'error': 'No detailed results available'}
        
        by_model = results.get('by_model', {})
        by_regime = results.get('by_regime', {})
        
        # Rank models by overall accuracy
        acc = by_model.get('accuracy', {})
        model_rank = sorted(acc.items(), key=lambda x: x[1], reverse=True)
        
        # Find regime where each model shines
        model_best_regime = {}
        for model in ['bates', 'rough', 'vg', 'consensus']:
            best_regime = None
            best_acc = 0
            for regime, stats in by_regime.items():
                ma = stats.get('model_accuracy', {}).get(model, 0)
                if ma > best_acc:
                    best_acc = ma
                    best_regime = regime
            model_best_regime[model] = {'regime': best_regime, 'accuracy': round(best_acc, 4)}
        
        # EV calibration quality (closer to 0 = better calibrated)
        ev_bias = by_model.get('ev_bias', {})
        calibration = {}
        for model, bias in ev_bias.items():
            calibration[model] = {
                'bias': round(bias, 3),
                'abs_bias': round(abs(bias), 3),
                'rating': 'excellent' if abs(bias) < 1 else ('good' if abs(bias) < 3 else ('fair' if abs(bias) < 5 else 'poor')),
            }
        
        return {
            'model_ranking': model_rank,
            'model_best_regime': model_best_regime,
            'ev_calibration': calibration,
            'overall_best_model': model_rank[0][0] if model_rank else None,
        }
    
    def analyze_errors(self, results: Dict) -> Dict:
        """
        Analyze conditions where models make the most errors.
        """
        details = results.get('details', [])
        if not details:
            return {'error': 'No detailed results'}
        
        error_analysis = {
            'by_regime': {},
            'by_moneyness': {'deep_otm': {'count': 0, 'errors': 0},  # |K-S|/S > 0.05
                             'otm': {'count': 0, 'errors': 0},        # 0.02 - 0.05
                             'atm': {'count': 0, 'errors': 0},        # < 0.02
                             'itm': {'count': 0, 'errors': 0}},       # K < S for CALL or K > S for PUT
            'by_type': {'CALL': {'count': 0, 'errors': 0}, 'PUT': {'count': 0, 'errors': 0}},
            'by_hours': {'short': {'count': 0, 'errors': 0},     # < 12h
                         'medium': {'count': 0, 'errors': 0},    # 12-48h
                         'long': {'count': 0, 'errors': 0}},     # > 48h
        }
        
        for d in details:
            # Regime errors
            regime = d['regime']
            if regime not in error_analysis['by_regime']:
                error_analysis['by_regime'][regime] = {'count': 0, 'errors': 0}
            error_analysis['by_regime'][regime]['count'] += 1
            if not d['consensus_correct']:
                error_analysis['by_regime'][regime]['errors'] += 1
            
            # Moneyness errors
            dist = abs(d['strike'] - d['spot']) / d['spot']
            if dist > 0.05:
                bucket = 'deep_otm'
            elif dist > 0.02:
                bucket = 'otm'
            elif dist >= 0:
                bucket = 'atm'
            error_analysis['by_moneyness'][bucket]['count'] += 1
            if not d['consensus_correct']:
                error_analysis['by_moneyness'][bucket]['errors'] += 1
            
            # Option type errors
            error_analysis['by_type'][d['type']]['count'] += 1
            if not d['consensus_correct']:
                error_analysis['by_type'][d['type']]['errors'] += 1
            
            # Time horizon errors
            if d['hours'] < 12:
                bucket = 'short'
            elif d['hours'] <= 48:
                bucket = 'medium'
            else:
                bucket = 'long'
            error_analysis['by_hours'][bucket]['count'] += 1
            if not d['consensus_correct']:
                error_analysis['by_hours'][bucket]['errors'] += 1
        
        # Compute error rates
        for category in error_analysis:
            for bucket in error_analysis[category]:
                c = error_analysis[category][bucket]
                c['error_rate'] = round(c['errors'] / c['count'], 4) if c['count'] > 0 else 0.0
        
        # Find worst-case conditions
        worst_conditions = []
        for category, buckets in error_analysis.items():
            for bucket_name, stats in buckets.items():
                if stats['count'] >= 3:
                    worst_conditions.append({
                        'category': category,
                        'bucket': bucket_name,
                        'error_rate': stats['error_rate'],
                        'count': stats['count'],
                    })
        worst_conditions.sort(key=lambda x: x['error_rate'], reverse=True)
        
        return {
            'error_distribution': error_analysis,
            'worst_conditions': worst_conditions[:5],
        }
    
    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    
    def print_report(self, results: Dict):
        """Pretty-print the backtest report."""
        s = results['summary']
        bm = results['by_model']
        br = results['by_regime']
        
        print("\n" + "=" * 70)
        print("  BACKTEST REPORT — 3-Model Pipeline")
        print("=" * 70)
        
        print(f"\n  📊 SUMMARY")
        print(f"  {'─' * 40}")
        print(f"  Scenarios:        {s['total_scenarios']:>5d}")
        print(f"  Total trades:     {s['total_trades']:>5d}")
        print(f"  Win rate:         {s['win_rate']:>6.1%}")
        print(f"  Total PnL:       ${s['total_pnl']:>+8,.2f}")
        print(f"  Avg PnL/trade:   ${s['avg_pnl_per_trade']:>+8.2f}")
        print(f"  Top-pick acc:     {s['top_pick_accuracy']:>6.1%}")
        print(f"  Top-pick avg PnL: ${s['top_pick_avg_pnl']:>+8.2f}")
        
        print(f"\n  🤖 MODEL ACCURACY")
        print(f"  {'─' * 40}")
        print(f"  {'Model':<12s} {'Accuracy':>10s} {'Pred WR':>9s}")
        for model in ['bates', 'rough', 'vg', 'consensus']:
            acc = bm['accuracy'].get(model, 0)
            wr = bm['win_rate_predicted'].get(model, 0)
            print(f"  {model:<12s} {acc:>9.1%} {wr:>8.1%}")
        
        print(f"\n  📐 EV CALIBRATION (bias = predicted EV - actual PnL)")
        print(f"  {'─' * 40}")
        evb = bm.get('ev_bias', {})
        for model, bias in evb.items():
            sign = '+' if bias >= 0 else ''
            print(f"  {model:<12s} {sign}{bias:>8.3f}")
        
        print(f"\n  🎯 CONFUSION MATRICES (Precision / Recall / F1)")
        print(f"  {'─' * 40}")
        conf = bm.get('confusion', {})
        for model in ['bates', 'rough', 'vg', 'consensus']:
            cm = conf.get(model, {})
            print(f"  {model:<12s} P={cm.get('precision',0):.2f} R={cm.get('recall',0):.2f} "
                  f"F1={cm.get('f1',0):.2f} Acc={cm.get('accuracy',0):.2f}")
        
        print(f"\n  📈 BY MARKET REGIME")
        print(f"  {'─' * 40}")
        for regime in ['RANGE', 'TREND', 'TURMOIL']:
            rs = br.get(regime)
            if rs:
                print(f"\n  {regime} ({rs['count']} trades)")
                print(f"    Win rate: {rs['win_rate']:.1%}  Avg PnL: ${rs['avg_pnl']:+.2f}")
                ma = rs.get('model_accuracy', {})
                print(f"    Accuracy — Bates: {ma.get('bates',0):.1%}  "
                      f"Rough: {ma.get('rough',0):.1%}  VG: {ma.get('vg',0):.1%}  "
                      f"Consensus: {ma.get('consensus',0):.1%}")
        
        # Model comparison
        comparison = self.compare_models(results)
        ranking = comparison.get('model_ranking', [])
        print(f"\n  🏆 MODEL RANKING")
        print(f"  {'─' * 40}")
        for rank, (model, acc) in enumerate(ranking, 1):
            best = comparison.get('model_best_regime', {}).get(model, {})
            print(f"  {rank}. {model:<12s} Acc={acc:.1%}  "
                  f"Best in: {best.get('regime', 'N/A')} ({best.get('accuracy',0):.1%})")
        
        # Error analysis
        errors = self.analyze_errors(results)
        worst = errors.get('worst_conditions', [])
        if worst:
            print(f"\n  ⚠️  WORST-CASE CONDITIONS (highest error rate)")
            print(f"  {'─' * 40}")
            for wc in worst[:3]:
                print(f"  {wc['category']}/{wc['bucket']}: "
                      f"{wc['error_rate']:.1%} error rate ({wc['count']} samples)")
        
        print("\n" + "=" * 70 + "\n")
    
    def to_json(self, results: Dict, path: str):
        """Export results to JSON."""
        with open(path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  ✓ Results saved to {path}")


# ---------------------------------------------------------------------------
# Quick-run entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '/Users/darrenfan/Desktop/期权')
    
    from models.unified_pipeline import UnifiedPipeline
    from models.backtest_framework import BacktestEngine, generate_historical_scenarios
    
    print("=" * 70)
    print("  OPTIONS BACKTEST — 3-Model Pipeline Validation")
    print("=" * 70)
    
    # Generate scenarios
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    print(f"\n  Generating {n} historical scenarios...")
    scenarios = generate_historical_scenarios(n)
    
    regime_counts = defaultdict(int)
    for sc in scenarios:
        regime_counts[sc['regime']] += 1
    print(f"  Scenarios: {dict(regime_counts)}")
    
    # Run backtest
    engine = BacktestEngine(budget=600.0)
    results = engine.run(scenarios, verbose=True)
    
    # Print report
    engine.print_report(results)
    
    # Save JSON
    engine.to_json(results, '/Users/darrenfan/Desktop/期权/.cluster/eth-options-live/backtest_results.json')
    
    print("  ✓ Done.")
