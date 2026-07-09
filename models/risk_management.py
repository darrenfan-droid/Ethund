"""
Risk Management Module
======================
Kelly Criterion dynamic position sizing + CVaR tail risk analysis.

Kelly: f* = (p*b - q) / b  where p=win prob, q=1-p, b=avg_win/avg_loss
CVaR: Expected loss in worst α% of outcomes.
"""

import numpy as np
from typing import Tuple, Dict


def kelly_fraction(win_prob: float, avg_win: float, avg_loss: float, 
                   fractional: float = 0.5) -> dict:
    """
    Calculate optimal Kelly bet size.
    
    Args:
        win_prob: Probability of winning (0-1)
        avg_win: Average profit when winning
        avg_loss: Average loss when losing (positive number)
        fractional: Fraction of full Kelly to use (0.5 = half-Kelly, safer)
    
    Returns:
        Dict with f_star, bet_amount, expected_growth
    """
    q = 1 - win_prob
    b = avg_win / avg_loss if avg_loss > 0 else 100
    
    # Full Kelly
    f_star = max(0, (win_prob * b - q) / b) if b > 0 else 0
    
    # Fractional Kelly (safer, reduces variance)
    f_frac = f_star * fractional
    
    # Expected log growth per bet
    if f_star > 0:
        expected_growth = win_prob * np.log(1 + b * f_frac) + q * np.log(1 - f_frac)
    else:
        expected_growth = 0
    
    # Max bet (don't bet more than 100% of edge)
    # Edge = win_prob * b - q
    edge = win_prob * b - q
    
    return {
        'edge': round(edge, 4),
        'full_kelly': round(f_star, 4),
        'fractional_kelly': round(f_frac, 4),
        'recommendation': 'BET' if f_frac > 0.01 else ('SMALL' if f_frac > 0.001 else 'SKIP'),
        'expected_growth': round(expected_growth, 6),
    }


def kelly_position_size(pnls: np.ndarray, bankroll: float = 600.0,
                        fractional: float = 0.5) -> dict:
    """
    Calculate Kelly position size from empirical PnL distribution.
    
    Args:
        pnls: Array of per-contract PnL outcomes
        bankroll: Total available capital
        fractional: Fraction of Kelly to use
    
    Returns:
        Dict with recommended contracts, bet size, etc.
    """
    win_prob = np.mean(pnls > 0)
    wins = pnls[pnls > 0]
    losses = np.abs(pnls[pnls <= 0])
    
    avg_win = np.mean(wins) if len(wins) > 0 else 0
    avg_loss = np.mean(losses) if len(losses) > 0 else 1
    
    kf = kelly_fraction(win_prob, avg_win, avg_loss, fractional)
    
    # Apply to bankroll
    bet_fraction = kf['fractional_kelly']
    single_cost = avg_loss if avg_loss > 0 else 1
    
    if bet_fraction > 0 and single_cost > 0:
        max_contracts = int(bankroll * bet_fraction / single_cost)
        # Cap at bankroll
        max_contracts = min(max_contracts, int(bankroll / single_cost))
    else:
        max_contracts = 0
    
    return {
        **kf,
        'bankroll': bankroll,
        'per_contract_cost': round(float(avg_loss), 2),
        'recommended_contracts': max_contracts,
        'recommended_bet': round(max_contracts * single_cost, 2),
        'bankroll_used_pct': round(max_contracts * single_cost / bankroll * 100, 1),
    }


def cvar_analysis(pnls: np.ndarray, alpha: float = 0.05) -> dict:
    """
    Conditional Value at Risk analysis.
    
    CVaR_α = E[Loss | Loss > VaR_α]
    
    Args:
        pnls: Array of PnL outcomes
        alpha: Tail probability (0.05 = 5% worst outcomes)
    """
    var = np.percentile(pnls, alpha * 100)
    tail = pnls[pnls <= var]
    cvar = np.mean(tail)
    
    # Maximum drawdown-like metric
    max_loss = pnls.min()
    
    # Risk-adjusted return
    mean_pnl = np.mean(pnls)
    sharpe_like = mean_pnl / np.std(pnls) if np.std(pnls) > 0 else 0
    
    # Sortino-like: only penalize downside
    downside = pnls[pnls < 0]
    downside_std = np.std(downside) if len(downside) > 0 else 1
    sortino_like = mean_pnl / downside_std if downside_std > 0 else 0
    
    # Calmar-like: return / max drawdown
    # For PnL, "drawdown" is cumulative loss
    calmar = mean_pnl / abs(max_loss) if max_loss < 0 else mean_pnl
    
    return {
        'var_alpha': alpha,
        'VaR': round(float(var), 2),
        'CVaR': round(float(cvar), 2),
        'CVaR_worse_than_VaR': round(float(cvar - var), 2),
        'max_loss': round(float(max_loss), 2),
        'mean_pnl': round(float(mean_pnl), 2),
        'std_pnl': round(float(np.std(pnls)), 2),
        'sharpe_like': round(float(sharpe_like), 2),
        'sortino_like': round(float(sortino_like), 2),
        'mean_cvar_ratio': round(abs(mean_pnl / cvar), 2) if cvar != 0 else 999,
        'risk_rating': _risk_rating(mean_pnl, cvar, np.mean(pnls > 0)),
    }


def _risk_rating(mean_pnl: float, cvar: float, win_rate: float) -> str:
    """Classify trade risk level."""
    if mean_pnl <= 0:
        return '🔴 AVOID'
    
    reward_risk = abs(mean_pnl / cvar) if cvar != 0 else 999
    
    if win_rate > 0.5 and reward_risk > 2:
        return '🟢 LOW RISK'
    elif win_rate > 0.3 and reward_risk > 1:
        return '🟡 MEDIUM'
    elif reward_risk > 0.5:
        return '🟠 HIGH RISK'
    else:
        return '🔴 AVOID'


def full_risk_report(pnls: np.ndarray, entry_cost: float, bankroll: float = 600.0) -> dict:
    """Complete risk analysis combining Kelly + CVaR."""
    kelly = kelly_position_size(pnls, bankroll)
    cvar = cvar_analysis(pnls)
    
    # Adjust recommended contracts based on both Kelly AND CVaR
    kelly_cts = kelly['recommended_contracts']
    cvar_risk = cvar['risk_rating']
    
    if cvar_risk == '🔴 AVOID':
        adjusted_cts = 0
    elif cvar_risk == '🟠 HIGH RISK':
        adjusted_cts = max(1, kelly_cts // 4)
    elif cvar_risk == '🟡 MEDIUM':
        adjusted_cts = max(1, kelly_cts // 2)
    else:
        adjusted_cts = kelly_cts
    
    return {
        'kelly': kelly,
        'cvar': cvar,
        'final_contracts': adjusted_cts,
        'final_bet': round(adjusted_cts * entry_cost, 2),
        'bankroll_used': round(adjusted_cts * entry_cost / bankroll * 100, 1),
        'risk_rating': cvar_risk,
    }


def compare_risk_across_trades(trades: list) -> np.ndarray:
    """
    Compare risk metrics across multiple trade candidates.
    
    Args:
        trades: List of dicts with 'name', 'pnls' keys
    
    Returns:
        Sorted array of trade risk scores
    """
    scores = []
    for t in trades:
        pnls = t['pnls']
        cvar_val = abs(np.mean(pnls[pnls <= np.percentile(pnls, 5)]))
        mean_val = np.mean(pnls)
        wr = np.mean(pnls > 0)
        # Composite score: higher = better
        score = mean_val / (cvar_val + 0.01) * (0.3 + 0.7 * wr)
        scores.append({'name': t['name'], 'score': score, 'mean': mean_val, 'cvar': cvar_val, 'wr': wr})
    
    scores.sort(key=lambda x: x['score'], reverse=True)
    return scores
