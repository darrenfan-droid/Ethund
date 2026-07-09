"""
Market Signals Module
=====================
OI momentum + funding rate signals for trade direction bias.

Open Interest signals:
  - OI surge = potential breakout/trend
  - OI decline = position unwinding/range
  - Put/Call OI ratio = sentiment

Funding Rate signals:
  - Extreme positive = overcrowded longs (bearish contrarian)
  - Extreme negative = overcrowded shorts (bullish contrarian)
  - Funding rate change = shift in positioning

Combined: OI momentum + funding rate → directional bias score
"""

import numpy as np
from typing import Dict, Optional, Tuple


class MarketSignals:
    
    def __init__(self, lookback_hours: int = 24):
        self.lookback = lookback_hours
        self.oi_history: Dict[str, list] = {}
        self.funding_history: list = []
        
    def update_oi(self, option_name: str, current_oi: float, timestamp: float):
        """Record OI data point for an option."""
        if option_name not in self.oi_history:
            self.oi_history[option_name] = []
        self.oi_history[option_name].append((timestamp, current_oi))
        
        # Trim old data
        cutoff = timestamp - self.lookback * 3600
        self.oi_history[option_name] = [
            (t, o) for t, o in self.oi_history[option_name] if t > cutoff
        ]
    
    def update_funding(self, funding_rate: float, timestamp: float):
        """Record funding rate data point."""
        self.funding_history.append((timestamp, funding_rate))
        cutoff = timestamp - self.lookback * 3600
        self.funding_history = [(t, f) for t, f in self.funding_history if t > cutoff]
    
    def oi_momentum(self, option_name: str) -> dict:
        """Calculate OI momentum signal for a specific option."""
        if option_name not in self.oi_history or len(self.oi_history[option_name]) < 2:
            return {'oi_change_pct': 0, 'oi_trend': 'NEUTRAL', 'signal_score': 0}
        
        oi_data = self.oi_history[option_name]
        oi_first = oi_data[0][1]
        oi_last = oi_data[-1][1]
        
        if oi_first <= 0:
            return {'oi_change_pct': 0, 'oi_trend': 'NEUTRAL', 'signal_score': 0}
        
        change_pct = (oi_last - oi_first) / oi_first * 100
        
        # Trend classification
        if change_pct > 20:
            trend = 'SURGING'
            score = 2
        elif change_pct > 10:
            trend = 'RISING'
            score = 1
        elif change_pct < -20:
            trend = 'PLUMMETING'
            score = -2
        elif change_pct < -10:
            trend = 'DECLINING'
            score = -1
        else:
            trend = 'NEUTRAL'
            score = 0
        
        return {
            'oi_change_pct': round(change_pct, 1),
            'oi_trend': trend,
            'oi_signal_score': score,
            'oi_current': oi_last,
            'oi_initial': oi_first,
        }
    
    def funding_signal(self) -> dict:
        """Calculate funding rate signal."""
        if len(self.funding_history) < 2:
            return {'funding_rate': 0, 'funding_signal': 'NEUTRAL', 'signal_score': 0}
        
        current = self.funding_history[-1][1]
        
        # Annualize funding rate (typical 8h funding)
        annualized = current * 3 * 365 * 100  # percentage
        
        # Signal
        if annualized > 30:
            signal = 'EXTREME_LONG'
            score = -2  # Contrarian bearish
        elif annualized > 15:
            signal = 'LONG_BIAS'
            score = -1
        elif annualized < -15:
            signal = 'SHORT_BIAS'  
            score = 1   # Contrarian bullish
        elif annualized < -30:
            signal = 'EXTREME_SHORT'
            score = 2
        else:
            signal = 'NEUTRAL'
            score = 0
        
        # Also check rate of change
        if len(self.funding_history) >= 6:
            old_rate = self.funding_history[-min(6, len(self.funding_history))][1]
            rate_change = (current - old_rate) * 3 * 365 * 100
            if abs(rate_change) > 10:
                if signal == 'NEUTRAL':
                    score = 1 if rate_change > 0 else -1
        
        return {
            'funding_rate': round(current * 100, 4),  # percentage
            'funding_annualized': round(annualized, 1),
            'funding_signal': signal,
            'funding_score': score,
        }
    
    def oi_put_call_ratio(self, put_name: str = '1750-P', call_name: str = '1850-C') -> dict:
        """Calculate Put/Call OI ratio."""
        put_oi = self.oi_history.get(put_name, [(0, 0)])[-1][1] if self.oi_history.get(put_name) else 0
        call_oi = self.oi_history.get(call_name, [(0, 0)])[-1][1] if self.oi_history.get(call_name) else 0
        
        if call_oi <= 0:
            return {'ratio': 0, 'signal': 'NEUTRAL', 'score': 0}
        
        ratio = put_oi / call_oi
        
        if ratio > 2.0:
            signal = 'BEARISH_SENTIMENT'
            score = -1
        elif ratio > 1.5:
            signal = 'SLIGHT_BEARISH'
            score = -1
        elif ratio < 0.5:
            signal = 'BULLISH_SENTIMENT'
            score = 1
        else:
            signal = 'NEUTRAL'
            score = 0
        
        return {
            'put_call_ratio': round(ratio, 2),
            'put_oi': put_oi,
            'call_oi': call_oi,
            'signal': signal,
            'score': score,
        }
    
    def composite_signal(self, option_name: str, 
                        put_name: str = '1750-P', 
                        call_name: str = '1850-C') -> dict:
        """
        Composite trading signal combining OI + funding + put/call ratio.
        
        Returns score (-10 to +10):
          Negative = bearish bias (favor PUTs)
          Zero = neutral (take best EV options regardless)
          Positive = bullish bias (favor CALLs)
        """
        oi = self.oi_momentum(option_name)
        fund = self.funding_signal()
        pc = self.oi_put_call_ratio(put_name, call_name)
        
        total_score = (oi['oi_signal_score'] * 1.0 + 
                      fund.get('funding_score', fund.get('score', 0)) * 2.0 +  # Funding is stronger signal
                      pc.get('score', 0) * 1.0)
        
        # Normalize to -10 to +10
        total_score = np.clip(total_score, -10, 10)
        
        # Direction recommendation
        if total_score > 3:
            direction = 'BULLISH (prefer CALLs)'
        elif total_score > 1:
            direction = 'SLIGHT_BULLISH'
        elif total_score < -3:
            direction = 'BEARISH (prefer PUTs)'
        elif total_score < -1:
            direction = 'SLIGHT_BEARISH'
        else:
            direction = 'NEUTRAL (all options fair)'
        
        return {
            'total_score': round(total_score, 1),
            'direction': direction,
            'components': {
                'oi_momentum': oi,
                'funding': fund,
                'put_call_ratio': pc,
            }
        }
