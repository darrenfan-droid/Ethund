"""
SMC (Smart Money Concepts) 技术分析引擎
检测机构订单流痕迹 — Order Block, FVG, Liquidity Sweep, Breaker, ChoCH, OI背离
"""
import pandas as pd
import numpy as np

class SMCEngine:
    def __init__(self, df):
        """df: OHLCV + cvd + delta columns"""
        self.df = df.copy()
        self.df['swing_high'] = self._find_swings('high')
        self.df['swing_low'] = self._find_swings('low')

    def _find_swings(self, col, window=5):
        """检测波峰/波谷"""
        roll = self.df[col].rolling(window=window*2+1, center=True)
        if 'high' in col:
            return (self.df[col] == roll.max()).astype(int)
        return (self.df[col] == roll.min()).astype(int)

    def detect_order_blocks(self, lookback=20):
        """
        Order Block: 趋势反转前的最后一个反向K线
        牛OB = 下跌最后一根阴线; 熊OB = 上涨最后一根阳线
        """
        df = self.df
        bull_obs, bear_obs = [], []
        for i in range(lookback, len(df)-1):
            # Bullish OB: was downtrend, now reversed up
            if df['swing_low'].iloc[i] and df['close'].iloc[i] > df['close'].iloc[i-1]:
                ob_candle = df.iloc[i-1]
                if ob_candle['close'] < ob_candle['open']:  # bearish candle
                    bull_obs.append({'idx': i-1, 'high': ob_candle['high'], 
                                     'low': ob_candle['low'], 'prob': 0.7})
            # Bearish OB: was uptrend, now reversed down
            if df['swing_high'].iloc[i] and df['close'].iloc[i] < df['close'].iloc[i-1]:
                ob_candle = df.iloc[i-1]
                if ob_candle['close'] > ob_candle['open']:
                    bear_obs.append({'idx': i-1, 'high': ob_candle['high'],
                                     'low': ob_candle['low'], 'prob': 0.7})
        return {'bullish': bull_obs[-10:], 'bearish': bear_obs[-10:]}

    def detect_fvg(self, threshold=0.001):
        """
        Fair Value Gap: 三K线中第一根和第三根不重叠区域
        价格倾向于回补FVG
        """
        df = self.df
        fvgs = []
        for i in range(2, len(df)):
            c1, c3 = df.iloc[i-2], df.iloc[i]
            # Bullish FVG: 急涨留下的缺口
            if c3['low'] > c1['high'] * (1 + threshold):
                fvgs.append({'type': 'bullish', 'idx': i, 'gap_low': c1['high'],
                             'gap_high': c3['low'], 'prob': 0.65})
            # Bearish FVG: 急跌留下的缺口
            if c3['high'] < c1['low'] * (1 - threshold):
                fvgs.append({'type': 'bearish', 'idx': i, 'gap_high': c1['low'],
                             'gap_low': c3['high'], 'prob': 0.65})
        return fvgs[-10:]

    def detect_liquidity_sweep(self, lookback=50):
        """Liquidity Sweep: 突破前高/低后迅速反转——猎杀止损"""
        df = self.df
        sweeps = []
        for i in range(lookback, len(df)-3):
            # Sweep of highs
            prev_high = df['high'].iloc[i-lookback:i].max()
            if df['high'].iloc[i] > prev_high * 1.001:
                if df['close'].iloc[i+1] < df['open'].iloc[i+1] and df['close'].iloc[i+2] < df['close'].iloc[i+1]:
                    sweeps.append({'type': 'high_sweep', 'idx': i, 'level': prev_high, 'prob': 0.75})
            # Sweep of lows
            prev_low = df['low'].iloc[i-lookback:i].min()
            if df['low'].iloc[i] < prev_low * 0.999:
                if df['close'].iloc[i+1] > df['open'].iloc[i+1] and df['close'].iloc[i+2] > df['close'].iloc[i+1]:
                    sweeps.append({'type': 'low_sweep', 'idx': i, 'level': prev_low, 'prob': 0.75})
        return sweeps[-8:]

    def detect_breaker(self):
        """Breaker Block: 失败的OB→反转成支撑/阻力"""
        obs = self.detect_order_blocks()
        breakers = []
        df = self.df
        for ob in obs['bullish'][-5:]:
            # If price broke below bullish OB, it becomes resistance
            recent_low = df['low'].iloc[ob['idx']:].min()
            if recent_low < ob['low']:
                breakers.append({'type': 'bearish_breaker', 'level': ob['low'], 'prob': 0.6})
        for ob in obs['bearish'][-5:]:
            recent_high = df['high'].iloc[ob['idx']:].max()
            if recent_high > ob['high']:
                breakers.append({'type': 'bullish_breaker', 'level': ob['high'], 'prob': 0.6})
        return breakers

    def detect_choch(self):
        """Change of Character: 趋势结构破坏"""
        df = self.df
        swings_h = df[df['swing_high'] == 1]['high'].values
        swings_l = df[df['swing_low'] == 1]['low'].values
        signals = []
        if len(swings_h) >= 2 and len(swings_l) >= 2:
            # Bullish ChoCh: higher high + higher low
            if swings_h[-1] > swings_h[-2] and swings_l[-1] > swings_l[-2]:
                signals.append({'type': 'bullish_choch', 'prob': 0.8})
            # Bearish ChoCh: lower high + lower low
            elif swings_h[-1] < swings_h[-2] and swings_l[-1] < swings_l[-2]:
                signals.append({'type': 'bearish_choch', 'prob': 0.8})
        return signals

    def detect_oi_divergence(self, oi_col='cvd', window=20):
        """价格vs OI背离"""
        df = self.df
        if oi_col not in df.columns: return []
        price_change = df['close'].pct_change(window).iloc[-1]
        oi_change = df[oi_col].diff(window).iloc[-1] / max(abs(df[oi_col].iloc[-window-1]), 1)
        signals = []
        if price_change > 0.02 and oi_change < -0.05:
            signals.append({'type': 'bullish_divergence', 'prob': 0.55,
                           'detail': f'Price up {price_change*100:.1f}%, OI down {oi_change*100:.1f}%'})
        elif price_change < -0.02 and oi_change > 0.05:
            signals.append({'type': 'bearish_divergence', 'prob': 0.55,
                           'detail': f'Price down {price_change*100:.1f}%, OI up {oi_change*100:.1f}%'})
        return signals

    def analyze(self):
        """综合SMC分析 → 方向判断"""
        ob = self.detect_order_blocks()
        fvg = self.detect_fvg()
        sweep = self.detect_liquidity_sweep()
        breaker = self.detect_breaker()
        choch = self.detect_choch()
        oi_div = self.detect_oi_divergence()

        # 加权评分
        bull_score = 0
        bull_score += len(ob['bullish']) * 0.2
        bull_score += len([f for f in fvg if f['type'] == 'bullish']) * 0.15
        bull_score += len([s for s in sweep if s['type'] == 'low_sweep']) * 0.25
        bull_score += len([b for b in breaker if b['type'] == 'bullish_breaker']) * 0.2
        bull_score += len([c for c in choch if c['type'] == 'bullish_choch']) * 0.3
        bull_score += len([d for d in oi_div if d['type'] == 'bullish_divergence']) * 0.15

        bear_score = 0
        bear_score += len(ob['bearish']) * 0.2
        bear_score += len([f for f in fvg if f['type'] == 'bearish']) * 0.15
        bear_score += len([s for s in sweep if s['type'] == 'high_sweep']) * 0.25
        bear_score += len([b for b in breaker if b['type'] == 'bearish_breaker']) * 0.2
        bear_score += len([c for c in choch if c['type'] == 'bearish_choch']) * 0.3
        bear_score += len([d for d in oi_div if d['type'] == 'bearish_divergence']) * 0.15

        if bull_score > bear_score * 1.5: direction = 'BULLISH'
        elif bear_score > bull_score * 1.5: direction = 'BEARISH'
        else: direction = 'NEUTRAL'

        return {
            'direction': direction,
            'bull_score': round(bull_score, 2),
            'bear_score': round(bear_score, 2),
            'confidence': round(abs(bull_score - bear_score) / max(bull_score + bear_score, 0.01), 2),
            'key_levels': {
                'resistance': self._extract_levels(ob['bearish'], 'high'),
                'support': self._extract_levels(ob['bullish'], 'low'),
            },
            'signals': {
                'order_blocks': {'bullish': len(ob['bullish']), 'bearish': len(ob['bearish'])},
                'fvg': fvg,
                'liquidity_sweeps': sweep,
                'breakers': breaker,
                'choch': choch,
                'oi_divergence': oi_div,
            }
        }

    def _extract_levels(self, obs, key):
        return sorted(set(round(o[key]) for o in obs[-5:]), reverse=True)
