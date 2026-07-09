"""
Strategy Router — Market State → Strategy Decision Engine
===========================================================
Given market conditions, automatically select the optimal options strategy.

Workflow:
  assess_market() → recommend() → optimize_parameters()
       ↓                ↓                ↓
  市场画像          决策矩阵          Greeks+盈亏平衡

Integrated with:
  - UnifiedPipeline.analyze() → four-model pricing
  - RiskRuleEngine → structural risk checks
  - MarketRegimeHMM → regime detection
  - MarketSignals → OI/funding signals
"""

import math
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from copy import deepcopy


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class MarketProfile:
    """Complete market state assessment."""
    volatility_regime: str  # 'LOW' | 'NORMAL' | 'HIGH' | 'EXTREME'
    direction: str          # 'BULLISH' | 'BEARISH' | 'NEUTRAL'
    trend_strength: float   # 0-100
    gamma_opportunity: float  # 0-100, Gamma策略适配度
    theta_risk: float         # 0-100, Theta风险等级
    regime: str             # 'RANGE' | 'TREND' | 'TURMOIL'
    spot: float
    iv_rank: float
    rsi: float
    boll_position: str      # 'above_upper' | 'middle' | 'below_lower'
    funding_rate: float
    # Derived flags
    is_extreme_vol: bool = False
    is_turmoil: bool = False
    is_low_vol_opportunity: bool = False
    is_directional: bool = False
    trade_confidence: float = 0.5  # 0-1, overall confidence in market read

    def summary(self) -> str:
        return (
            f"Market: {self.volatility_regime} vol | {self.direction} | "
            f"{self.regime} | IV_rank={self.iv_rank:.0f} | RSI={self.rsi:.0f} | "
            f"GammaOpp={self.gamma_opportunity:.0f} | ThetaRisk={self.theta_risk:.0f}"
        )


@dataclass
class StrategyRecommendation:
    """Single strategy recommendation."""
    strategy_type: str       # e.g. 'long_straddle', 'long_call', 'sit_out'
    name: str                # 中文名称
    fit_score: float         # 0-100, overall fit
    rationale: str           # 推荐理由
    suggested_strikes: List[str] = field(default_factory=list)
    suggested_allocation: Dict[str, float] = field(default_factory=dict)
    risk_level: str = 'MEDIUM'  # LOW | MEDIUM | HIGH | EXTREME
    # Detailed params (filled by optimize_parameters)
    optimized_params: Optional[Dict] = None


@dataclass
class StrategyParameters:
    """Optimized parameters for a strategy."""
    strikes: List[float] = field(default_factory=list)
    contracts: Dict[str, int] = field(default_factory=dict)
    total_cost: float = 0.0
    max_loss: float = 0.0
    max_profit: float = float('inf')
    break_even_prices: List[float] = field(default_factory=list)
    breakeven_move_pct: float = 0.0
    # Greeks
    net_delta: float = 0.0
    net_gamma: float = 0.0
    net_theta: float = 0.0
    net_vega: float = 0.0
    # Probability
    win_probability: float = 0.0
    expected_value: float = 0.0
    sharpe_estimate: float = 0.0


# ---------------------------------------------------------------------------
# Decision Matrix — the core rule engine
# ---------------------------------------------------------------------------

DECISION_MATRIX = [
    # (vol_regime, direction, regime, strategy_type, base_score, rationale)
    # ── LOW IV ──
    ('LOW', 'NEUTRAL', 'RANGE', 'long_straddle',   20,
     '低IV买Gamma等波动扩张 — 最佳中性策略'),
    ('LOW', 'NEUTRAL', 'RANGE', 'long_strangle',   10,
     '比Straddle便宜，但需要更大波动幅度才盈利'),
    ('LOW', 'NEUTRAL', 'TREND', 'long_strangle',   5,
     '低IV但有趋势，买宽跨式博趋势加速'),
    ('LOW', 'BULLISH', 'TREND', 'long_call',       25,
     '低IV+明确方向=性价比最高的单腿策略'),
    ('LOW', 'BULLISH', 'TREND', 'bull_call_spread', 8,
     '有方向但想降低成本可用牛市看涨价差'),
    ('LOW', 'BULLISH', 'RANGE', 'long_call',       10,
     '低IV偏多，但Range可能限制上行'),
    ('LOW', 'BEARISH', 'TREND', 'long_put',        25,
     '低IV+明确下跌方向=最优做空单腿'),
    ('LOW', 'BEARISH', 'TREND', 'bear_put_spread',  8,
     '降低成本做空'),
    ('LOW', 'BEARISH', 'RANGE', 'long_put',        10,
     '低IV偏空，但Range可能限制下行'),
    # LOW IV + TURMOIL (oversold overshoot, cautious but directional)
    ('LOW', 'BEARISH', 'TURMOIL', 'long_put',       15,
     '低IV+恐慌下跌=做空仍有机会，但等稳定更好'),
    ('LOW', 'BEARISH', 'TURMOIL', 'sit_out',         8,
     '低IV但TURMOIL体制，建议等稳定后再进场'),
    ('LOW', 'BULLISH', 'TURMOIL', 'long_call',       10,
     '低IV+恐慌反弹，轻仓做多'),
    ('LOW', 'NEUTRAL', 'TURMOIL', 'sit_out',         8,
     '低IV但TURMOIL体制不稳定，观望为佳'),
    # ── NORMAL IV ──
    ('NORMAL', 'NEUTRAL', 'RANGE', 'long_strangle', 15,
     '中IV+中性=宽跨式性价比最高'),
    ('NORMAL', 'NEUTRAL', 'RANGE', 'long_straddle',  8,
     '中IV跨式成本较高但仍合理'),
    ('NORMAL', 'NEUTRAL', 'RANGE', 'iron_condor',    5,
     '中IV Iron Condor双向卖出，收益有限但胜率高'),
    ('NORMAL', 'NEUTRAL', 'TREND', 'long_strangle',  8,
     '中IV有趋势，宽跨式博突破'),
    ('NORMAL', 'BULLISH', 'TREND', 'long_call',     10,
     '中IV方向明确，单腿策略够用'),
    ('NORMAL', 'BULLISH', 'TREND', 'bull_call_spread', 12,
     '牛市价差：降低成本+限定风险'),
    ('NORMAL', 'BULLISH', 'RANGE', 'bull_call_spread', 8,
     '中IV偏多Range用价差更稳'),
    ('NORMAL', 'BEARISH', 'TREND', 'long_put',      10,
     '中IV下跌趋势单腿做空'),
    ('NORMAL', 'BEARISH', 'TREND', 'bear_put_spread',12,
     '熊市价差：控风险+做空'),
    ('NORMAL', 'BEARISH', 'RANGE', 'bear_put_spread', 8,
     '中IV偏空Range用价差'),
    # ── HIGH IV ──
    ('HIGH', 'NEUTRAL', 'TURMOIL', 'long_strangle',  8,
     '高IV远OTM便宜，等大波动获利'),
    ('HIGH', 'NEUTRAL', 'TURMOIL', 'long_straddle',   3,
     '高IV Straddle成本太高不推荐'),
    ('HIGH', 'NEUTRAL', 'RANGE', 'long_strangle',    6,
     '高IV区间震荡，宽跨式等突破'),
    ('HIGH', 'BULLISH', 'TREND', 'long_call',       15,
     '单腿方向够用 — 别买Straddle！PUT那边太贵'),
    ('HIGH', 'BULLISH', 'TREND', 'bull_call_spread',  8,
     '高IV价差降低成本'),
    ('HIGH', 'BEARISH', 'TREND', 'long_put',        15,
     '单腿方向够用 — CALL那边太贵，只买PUT'),
    ('HIGH', 'BEARISH', 'TREND', 'bear_put_spread',   8,
     '高IV价差做空'),
    ('HIGH', 'NEUTRAL', 'TREND', 'sit_out',          3,
     '高IV+趋势不确定=观望'),
    ('HIGH', 'BEARISH', 'TURMOIL', 'long_put',       12,
     '高IV+恐慌下跌=单腿做空，CALL太贵不买'),
    ('HIGH', 'BULLISH', 'TURMOIL', 'long_call',      12,
     '高IV+反弹=TURMOIL中方向腿'),
    # ── EXTREME IV ──
    ('EXTREME', None, None, 'sit_out',            100,
     'IV极高(>95分位)，买方极度不利，空仓等待IV回落'),
    ('EXTREME', 'NEUTRAL', 'TURMOIL', 'sit_out',   90,
     '极端IV+动荡=坚决不动'),
    ('EXTREME', 'NEUTRAL', 'RANGE', 'sit_out',     85,
     '极端IV+Range=等IV回归正常再进场'),
]


# Strategy metadata — used for parameter optimization
STRATEGY_META = {
    'long_straddle': {
        'name': '多头跨式',
        'description': '同时买入ATM Call和ATM Put',
        'legs': [
            {'type': 'CALL', 'strike_mode': 'ATM'},
            {'type': 'PUT', 'strike_mode': 'ATM'},
        ],
        'allocation': {'call': 0.5, 'put': 0.5},
        'risk_profile': 'LONG_GAMMA | LONG_VEGA | THETA_DECAY',
    },
    'long_strangle': {
        'name': '多头宽跨式',
        'description': '买入OTM Call + OTM Put',
        'legs': [
            {'type': 'CALL', 'strike_mode': 'OTM_1'},
            {'type': 'PUT', 'strike_mode': 'OTM_-1'},
        ],
        'allocation': {'call': 0.5, 'put': 0.5},
        'risk_profile': 'LONG_GAMMA | LONG_VEGA | LOWER_COST | NEEDS_BIG_MOVE',
    },
    'long_call': {
        'name': '买入看涨',
        'description': '单腿买入Call',
        'legs': [
            {'type': 'CALL', 'strike_mode': 'ATM'},
        ],
        'allocation': {'call': 1.0},
        'risk_profile': 'LONG_DELTA | LONG_GAMMA | LONG_VEGA | THETA_DECAY',
    },
    'long_put': {
        'name': '买入看跌',
        'description': '单腿买入Put',
        'legs': [
            {'type': 'PUT', 'strike_mode': 'ATM'},
        ],
        'allocation': {'put': 1.0},
        'risk_profile': 'SHORT_DELTA | LONG_GAMMA | LONG_VEGA | THETA_DECAY',
    },
    'bull_call_spread': {
        'name': '牛市看涨价差',
        'description': '买低行权Call + 卖高行权Call',
        'legs': [
            {'type': 'CALL', 'strike_mode': 'ATM'},
            {'type': 'CALL', 'strike_mode': 'OTM_2'},
        ],
        'allocation': {'buy_call': 0.5, 'sell_call': 0.5},
        'risk_profile': 'LIMITED_RISK | LIMITED_REWARD | LOWER_COST',
    },
    'bear_put_spread': {
        'name': '熊市看跌价差',
        'description': '买高行权Put + 卖低行权Put',
        'legs': [
            {'type': 'PUT', 'strike_mode': 'ATM'},
            {'type': 'PUT', 'strike_mode': 'OTM_-2'},
        ],
        'allocation': {'buy_put': 0.5, 'sell_put': 0.5},
        'risk_profile': 'LIMITED_RISK | LIMITED_REWARD | LOWER_COST',
    },
    'iron_condor': {
        'name': '铁秃鹰',
        'description': '卖OTM Put价差 + 卖OTM Call价差',
        'legs': [
            {'type': 'PUT', 'strike_mode': 'OTM_-1'},
            {'type': 'PUT', 'strike_mode': 'OTM_-2'},
            {'type': 'CALL', 'strike_mode': 'OTM_1'},
            {'type': 'CALL', 'strike_mode': 'OTM_2'},
        ],
        'allocation': {'sell_put': 0.25, 'buy_put': 0.25, 'sell_call': 0.25, 'buy_call': 0.25},
        'risk_profile': 'SHORT_VOL | THETA_POSITIVE | RANGE_BOUND',
    },
    'sit_out': {
        'name': '空仓观望',
        'description': '不交易，等待更好的市场条件',
        'legs': [],
        'allocation': {},
        'risk_profile': 'NO_POSITION',
    },
}


# ---------------------------------------------------------------------------
# StrategyRouter
# ---------------------------------------------------------------------------

class StrategyRouter:
    """
    市场状态 → 策略选择 决策引擎

    输入: 市场状态参数
    输出: 推荐策略列表(按适配度排序) + 每策略的参数建议
    """

    def __init__(self,
                 iv_rank_percentiles: Optional[Dict[str, float]] = None):
        """
        Args:
            iv_rank_percentiles: Optional pre-computed IV percentile thresholds.
                Default thresholds below (crypto-calibrated).
        """
        # IV percentile thresholds, calibrated for crypto (ETH/BTC)
        # Typical ETH IV range: 50-120% annualized
        if iv_rank_percentiles is None:
            # IV rank → IV level mappings (approximate, crypto context)
            self.iv_thresholds = {
                'LOW': 30.0,      # IV rank < 30 → LOW vol
                'NORMAL': 70.0,   # 30 ≤ IV rank < 70
                'HIGH': 95.0,     # 70 ≤ IV rank < 95
                # ≥ 95 → EXTREME
            }
        else:
            self.iv_thresholds = iv_rank_percentiles

        # RSI thresholds for direction classification
        self.rsi_bullish = 60
        self.rsi_bearish = 40

        # Trend strength thresholds
        self.trend_min = 50  # Below this, consider weak/no trend

        # Funding rate thresholds (annualized %)
        self.funding_extreme_long = 30.0
        self.funding_extreme_short = -30.0

        self.decision_matrix = DECISION_MATRIX
        self.strategy_meta = STRATEGY_META

    # ------------------------------------------------------------------
    # Market Assessment
    # ------------------------------------------------------------------

    def assess_market(self,
                      spot: float,
                      iv_rank: float,
                      rsi: float,
                      regime: str,
                      boll_position: str,
                      trend_strength: float,
                      funding_rate: float) -> MarketProfile:
        """
        Evaluate the current market state.

        Args:
            spot: Current spot price
            iv_rank: IV rank percentile (0-100)
            rsi: RSI value (0-100)
            regime: Market regime, one of 'RANGE', 'TREND', 'TURMOIL'
            boll_position: Position relative to Bollinger Bands
                ('above_upper', 'middle', 'below_lower')
            trend_strength: Trend strength score (0-100)
            funding_rate: Current funding rate (decimal, e.g. 0.01 = 1%)

        Returns:
            MarketProfile with complete market assessment.
        """
        # --- 1. Volatility regime ---
        if iv_rank < self.iv_thresholds['LOW']:
            vol_regime = 'LOW'
        elif iv_rank < self.iv_thresholds['NORMAL']:
            vol_regime = 'NORMAL'
        elif iv_rank < self.iv_thresholds['HIGH']:
            vol_regime = 'HIGH'
        else:
            vol_regime = 'EXTREME'

        # --- 2. Direction assessment ---
        direction = self._assess_direction(rsi, boll_position, trend_strength)

        # --- 3. Gamma opportunity score ---
        gamma_opp = self._compute_gamma_opportunity(iv_rank, regime, vol_regime)

        # --- 4. Theta risk ---
        theta_risk = self._compute_theta_risk(iv_rank, regime, vol_regime, trend_strength)

        # --- 5. Normalize regime ---
        regime_norm = regime.upper().strip()
        if regime_norm not in ('RANGE', 'TREND', 'TURMOIL'):
            regime_norm = 'RANGE'  # default

        # --- 6. Derived flags ---
        is_extreme_vol = vol_regime == 'EXTREME'
        is_turmoil = regime_norm == 'TURMOIL'
        is_low_vol_opp = vol_regime == 'LOW' and regime_norm == 'RANGE'
        is_directional = direction != 'NEUTRAL' and trend_strength > self.trend_min

        # --- 7. Trade confidence ---
        trade_confidence = self._compute_trade_confidence(
            vol_regime, direction, regime_norm, trend_strength, gamma_opp, theta_risk
        )

        return MarketProfile(
            volatility_regime=vol_regime,
            direction=direction,
            trend_strength=float(trend_strength),
            gamma_opportunity=float(gamma_opp),
            theta_risk=float(theta_risk),
            regime=regime_norm,
            spot=float(spot),
            iv_rank=float(iv_rank),
            rsi=float(rsi),
            boll_position=boll_position,
            funding_rate=float(funding_rate),
            is_extreme_vol=is_extreme_vol,
            is_turmoil=is_turmoil,
            is_low_vol_opportunity=is_low_vol_opp,
            is_directional=is_directional,
            trade_confidence=float(trade_confidence),
        )

    def _assess_direction(self, rsi: float, boll_position: str,
                          trend_strength: float) -> str:
        """
        Classify market direction.
        Combines RSI, Bollinger position, and trend strength.
        """
        # Primary: Bollinger position
        if boll_position == 'above_upper':
            boll_dir = 'BULLISH'
        elif boll_position == 'below_lower':
            boll_dir = 'BEARISH'
        else:
            boll_dir = 'NEUTRAL'

        # Secondary: RSI — use broader thresholds for trend regimes
        if rsi > self.rsi_bullish:
            rsi_dir = 'BULLISH'
        elif rsi < self.rsi_bearish:
            rsi_dir = 'BEARISH'
        else:
            # For strong trends, relax RSI thresholds
            if trend_strength > 60:
                if rsi > 52:
                    rsi_dir = 'BULLISH'
                elif rsi < 48:
                    rsi_dir = 'BEARISH'
                else:
                    rsi_dir = 'NEUTRAL'
            else:
                rsi_dir = 'NEUTRAL'

        # If trend is strong and Boll/RSI agree, use that direction
        if trend_strength > 50:
            if boll_dir == rsi_dir and boll_dir != 'NEUTRAL':
                return boll_dir
            # Strong trend but mixed signals → rsi wins for momentum
            if rsi_dir != 'NEUTRAL':
                return rsi_dir
            if boll_dir != 'NEUTRAL':
                return boll_dir

        # Weak trend — use RSI with original thresholds
        if rsi > self.rsi_bullish:
            return 'BULLISH'
        elif rsi < self.rsi_bearish:
            return 'BEARISH'

        # Bollinger still has signal
        if boll_dir != 'NEUTRAL':
            return boll_dir

        return 'NEUTRAL'

    def _compute_gamma_opportunity(self, iv_rank: float, regime: str,
                                   vol_regime: str) -> float:
        """
        Compute Gamma opportunity score (0-100).

        Gamma (long options) is most attractive when:
        - IV is low (cheap to buy options)
        - Market is in RANGE/TURMOIL (expecting a move/expansion)
        - Not in strong TREND (directional delta is the cheaper play)
        """
        score = 0.0

        # IV component (inverse: low IV = high gamma opportunity)
        iv_score = max(0, 100 - iv_rank) * 0.5  # 0-50
        score += iv_score

        # Regime component
        regime_upper = regime.upper()
        if regime_upper == 'RANGE':
            score += 35  # Range market → ideal for gamma plays
        elif regime_upper == 'TURMOIL':
            score += 20  # Turmoil → vol likely to spike, gamma pays
        elif regime_upper == 'TREND':
            score += 5   # Trend → delta is enough, gamma less needed

        # Vol regime bonus
        if vol_regime == 'LOW':
            score += 15
        elif vol_regime == 'EXTREME':
            score -= 40  # Too expensive

        return max(0, min(100, score))

    def _compute_theta_risk(self, iv_rank: float, regime: str,
                            vol_regime: str, trend_strength: float) -> float:
        """
        Compute Theta risk (0-100).

        Theta risk is high when:
        - IV is high (expensive premium to decay)
        - Market is slow/range-bound (no big moves to offset theta decay)
        - Trend is weak (no directional boost)
        """
        score = 0.0

        # IV component
        score += iv_rank * 0.35  # Higher IV → higher theta risk (0-35)

        # Regime: RANGE is worst for theta (no move to offset decay)
        regime_upper = regime.upper()
        if regime_upper == 'RANGE':
            score += 30
        elif regime_upper == 'TREND':
            score += 10
        elif regime_upper == 'TURMOIL':
            score += 5   # Movement offsets theta

        # Trend strength: weak trend = higher theta risk
        score += max(0, (100 - trend_strength) * 0.25)

        return max(0, min(100, score))

    def _compute_trade_confidence(self, vol_regime: str, direction: str,
                                   regime: str, trend_strength: float,
                                   gamma_opp: float, theta_risk: float) -> float:
        """Overall trade confidence (0-1)."""
        score = 0.5  # neutral start

        # Vol regime
        if vol_regime == 'LOW':
            score += 0.2
        elif vol_regime == 'NORMAL':
            score += 0.1
        elif vol_regime == 'HIGH':
            score -= 0.1
        elif vol_regime == 'EXTREME':
            score -= 0.4

        # Regime clarity
        if regime == 'TREND' and trend_strength > 60:
            score += 0.15
        elif regime == 'RANGE' and vol_regime in ('LOW', 'NORMAL'):
            score += 0.1
        elif regime == 'TURMOIL':
            score -= 0.2

        # Direction clarity
        if direction == 'NEUTRAL':
            score -= 0.05

        # Gamma/theta balance
        if gamma_opp > 60 and theta_risk < 40:
            score += 0.1
        elif theta_risk > 60:
            score -= 0.1

        return max(0.0, min(1.0, score))

    # ------------------------------------------------------------------
    # Strategy Recommendation
    # ------------------------------------------------------------------

    def recommend(self,
                  market_profile: MarketProfile,
                  option_chain: Optional[List[Dict]] = None,
                  budget: float = 600.0) -> List[StrategyRecommendation]:
        """
        Recommend strategies based on market profile.

        Args:
            market_profile: Assessed market state
            option_chain: Available options chain (list of dicts with keys:
                'strike', 'type', 'ask', 'bid', 'oi', 'iv')
            budget: Available budget in USD

        Returns:
            Ranked list of StrategyRecommendation objects.
        """
        recommendations: Dict[str, StrategyRecommendation] = {}

        for rule in self.decision_matrix:
            vol_cond, dir_cond, reg_cond, stype, base_score, rationale = rule

            # Match volatility regime
            if vol_cond != market_profile.volatility_regime:
                continue

            # Match direction (None = wildcard)
            if dir_cond is not None and dir_cond != market_profile.direction:
                continue

            # Match regime (None = wildcard)
            if reg_cond is not None and reg_cond != market_profile.regime:
                continue

            # Compute final score
            score = base_score

            # Adjust for trend strength alignment
            if stype in ('long_call', 'bull_call_spread') and market_profile.direction == 'BULLISH':
                score += market_profile.trend_strength * 0.15
            elif stype in ('long_put', 'bear_put_spread') and market_profile.direction == 'BEARISH':
                score += market_profile.trend_strength * 0.15

            # Bonus for gamma opportunity alignment
            if stype in ('long_straddle', 'long_strangle'):
                score += market_profile.gamma_opportunity * 0.15

            # Penalty for theta risk
            if stype in ('long_call', 'long_put', 'long_straddle', 'long_strangle'):
                score -= market_profile.theta_risk * 0.1

            # Turbo boost for sit_out in extreme conditions
            if market_profile.volatility_regime == 'EXTREME' and stype == 'sit_out':
                score += 20

            # Clamp final score 0-100
            fit_score = max(0, min(100, round(score + 50)))

            meta = self.strategy_meta.get(stype, {})
            name = meta.get('name', stype.replace('_', ' ').title())

            # Determine risk level
            risk_level = 'MEDIUM'
            if stype == 'sit_out':
                risk_level = 'LOW'
            elif market_profile.volatility_regime in ('HIGH', 'EXTREME'):
                risk_level = 'HIGH'
            elif market_profile.volatility_regime == 'LOW':
                risk_level = 'LOW'

            # Suggested strikes
            strikes = []
            if stype == 'long_straddle':
                strikes = ['ATM']
            elif stype == 'long_strangle':
                strikes = ['OTM_Call_+1', 'OTM_Put_-1']
            elif stype == 'long_call':
                strikes = ['ATM'] if market_profile.direction == 'BULLISH' else ['OTM_+1']
            elif stype == 'long_put':
                strikes = ['ATM'] if market_profile.direction == 'BEARISH' else ['OTM_-1']
            elif stype == 'bull_call_spread':
                strikes = ['ATM', 'OTM_+2']
            elif stype == 'bear_put_spread':
                strikes = ['ATM', 'OTM_-2']
            elif stype == 'iron_condor':
                strikes = ['OTM_Put_-1', 'OTM_Put_-2', 'OTM_Call_+1', 'OTM_Call_+2']

            # Allocation
            allocation = meta.get('allocation', {})

            rec = StrategyRecommendation(
                strategy_type=stype,
                name=name,
                fit_score=float(fit_score),
                rationale=rationale,
                suggested_strikes=strikes,
                suggested_allocation=allocation,
                risk_level=risk_level,
            )

            # Keep highest score per strategy type
            if stype not in recommendations or fit_score > recommendations[stype].fit_score:
                recommendations[stype] = rec

        # Sort by fit_score descending, filter out 0-score
        result = sorted(recommendations.values(), key=lambda r: r.fit_score, reverse=True)
        result = [r for r in result if r.fit_score > 0]

        return result

    # ------------------------------------------------------------------
    # Parameter Optimization
    # ------------------------------------------------------------------

    def optimize_parameters(self,
                            strategy_type: str,
                            option_chain: List[Dict],
                            market_profile: MarketProfile,
                            budget: float = 600.0,
                            hours_to_expiry: float = 24.0) -> StrategyParameters:
        """
        Optimize strategy parameters: strike selection, sizing, Greeks, BE.

        Args:
            strategy_type: e.g. 'long_straddle', 'long_call', etc.
            option_chain: Available options, each dict with:
                {'strike': float, 'type': 'CALL'|'PUT', 'ask': float,
                 'bid': float, 'oi': float, 'iv': float (optional)}
            market_profile: Market state
            budget: Total budget in USD
            hours_to_expiry: Hours to expiry

        Returns:
            StrategyParameters with optimized parameters.
        """
        meta = self.strategy_meta.get(strategy_type)
        if not meta or strategy_type == 'sit_out':
            return StrategyParameters(total_cost=0.0)

        spot = market_profile.spot
        T = hours_to_expiry / (365.25 * 24)
        legs = meta['legs']
        allocation = meta['allocation']

        # Separate calls and puts from chain
        calls = sorted([o for o in option_chain if o.get('type', '').upper() == 'CALL'],
                       key=lambda x: x['strike'])
        puts = sorted([o for o in option_chain if o.get('type', '').upper() == 'PUT'],
                       key=lambda x: x['strike'], reverse=True)

        if not calls or not puts:
            return StrategyParameters(total_cost=0.0)

        # --- 1. Select strikes ---
        selected_strikes = []
        selected_options = []

        atm_call = self._find_atm(calls, spot)
        atm_put = self._find_atm(puts, spot)

        for leg in legs:
            leg_type = leg['type']
            strike_mode = leg['strike_mode']
            chain = calls if leg_type == 'CALL' else puts

            if strike_mode == 'ATM':
                strike = atm_call if leg_type == 'CALL' else atm_put
            elif strike_mode == 'OTM_1':
                strike = self._find_otm(chain, spot, leg_type, 1)
            elif strike_mode == 'OTM_2':
                strike = self._find_otm(chain, spot, leg_type, 2)
            elif strike_mode == 'OTM_-1':
                strike = self._find_otm(chain, spot, leg_type, -1)
            elif strike_mode == 'OTM_-2':
                strike = self._find_otm(chain, spot, leg_type, -2)
            else:
                strike = atm_call if leg_type == 'CALL' else atm_put

            # Find matching option
            opt = self._find_option(chain, strike)
            if opt:
                selected_strikes.append(strike)
                selected_options.append(opt)

        if not selected_options:
            return StrategyParameters(total_cost=0.0)

        # --- 2. Compute Greeks ---
        r = 0.035
        greeks = []
        for opt in selected_options:
            K = opt['strike']
            sigma = opt.get('iv', 0.80)
            opt_type = opt.get('type', 'CALL').upper()

            d1_val = self._d1(spot, K, T, sigma, r)
            d2_val = d1_val - sigma * math.sqrt(T)

            phi = self._normal_pdf(d1_val)

            delta = self._bs_delta(d1_val, opt_type)
            gamma = phi / (spot * sigma * math.sqrt(T)) if sigma > 1e-9 and T > 1e-9 else 0
            theta = self._bs_theta(spot, K, T, sigma, opt_type, d1_val, d2_val, phi, r)
            vega = spot * math.sqrt(T) * phi / 100  # per 1% IV change

            greeks.append({
                'delta': delta, 'gamma': gamma, 'theta': theta, 'vega': vega,
                'strike': K, 'type': opt_type, 'ask': opt.get('ask', 0),
            })

        # --- 3. Size allocation ---
        # Budget allocation per leg
        if strategy_type == 'long_call':
            # Single leg: use full budget
            leg_alloc = [budget]
        elif strategy_type == 'long_put':
            leg_alloc = [budget]
        elif strategy_type == 'long_straddle':
            leg_alloc = [budget * 0.5, budget * 0.5]
        elif strategy_type == 'long_strangle':
            leg_alloc = [budget * 0.5, budget * 0.5]
        elif strategy_type == 'bull_call_spread':
            # net debit: buy ATM call, sell OTM call
            net_debit = selected_options[0].get('ask', 0) - selected_options[1].get('bid', 0)
            if net_debit <= 0:
                net_debit = selected_options[0].get('ask', 0) * 0.6
            max_spreads = int(budget / net_debit) if net_debit > 0 else 0
            leg_alloc = [budget, 0]  # budget covers both (net debit)
        elif strategy_type == 'bear_put_spread':
            net_debit = selected_options[0].get('ask', 0) - selected_options[1].get('bid', 0)
            if net_debit <= 0:
                net_debit = selected_options[0].get('ask', 0) * 0.6
            max_spreads = int(budget / net_debit) if net_debit > 0 else 0
            leg_alloc = [budget, 0]
        else:
            leg_alloc = [budget / len(selected_options)] * len(selected_options)

        # Compute contracts
        contracts_dict = {}
        total_cost = 0.0
        for i, opt in enumerate(selected_options):
            ask = max(opt.get('ask', 0), 0.01)
            if strategy_type in ('bull_call_spread', 'bear_put_spread'):
                # Spread strategies: single net debit
                continue
            n = max(1, int(leg_alloc[i] / ask))
            key = f"{opt.get('type','').lower()}_{opt['strike']}"
            contracts_dict[key] = n
            total_cost += n * ask

        # Handle spreads separately
        if strategy_type == 'bull_call_spread':
            net_debit = selected_options[0].get('ask', 0) - selected_options[1].get('bid', 0)
            if net_debit <= 0:
                net_debit = selected_options[0].get('ask', 0) * 0.6
            n = max(1, int(budget / net_debit))
            contracts_dict = {
                f"buy_call_{selected_options[0]['strike']}": n,
                f"sell_call_{selected_options[1]['strike']}": n,
            }
            total_cost = n * net_debit
            # Adjust greeks: subtract sold leg
            sold_opt = selected_options[1]
            K_s = sold_opt['strike']
            sigma_s = sold_opt.get('iv', 0.80)
            d1_s = self._d1(spot, K_s, T, sigma_s, r)
            d2_s = d1_s - sigma_s * math.sqrt(T)
            phi_s = self._normal_pdf(d1_s)
            delta_s = self._bs_delta(d1_s, 'CALL')
            gamma_s = phi_s / (spot * sigma_s * math.sqrt(T)) if sigma_s > 1e-9 and T > 1e-9 else 0
            theta_s = self._bs_theta(spot, K_s, T, sigma_s, 'CALL', d1_s, d2_s, phi_s, r)
            vega_s = spot * math.sqrt(T) * phi_s / 100
            greeks.append({'delta': -delta_s, 'gamma': -gamma_s, 'theta': -theta_s, 'vega': -vega_s,
                          'strike': K_s, 'type': 'SELL_CALL'})

        elif strategy_type == 'bear_put_spread':
            net_debit = selected_options[0].get('ask', 0) - selected_options[1].get('bid', 0)
            if net_debit <= 0:
                net_debit = selected_options[0].get('ask', 0) * 0.6
            n = max(1, int(budget / net_debit))
            contracts_dict = {
                f"buy_put_{selected_options[0]['strike']}": n,
                f"sell_put_{selected_options[1]['strike']}": n,
            }
            total_cost = n * net_debit
            # Sold leg greeks
            sold_opt = selected_options[1]
            K_s = sold_opt['strike']
            sigma_s = sold_opt.get('iv', 0.80)
            d1_s = self._d1(spot, K_s, T, sigma_s, r)
            d2_s = d1_s - sigma_s * math.sqrt(T)
            phi_s = self._normal_pdf(d1_s)
            delta_s = self._bs_delta(d1_s, 'PUT')
            gamma_s = phi_s / (spot * sigma_s * math.sqrt(T)) if sigma_s > 1e-9 and T > 1e-9 else 0
            theta_s = self._bs_theta(spot, K_s, T, sigma_s, 'PUT', d1_s, d2_s, phi_s, r)
            vega_s = spot * math.sqrt(T) * phi_s / 100
            greeks.append({'delta': -delta_s, 'gamma': -gamma_s, 'theta': -theta_s, 'vega': -vega_s,
                          'strike': K_s, 'type': 'SELL_PUT'})

        # --- 4. Aggregate Greeks ---
        net_delta = sum(g['delta'] for g in greeks)
        net_gamma = sum(g['gamma'] for g in greeks)
        net_theta = sum(g['theta'] for g in greeks)
        net_vega = sum(g['vega'] for g in greeks)

        # For spreads, scale by number of spreads
        if strategy_type in ('bull_call_spread', 'bear_put_spread'):
            n = list(contracts_dict.values())[0] if contracts_dict else 1
            net_delta *= n
            net_gamma *= n
            net_theta *= n
            net_vega *= n
        else:
            for g, (key, n) in zip(greeks, contracts_dict.items()):
                pass  # greeks already per-contract

        # Scale by contract count
        net_delta_scaled = sum(
            g['delta'] * contracts_dict.get(f"{g.get('type','').lower()}_{g['strike']}", 1)
            for g in greeks
        )
        # Simpler: use the raw net and multiply
        if strategy_type not in ('bull_call_spread', 'bear_put_spread'):
            net_delta_scaled = net_delta * (list(contracts_dict.values())[0] if contracts_dict else 1)

        # --- 5. Break-even calculations ---
        be_list = self._compute_breakevens(strategy_type, selected_strikes,
                                            selected_options, spot, T, greeks)

        # Breakeven move as % of spot
        be_move_pct = 0.0
        if be_list:
            closest_be = min(be_list, key=lambda b: abs(b - spot))
            be_move_pct = abs(closest_be - spot) / spot * 100

        # --- 6. Win probability (rough estimate using BS delta/gamma) ---
        win_prob = self._estimate_win_probability(strategy_type, spot, selected_strikes,
                                                   selected_options, be_list, T)

        # --- 7. Expected value estimate (heuristic) ---
        ev = self._estimate_ev(strategy_type, spot, selected_strikes, total_cost,
                               be_list, be_move_pct, market_profile)

        # --- 8. Sharpe estimate ---
        sharpe = 0.0
        if total_cost > 0:
            # Rough: EV / cost, scaled by win_prob for risk
            return_on_risk = (ev / total_cost) if ev > 0 else -abs(ev) / total_cost
            sharpe = return_on_risk * math.sqrt(win_prob) * 2  # heuristic

        # --- 9. Max loss / profit ---
        max_loss = total_cost
        if strategy_type in ('bull_call_spread', 'bear_put_spread'):
            spread_width = abs(selected_strikes[0] - selected_strikes[1]) if len(selected_strikes) >= 2 else 0
            n = list(contracts_dict.values())[0] if contracts_dict else 1
            max_profit = n * (spread_width - (total_cost / n))
            max_loss = total_cost
        else:
            max_profit = float('inf')

        return StrategyParameters(
            strikes=selected_strikes,
            contracts=contracts_dict,
            total_cost=round(total_cost, 2),
            max_loss=round(max_loss, 2),
            max_profit=round(max_profit, 2) if max_profit != float('inf') else float('inf'),
            break_even_prices=[round(b, 2) for b in be_list],
            breakeven_move_pct=round(be_move_pct, 2),
            net_delta=round(net_delta, 4),
            net_gamma=round(net_gamma, 6),
            net_theta=round(net_theta, 4),
            net_vega=round(net_vega, 4),
            win_probability=round(win_prob, 3),
            expected_value=round(ev, 2),
            sharpe_estimate=round(sharpe, 3),
        )

    # ------------------------------------------------------------------
    # Full Pipeline Integration
    # ------------------------------------------------------------------

    def full_pipeline(self,
                      spot: float,
                      iv_rank: float,
                      rsi: float,
                      regime: str,
                      boll_position: str,
                      trend_strength: float,
                      funding_rate: float,
                      option_chain: List[Dict],
                      budget: float = 600.0,
                      hours_to_expiry: float = 24.0,
                      run_unified: bool = False,
                      risk_checks: bool = True) -> Dict[str, Any]:
        """
        Complete decision pipeline: assess → recommend → optimize → risk check.

        Args:
            spot: Current spot price
            iv_rank: IV rank percentile
            rsi: RSI value
            regime: Market regime
            boll_position: Bollinger position
            trend_strength: Trend strength
            funding_rate: Funding rate (decimal)
            option_chain: Available options
            budget: Total budget
            hours_to_expiry: Hours to expiry
            run_unified: If True, also run UnifiedPipeline on top recommendations
            risk_checks: If True, run RiskRuleEngine checks

        Returns:
            Complete pipeline output dict.
        """
        # Step 1: Assess market
        profile = self.assess_market(
            spot=spot, iv_rank=iv_rank, rsi=rsi, regime=regime,
            boll_position=boll_position, trend_strength=trend_strength,
            funding_rate=funding_rate,
        )

        # Step 2: Recommend strategies
        recommendations = self.recommend(profile, option_chain, budget)

        # Step 3: Optimize parameters for top recommendations
        optimized = []
        for rec in recommendations[:3]:  # Top 3
            if rec.strategy_type == 'sit_out':
                continue
            params = self.optimize_parameters(
                rec.strategy_type, option_chain, profile, budget, hours_to_expiry
            )
            rec.optimized_params = params
            optimized.append(rec)

        # Step 4: Risk checks
        risk_results = None
        if risk_checks:
            risk_results = self._run_risk_checks(optimized, spot, hours_to_expiry, budget)

        # Step 5: Unified analysis (if requested & modules available)
        unified_results = None
        if run_unified:
            try:
                unified_results = self._run_unified_analysis(optimized, option_chain,
                                                              spot, hours_to_expiry, budget)
            except Exception:
                pass  # graceful degradation

        return {
            'market_profile': profile,
            'recommendations': [self._rec_to_dict(r) for r in recommendations],
            'top_picks': [self._rec_to_dict(r) for r in optimized],
            'risk_checks': risk_results,
            'unified_analysis': unified_results,
            'summary': self._build_summary(profile, optimized, risk_results),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _find_atm(self, chain: List[Dict], spot: float) -> float:
        """Find the closest-to-ATM strike."""
        if not chain:
            return spot
        return min(chain, key=lambda o: abs(o['strike'] - spot))['strike']

    def _find_otm(self, chain: List[Dict], spot: float,
                  opt_type: str, steps: int) -> float:
        """
        Find OTM strike at given step offset from ATM.

        For CALL: OTM = above spot, steps count from ATM upward
        For PUT: OTM = below spot, steps count from ATM downward

        step=1: first OTM strike, step=2: second OTM, etc.
        step=-1: first OTM below ATM (for PUT)
        """
        if not chain:
            return spot

        if opt_type == 'CALL':
            # ATM or above
            otm = sorted(
                [o for o in chain if o['strike'] >= spot * 0.95],
                key=lambda x: x['strike']
            )
        else:
            # ATM or below
            otm = sorted(
                [o for o in chain if o['strike'] <= spot * 1.05],
                key=lambda x: x['strike'], reverse=True
            )

        if steps > 0:
            idx = min(steps - 1, len(otm) - 1) if otm else 0
        else:
            # negative steps: from ATM going the other way
            atm_idx = 0
            for i, o in enumerate(otm):
                if abs(o['strike'] - spot) < abs(otm[atm_idx]['strike'] - spot):
                    atm_idx = i
            idx = atm_idx + abs(steps)
            if idx >= len(otm):
                idx = len(otm) - 1

        return otm[idx]['strike'] if otm else spot

    def _find_option(self, chain: List[Dict], strike: float) -> Optional[Dict]:
        """Find an option in the chain by exact strike."""
        for o in chain:
            if abs(o['strike'] - strike) < 1e-6:
                return o
        # Fallback: closest
        if chain:
            return min(chain, key=lambda o: abs(o['strike'] - strike))
        return None

    # Greeks helpers
    @staticmethod
    def _d1(S: float, K: float, T: float, sigma: float, r: float = 0.035) -> float:
        if T <= 1e-9 or sigma <= 1e-9:
            return 100 if S > K else -100
        return (math.log(max(S / K, 1e-10)) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))

    @staticmethod
    def _normal_pdf(x: float) -> float:
        return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)

    @staticmethod
    def _normal_cdf(x: float) -> float:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    @staticmethod
    def _bs_delta(d1: float, opt_type: str) -> float:
        if opt_type.upper() == 'CALL':
            return StrategyRouter._normal_cdf(d1)
        else:
            return StrategyRouter._normal_cdf(d1) - 1.0

    @staticmethod
    def _bs_theta(S: float, K: float, T: float, sigma: float, opt_type: str,
                  d1: float, d2: float, phi: float, r: float = 0.035) -> float:
        """BS theta (per year, negative for long positions)."""
        sqrt_T = math.sqrt(T)
        term1 = -(S * phi * sigma) / (2 * sqrt_T + 1e-12)
        if opt_type.upper() == 'CALL':
            term2 = -r * K * math.exp(-r * T) * StrategyRouter._normal_cdf(d2)
        else:
            term2 = r * K * math.exp(-r * T) * StrategyRouter._normal_cdf(-d2)
        return term1 + term2

    def _compute_breakevens(self, strategy_type: str, strikes: List[float],
                             options: List[Dict], spot: float, T: float,
                             greeks: List[Dict]) -> List[float]:
        """Compute break-even prices for the strategy."""
        be = []

        if strategy_type == 'long_call':
            K = strikes[0]
            cost = options[0].get('ask', 0)
            be.append(K + cost)

        elif strategy_type == 'long_put':
            K = strikes[0]
            cost = options[0].get('ask', 0)
            be.append(K - cost)

        elif strategy_type == 'long_straddle':
            K = strikes[0]
            total_cost = sum(o.get('ask', 0) for o in options)
            be.append(K + total_cost)
            be.append(K - total_cost)

        elif strategy_type == 'long_strangle':
            K_call = strikes[0]
            K_put = strikes[1] if len(strikes) > 1 else strikes[0]
            total_cost = sum(o.get('ask', 0) for o in options)
            be.append(K_call + total_cost)
            be.append(K_put - total_cost)

        elif strategy_type == 'bull_call_spread':
            K_buy = strikes[0]
            K_sell = strikes[1]
            net_debit = options[0].get('ask', 0) - options[1].get('bid', 0)
            be.append(K_buy + net_debit)

        elif strategy_type == 'bear_put_spread':
            K_buy = strikes[0]  # higher strike
            K_sell = strikes[1]  # lower strike
            net_debit = options[0].get('ask', 0) - options[1].get('bid', 0)
            be.append(K_buy - net_debit)

        return be

    def _estimate_win_probability(self, strategy_type: str, spot: float,
                                   strikes: List[float], options: List[Dict],
                                   be_list: List[float], T: float) -> float:
        """Heuristic win probability estimate using BS-based distance to BE."""
        if not be_list or not strikes:
            return 0.5

        avg_iv = np.mean([o.get('iv', 0.80) for o in options])
        sigma_T = avg_iv * math.sqrt(T)

        if strategy_type in ('long_call', 'long_put'):
            be = be_list[0]
            # Probability spot moves past BE (in the profitable direction)
            if strategy_type == 'long_call':
                # P(S > BE) = 1 - N(d2) where d2 uses BE as strike
                d2 = (math.log(spot / be) + 0.035 * T) / sigma_T - sigma_T / 2 if be > 0 else 0
                prob = 1 - self._normal_cdf(d2)
            else:  # long_put
                d2 = (math.log(spot / be) + 0.035 * T) / sigma_T - sigma_T / 2 if be > 0 else 0
                prob = self._normal_cdf(-d2)
            return max(0.05, min(0.95, prob))

        elif strategy_type == 'long_straddle':
            # Win if |S - K| > total_cost
            if len(be_list) >= 2:
                be_up, be_down = max(be_list), min(be_list)
                # P(S > BE_up) + P(S < BE_down)
                d2_up = (math.log(spot / be_up) + 0.035 * T) / sigma_T - sigma_T / 2 if be_up > 0 else 0
                d2_down = (math.log(spot / be_down) + 0.035 * T) / sigma_T - sigma_T / 2 if be_down > 0 else 0
                prob = (1 - self._normal_cdf(d2_up)) + self._normal_cdf(-d2_down)
            else:
                prob = 0.40
            return max(0.05, min(0.95, prob))

        elif strategy_type in ('bull_call_spread', 'bear_put_spread'):
            be = be_list[0]
            if strategy_type == 'bull_call_spread':
                d2 = (math.log(spot / be) + 0.035 * T) / sigma_T - sigma_T / 2 if be > 0 else 0
                prob = 1 - self._normal_cdf(d2)
            else:
                d2 = (math.log(spot / be) + 0.035 * T) / sigma_T - sigma_T / 2 if be > 0 else 0
                prob = self._normal_cdf(-d2)
            return max(0.10, min(0.80, prob))

        return 0.50

    def _estimate_ev(self, strategy_type: str, spot: float,
                      strikes: List[float], total_cost: float,
                      be_list: List[float], be_move_pct: float,
                      profile: MarketProfile) -> float:
        """Heuristic EV estimate based on market conditions."""
        if total_cost <= 0:
            return 0.0

        # Base: assume ~40-50% of premium as EV for directional, ~20-30% for neutral
        if strategy_type in ('long_call', 'long_put'):
            base_ev_factor = 0.45
        elif strategy_type in ('long_straddle', 'long_strangle'):
            base_ev_factor = 0.25
        elif strategy_type in ('bull_call_spread', 'bear_put_spread'):
            base_ev_factor = 0.35
        else:
            base_ev_factor = 0.30

        # Adjust for market conditions
        # Favorable: low IV, clear direction, strong trend
        if profile.volatility_regime == 'LOW':
            base_ev_factor *= 1.3
        elif profile.volatility_regime == 'HIGH':
            base_ev_factor *= 0.7

        if profile.direction != 'NEUTRAL' and strategy_type in ('long_call', 'long_put'):
            base_ev_factor *= 1.2  # Directional strategies benefit from direction

        be_penalty = max(0, 1.0 - be_move_pct / 5.0)  # further BE = less likely to hit
        base_ev_factor *= max(0.3, be_penalty)

        return round(total_cost * base_ev_factor, 2)

    def _run_risk_checks(self, optimized: List[StrategyRecommendation],
                          spot: float, hours: float, budget: float) -> Optional[Dict]:
        """Run risk checks using RiskRuleEngine, if available."""
        try:
            from models.risk_rules import RiskRuleEngine, check_single_option
            engine = RiskRuleEngine()
            results = []

            for rec in optimized:
                if not rec.optimized_params or not rec.optimized_params.strikes:
                    continue

                # Build position list
                positions = []
                for key, n in rec.optimized_params.contracts.items():
                    parts = key.split('_')
                    opt_type = parts[0].upper()
                    try:
                        strike = float(parts[-1])
                    except (ValueError, IndexError):
                        continue

                    positions.append({
                        'name': key,
                        'contract': key,
                        'type': 'CALL' if opt_type in ('CALL', 'BUY', 'SELL') else 'PUT',
                        'strike': strike,
                        'qty': n,
                        'cost': rec.optimized_params.total_cost * (1.0 / len(rec.optimized_params.contracts)),
                        'entry_price': rec.optimized_params.total_cost / max(n, 1),
                        'iv': 80.0,  # placeholder
                    })

                if positions:
                    result = engine.check_position(positions, spot=spot,
                                                    hours_to_expiry=hours, budget=budget)
                    results.append({
                        'strategy': rec.strategy_type,
                        'passed': result['passed'],
                        'score': result['score'],
                        'violations': [v['rule'] for v in result['violations']],
                    })

            return {
                'checked': len(results),
                'all_pass': all(r['passed'] for r in results),
                'results': results,
            }
        except ImportError:
            return None

    def _run_unified_analysis(self, optimized: List[StrategyRecommendation],
                               option_chain: List[Dict], spot: float,
                               hours: float, budget: float) -> Optional[Dict]:
        """Run UnifiedPipeline analysis on top picks."""
        try:
            from models.unified_pipeline import UnifiedPipeline, OptionSpec

            pipeline = UnifiedPipeline(spot=spot, hours_to_expiry=hours, budget=budget)

            specs = []
            for opt in option_chain:
                specs.append(OptionSpec(
                    name=f"{opt['type']}_{opt['strike']}",
                    opt_type=opt['type'],
                    strike=opt['strike'],
                    ask=opt.get('ask', 0),
                    oi=opt.get('oi', 0),
                ))

            # Focus on most relevant options: top 8
            specs = specs[:min(8, len(specs))]

            return pipeline.analyze(specs, n_bates=5000, n_rough=3000, n_vg=3000,
                                     use_rl=False, use_signature=False)
        except ImportError:
            return None

    def _rec_to_dict(self, rec: StrategyRecommendation) -> Dict:
        """Convert recommendation to serializable dict."""
        d = {
            'strategy_type': rec.strategy_type,
            'name': rec.name,
            'fit_score': rec.fit_score,
            'rationale': rec.rationale,
            'suggested_strikes': rec.suggested_strikes,
            'suggested_allocation': rec.suggested_allocation,
            'risk_level': rec.risk_level,
        }
        if rec.optimized_params:
            p = rec.optimized_params
            d['optimized'] = {
                'strikes': p.strikes,
                'contracts': p.contracts,
                'total_cost': p.total_cost,
                'max_loss': p.max_loss,
                'max_profit': p.max_profit if p.max_profit != float('inf') else 'unlimited',
                'break_even': p.break_even_prices,
                'be_move_pct': p.breakeven_move_pct,
                'greeks': {
                    'delta': p.net_delta,
                    'gamma': p.net_gamma,
                    'theta': p.net_theta,
                    'vega': p.net_vega,
                },
                'win_probability': p.win_probability,
                'expected_value': p.expected_value,
                'sharpe_estimate': p.sharpe_estimate,
            }
        return d

    def _build_summary(self, profile: MarketProfile,
                        optimized: List[StrategyRecommendation],
                        risk_results: Optional[Dict]) -> str:
        """Build a human-readable summary string."""
        lines = []
        lines.append("=" * 60)
        lines.append("📊 STRATEGY ROUTER — 市场状态→策略决策")
        lines.append("=" * 60)
        lines.append(f"")
        lines.append(f"🏷 市场画像: {profile.summary()}")
        lines.append(f"   交易信心: {profile.trade_confidence:.0%}")
        lines.append(f"")

        if not optimized:
            lines.append("⚠️ 无推荐策略 — 当前市场条件不适合交易")
        else:
            lines.append("🎯 最优策略 (Top Picks):")
            lines.append("-" * 50)
            for i, rec in enumerate(optimized):
                lines.append(f"  #{i+1} {rec.name} ({rec.strategy_type})")
                lines.append(f"      适配分数: {rec.fit_score:.0f}/100 | 风险: {rec.risk_level}")
                lines.append(f"      理由: {rec.rationale}")
                if rec.optimized_params:
                    p = rec.optimized_params
                    lines.append(f"      行权价: {p.strikes} | 成本: ${p.total_cost:.0f}")
                    lines.append(f"      盈亏平衡: {p.break_even_prices} "
                                 f"(需波动 {p.breakeven_move_pct:.1f}%)")
                    lines.append(f"      Greeks: Δ={p.net_delta:.3f} Γ={p.net_gamma:.5f} "
                                 f"Θ={p.net_theta:.3f} ν={p.net_vega:.3f}")
                    lines.append(f"      胜率: {p.win_probability:.0%} | "
                                 f"EV: ${p.expected_value:.0f} | Sharpe: {p.sharpe_estimate:.2f}")
                lines.append(f"")

        if risk_results:
            status = "✅ 全部通过" if risk_results['all_pass'] else "❌ 有违规"
            lines.append(f"🛡 风控检查: {status}")
            for r in risk_results.get('results', []):
                if r['violations']:
                    lines.append(f"   {r['strategy']}: {', '.join(r['violations'])}")

        lines.append("=" * 60)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def quick_recommend(spot: float, iv_rank: float, rsi: float, regime: str,
                    boll_position: str, trend_strength: float,
                    funding_rate: float) -> MarketProfile:
    """
    Quick market assessment and strategy suggestion (text only).
    No option chain needed — just market state analysis.
    """
    router = StrategyRouter()
    profile = router.assess_market(
        spot=spot, iv_rank=iv_rank, rsi=rsi, regime=regime,
        boll_position=boll_position, trend_strength=trend_strength,
        funding_rate=funding_rate,
    )
    recs = router.recommend(profile, None, budget=600)
    return profile, recs
