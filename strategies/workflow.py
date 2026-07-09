#!/usr/bin/env python3
"""
ETH期权量化 — 端到端决策工作流 v1.0

一键运行完整量化决策流程:
  市场评估 → 策略选择 → 参数优化 → 定价分析 → 回测验证 → 输出报告

使用:
    # 命令行模式
    python strategies/workflow.py --spot 1706 --rsi 25 --hours 48

    # 交互模式
    python strategies/workflow.py --interactive

    # 测试模式 (昨天真实场景)
    python strategies/workflow.py --test
"""

import sys
import os
import json
import argparse
import math
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.unified_pipeline import UnifiedPipeline, OptionSpec
from models.market_regime import MarketRegimeHMM
from models.strategy_router import (
    StrategyRouter, MarketProfile, StrategyRecommendation, StrategyParameters
)
from models.strategy_optimizer import StrategyOptimizer, Leg
from models.risk_rules import RiskRuleEngine
from models.backtest_framework import BacktestEngine, generate_historical_scenarios


# ──────────────────────────────────────────────────────────
# QuantWorkflow
# ──────────────────────────────────────────────────────────

class QuantWorkflow:
    """端到端量化决策工作流"""

    def __init__(self, budget: float = 600.0, verbose: bool = True, fast_mode: bool = False):
        self.budget = budget
        self.verbose = verbose
        self.fast_mode = fast_mode
        self.regime_detector = MarketRegimeHMM()
        self.router = StrategyRouter()
        self.risk_engine = RiskRuleEngine()

    # ── Main Entry ────────────────────────────────────

    def run(self,
            spot: float,
            hours_to_expiry: float,
            option_chain: List[OptionSpec],
            rsi: Optional[float] = None,
            boll_position: Optional[str] = None,
            funding_rate: Optional[float] = None,
            price_history: Optional[np.ndarray] = None,
            ) -> Dict:
        """
        完整六步工作流。

        Returns:
            Dict with all results + text report + JSON data.
        """
        results = {}

        # Convert option_chain to dict format for router compatibility
        chain_dicts = self._chain_to_dicts(option_chain)

        # ─── Step 1: Market Assessment ───
        if self.verbose:
            print("\n" + "=" * 60)
            print("  STEP 1/6: 市场状态评估")
            print("=" * 60)

        # Detect regime from HMM
        regime_label = 'RANGE'
        regime_probs = {'RANGE': 0.5, 'TREND': 0.3, 'TURMOIL': 0.2}
        if price_history is not None and len(price_history) > 50:
            try:
                regime_result = self.regime_detector.update(
                    np.asarray(price_history[-100:], dtype=float)
                )
                regime_label = regime_result.get('regime_label', 'RANGE')
                regime_probs = regime_result.get('probabilities', regime_probs)
            except Exception:
                pass

        # Use the router's assess_market for comprehensive profile
        rsi_val = rsi if rsi is not None else 50.0
        boll_val = boll_position if boll_position else 'middle'
        funding_val = funding_rate if funding_rate is not None else 0.0
        # Trend strength: normalize RSI distance from 50 to 0-100
        trend_strength = min(100.0, abs(rsi_val - 50.0) * 2.0)

        market_profile = self.router.assess_market(
            spot=spot,
            iv_rank=self._estimate_iv_rank_from_chain(option_chain, spot),
            rsi=rsi_val,
            boll_position=boll_val,
            funding_rate=funding_val,
            regime=regime_label,
            trend_strength=trend_strength,
        )
        results['market_profile'] = market_profile

        if self.verbose:
            print(f"  {market_profile.summary()}")

        # ─── Step 2: Strategy Selection ───
        if self.verbose:
            print("\n" + "=" * 60)
            print("  STEP 2/6: 策略选择")
            print("=" * 60)

        recommendations = self.router.recommend(
            market_profile, chain_dicts, self.budget
        )
        results['strategy_recommendations'] = recommendations

        if self.verbose:
            if recommendations:
                top = recommendations[0]
                print(f"  推荐: {top.name} ({top.strategy_type}) "
                      f"适配度: {top.fit_score:.0f}/100")
                print(f"  理由: {top.rationale}")
                print(f"  前5候选:")
                for i, r in enumerate(recommendations[:5]):
                    print(f"    {i+1}. {r.name:20s} score={r.fit_score:.0f}  "
                          f"risk={r.risk_level}  type={r.strategy_type}")
            else:
                print("  ⚠️ 无策略推荐 (可能市场条件不适合交易)")

        # ─── Step 3: Parameter Optimization ───
        if self.verbose:
            print("\n" + "=" * 60)
            print("  STEP 3/6: 参数优化 + 风控")
            print("=" * 60)

        optimization = self._step3_optimize(
            recommendations, option_chain, market_profile, hours_to_expiry
        )
        results['optimization'] = optimization

        if self.verbose:
            best = optimization.get('best_strategy')
            if best:
                print(f"  最优策略: {best.get('type','N/A')}  "
                      f"成本=${best.get('cost',0):.2f}  "
                      f"Sharpe={best.get('sharpe',0):.3f}")
                print(f"  腿: {best.get('legs_str','N/A')}")
            risk = optimization.get('risk_check', {})
            print(f"  风控: {'✅通过' if risk.get('passed') else '❌拒绝'}  "
                  f"分数={risk.get('score','N/A')}/100")
            if risk.get('violations'):
                for v in risk['violations']:
                    print(f"    ⚠️ {v['rule']}")

        # ─── Step 4: Pricing & Greeks ───
        if self.verbose:
            print("\n" + "=" * 60)
            print("  STEP 4/6: 四引擎定价 + Greeks")
            print("=" * 60)

        pricing = self._step4_price_and_greeks(
            optimization, option_chain, spot, hours_to_expiry
        )
        results['pricing'] = pricing

        if self.verbose:
            greeks = pricing.get('greeks', {})
            print(f"  Δ={greeks.get('delta',0):+.4f}  "
                  f"Γ={greeks.get('gamma',0):+.6f}  "
                  f"Θ=${greeks.get('theta',0):+.2f}/天  "
                  f"Vega=${greeks.get('vega',0):+.2f}/1%IV")
            if pricing.get('pipeline'):
                top = pricing['pipeline'].get('top_trade')
                if top:
                    print(f"  四引擎共识: {top.get('consensus',0)}/4  "
                          f"AvgEV=${top.get('avg_ev',0):+.3f}")

        # ─── Step 5: Backtest ───
        if self.verbose:
            print("\n" + "=" * 60)
            print("  STEP 5/6: 回测验证")
            print("=" * 60)

        backtest = self._step5_backtest()
        results['backtest'] = backtest

        if self.verbose:
            s = backtest.get('summary', {})
            print(f"  情景数: {s.get('total_scenarios',0)}  "
                  f"胜率: {s.get('win_rate',0):.1%}  "
                  f"Top-pick准确率: {s.get('top_pick_accuracy',0):.1%}")
            bm = backtest.get('by_model', {})
            acc = bm.get('accuracy', {})
            print(f"  模型准确率: Bates={acc.get('bates',0):.1%}  "
                  f"Rough={acc.get('rough',0):.1%}  "
                  f"VG={acc.get('vg',0):.1%}  "
                  f"Consensus={acc.get('consensus',0):.1%}")

        # ─── Step 6: Report ───
        if self.verbose:
            print("\n" + "=" * 60)
            print("  STEP 6/6: 生成报告")
            print("=" * 60)

        report_text = self._step6_report(results)
        results['report'] = report_text
        results['json_summary'] = self._step6_json(results)

        print(report_text)

        return results

    # ── Step 3: Parameter Optimization ────────────────

    def _step3_optimize(self, recommendations: List[StrategyRecommendation],
                         option_chain: List[OptionSpec],
                         market_profile: MarketProfile,
                         hours_to_expiry: float) -> Dict:
        """Step 3: Use StrategyOptimizer to find best concrete strategy."""

        pipeline = UnifiedPipeline(
            spot=market_profile.spot,
            hours_to_expiry=hours_to_expiry,
            budget=self.budget,
        )
        optimizer = StrategyOptimizer(pipeline, budget=self.budget)

        # Search all strategy types
        try:
            all_strategies = optimizer.search(
                option_chain, max_combos=100, n_mc_paths=500
            )
        except Exception as e:
            if self.verbose:
                print(f"  ⚠️ Strategy search failed: {e}")
            all_strategies = []

        # If we have recommendations, prefer matching types
        best_strategy = None
        if recommendations and all_strategies:
            for rec in recommendations:
                if rec.strategy_type == 'sit_out':
                    continue
                # Map router strategy_type to optimizer strategy type
                opt_type = self._map_router_to_optimizer_type(rec.strategy_type)
                matching = [s for s in all_strategies if s.get('type') == opt_type]
                if matching:
                    best_strategy = matching[0]
                    break
            # Fallback to top overall
            if best_strategy is None:
                best_strategy = all_strategies[0]
        elif all_strategies:
            best_strategy = all_strategies[0]

        # Build risk-check position list
        risk_check = {'passed': True, 'score': 100, 'violations': [], 'warnings': []}
        if best_strategy:
            positions = self._legs_to_positions(best_strategy['legs'], pipeline)
            risk_check = self.risk_engine.check_position(
                positions,
                spot=market_profile.spot,
                hours_to_expiry=hours_to_expiry,
                budget=self.budget,
            )

        return {
            'best_strategy': best_strategy,
            'top_recommendation_type': (
                recommendations[0].strategy_type if recommendations else None
            ),
            'total_candidates': len(all_strategies),
            'top_3': all_strategies[:3],
            'risk_check': risk_check,
        }

    def _map_router_to_optimizer_type(self, router_type: str) -> str:
        """Map router strategy types to optimizer strategy types."""
        mapping = {
            'long_straddle': 'straddle',
            'long_strangle': 'strangle',
            'long_call': 'bull_call',
            'long_put': 'bear_put',
            'bull_call_spread': 'bull_call',
            'bear_put_spread': 'bear_put',
            'iron_condor': 'iron_condor',
            'butterfly': 'butterfly_call',
            'risk_reversal_bull': 'risk_rev_bull',
            'risk_reversal_bear': 'risk_rev_bear',
        }
        return mapping.get(router_type, router_type)

    def _legs_to_positions(self, legs: List[Leg],
                            pipeline: UnifiedPipeline) -> List[Dict]:
        """Convert strategy Leg objects to risk-check position dicts."""
        positions = []
        for leg in legs:
            try:
                iv = pipeline._implied_volatility(
                    pipeline.spot, leg.strike, pipeline.T, leg.ask, leg.opt_type
                )
            except Exception:
                iv = 0.50

            qty = abs(leg.quantity)
            cost = leg.ask * qty

            positions.append({
                'contract': leg.name,
                'type': leg.opt_type,
                'strike': leg.strike,
                'qty': qty,
                'entry_price': leg.ask,
                'cost': cost,
                'iv': round(iv * 100, 1),
            })
        return positions

    # ── Step 4: Pricing & Greeks ──────────────────────

    def _step4_price_and_greeks(self, optimization: Dict,
                                 option_chain: List[OptionSpec],
                                 spot: float, hours: float) -> Dict:
        """Step 4: 四引擎定价 + Greeks 计算."""
        best = optimization.get('best_strategy')

        pipeline_result = None
        greeks = {}
        mc_stats = {}

        # Run full pipeline analysis
        try:
            pipe = UnifiedPipeline(spot=spot, hours_to_expiry=hours, budget=self.budget)
            pipeline_result = pipe.analyze(
                option_chain,
                n_bates=500 if self.fast_mode else 1000,
                n_rough=300 if self.fast_mode else 500,
                n_vg=300 if self.fast_mode else 500,
                use_rl=False,
                use_signature=False,
            )
        except Exception as e:
            if self.verbose:
                print(f"  ⚠️ Pipeline analysis failed: {e}")
            pipeline_result = {'error': str(e)}

        # Compute Greeks
        if best and best.get('legs'):
            try:
                greeks = self._calculate_portfolio_greeks(
                    best['legs'], spot, hours
                )
            except Exception as e:
                if self.verbose:
                    print(f"  ⚠️ Greeks failed: {e}")

        # MC stats from optimizer
        if best:
            mc_stats = {
                'mc_win_rate': best.get('mc_win_rate', 0),
                'mc_avg_pnl': best.get('mc_avg_pnl', 0),
                'sharpe': best.get('sharpe', 0),
                'var95': best.get('var95', 0),
                'cvar95': best.get('cvar95', 0),
                'risk_reward': best.get('risk_reward', 0),
            }

        return {
            'pipeline': pipeline_result,
            'greeks': greeks,
            'monte_carlo': mc_stats,
        }

    def _calculate_portfolio_greeks(self, legs: List[Leg],
                                     spot: float, hours: float) -> Dict:
        """Calculate portfolio-level Black-Scholes Greeks."""
        from scipy.stats import norm

        T = hours / (365.25 * 24)
        r = 0.035

        total_delta = 0.0
        total_gamma = 0.0
        total_theta = 0.0
        total_vega = 0.0

        for leg in legs:
            K = leg.strike
            qty = leg.quantity
            opt_type = leg.opt_type

            try:
                pipe = UnifiedPipeline(spot, hours)
                iv = pipe._implied_volatility(spot, K, T, leg.ask, opt_type)
            except Exception:
                iv = 0.50

            if T <= 1e-9 or iv <= 1e-9:
                continue

            d1 = (math.log(max(spot / K, 1e-10)) + (r + iv**2 / 2) * T) / (
                iv * math.sqrt(T) + 1e-12
            )
            d2 = d1 - iv * math.sqrt(T)

            if opt_type.upper() == 'CALL':
                delta = norm.cdf(d1)
                theta_annual = (
                    -spot * norm.pdf(d1) * iv / (2 * math.sqrt(T))
                    - r * K * math.exp(-r * T) * norm.cdf(d2)
                )
            else:
                delta = norm.cdf(d1) - 1.0
                theta_annual = (
                    -spot * norm.pdf(d1) * iv / (2 * math.sqrt(T))
                    + r * K * math.exp(-r * T) * norm.cdf(-d2)
                )

            gamma = norm.pdf(d1) / (spot * iv * math.sqrt(T) + 1e-12)
            vega = spot * math.sqrt(T) * norm.pdf(d1) / 100.0
            theta_daily = theta_annual / 365.25

            total_delta += delta * qty
            total_gamma += gamma * qty
            total_theta += theta_daily * qty
            total_vega += vega * qty

        return {
            'delta': round(total_delta, 4),
            'gamma': round(total_gamma, 6),
            'theta': round(total_theta, 4),  # per day
            'vega': round(total_vega, 4),
        }

    # ── Step 5: Backtest ─────────────────────────────

    def _step5_backtest(self) -> Dict:
        """Step 5: 回测验证."""
        if self.fast_mode:
            if self.verbose:
                print("  ⏩ 快速模式: 跳过回测")
            return {'summary': {'total_scenarios': 0, 'note': 'skipped in fast mode'}}
        try:
            engine = BacktestEngine(budget=self.budget)
            scenarios = generate_historical_scenarios(3)
            results = engine.run(scenarios, verbose=self.verbose)
            return results
        except Exception as e:
            if self.verbose:
                print(f"  ⚠️ Backtest failed: {e}")
            return {'error': str(e), 'summary': {}}

    # ── Step 6: Reports ──────────────────────────────

    def _step6_report(self, results: Dict) -> str:
        """Generate human-readable text report."""
        profile = results.get('market_profile')
        recommendations = results.get('strategy_recommendations', [])
        optimization = results.get('optimization', {})
        pricing = results.get('pricing', {})
        backtest = results.get('backtest', {})

        top_rec = recommendations[0] if recommendations else None
        best = optimization.get('best_strategy', {})
        risk = optimization.get('risk_check', {})
        greeks = pricing.get('greeks', {})
        mc = pricing.get('monte_carlo', {})
        bt_summary = backtest.get('summary', {})
        bt_model = backtest.get('by_model', {})

        lines = []
        lines.append("=" * 60)
        lines.append("  ETH期权量化 — 策略决策报告")
        lines.append("=" * 60)
        lines.append(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"  Spot: ${profile.spot if profile else 'N/A'}")
        lines.append(f"  预算: ${self.budget:.0f}")
        lines.append("")

        # Market Profile
        if profile:
            lines.append("【市场画像】")
            lines.append(f"  {profile.summary()}")
            lines.append("")

        # Strategy Recommendation
        if top_rec:
            lines.append("【推荐策略】")
            lines.append(f"  策略: {top_rec.name} ({top_rec.strategy_type})")
            lines.append(f"  适配度: {top_rec.fit_score:.0f}/100")
            lines.append(f"  风险等级: {top_rec.risk_level}")
            lines.append(f"  理由: {top_rec.rationale}")
            if top_rec.suggested_strikes:
                lines.append(f"  建议行权价: {', '.join(top_rec.suggested_strikes)}")
            lines.append("")

        # Execution Details
        if best and best.get('legs'):
            if top_rec and top_rec.strategy_type == 'sit_out':
                lines.append("【⚠️ 当前不建议交易】")
                lines.append(f"  路由建议: 空仓观望 (适配度: {top_rec.fit_score:.0f}/100)")
                lines.append(f"  原因: {top_rec.rationale}")
                lines.append(f"  以下为优化器发现的最优数学策略 (仅供参考):")
                lines.append("")
            lines.append("【具体执行】")
            for leg in best['legs']:
                side = '买' if leg.quantity > 0 else '卖'
                lines.append(f"  {leg.name}: {side} {abs(leg.quantity)}张 @ ${leg.ask:.2f}")
            lines.append(f"  总成本/收入: ${best.get('cost',0):.2f}")
            breakeven = best.get('breakeven', [])
            if breakeven:
                lines.append(f"  盈亏平衡: {breakeven}")
            mp = best.get('max_profit', 0)
            lines.append(f"  最大利润: {'无限' if mp == float('inf') else f'${mp:.2f}'}")
            lines.append(f"  最大亏损: ${best.get('max_loss',0):.2f}")
            lines.append("")

        # Greeks
        if greeks:
            lines.append("【Greeks分析】")
            lines.append(f"  组合Delta: {greeks.get('delta',0):+.4f}")
            lines.append(f"  组合Gamma: {greeks.get('gamma',0):+.6f}")
            lines.append(f"  组合Theta: ${greeks.get('theta',0):+.4f}/天")
            lines.append(f"  组合Vega:  ${greeks.get('vega',0):+.4f}/1%IV")
            lines.append("")

        # Monte Carlo
        if mc:
            lines.append("【MC模拟 (2x退出策略)】")
            lines.append(f"  胜率:       {mc.get('mc_win_rate',0)*100:.1f}%")
            lines.append(f"  期望收益:   ${mc.get('mc_avg_pnl',0):+.2f}")
            lines.append(f"  Sharpe:     {mc.get('sharpe',0):.3f}")
            lines.append(f"  VaR 95%:    ${mc.get('var95',0):+.2f}")
            lines.append(f"  CVaR 95%:   ${mc.get('cvar95',0):+.2f}")
            rr = mc.get('risk_reward', 0)
            lines.append(f"  风险收益比: {'∞' if rr == float('inf') else f'{rr:.2f}'}")
            lines.append("")

        # Risk Check
        if risk:
            lines.append("【风控检查 (8条规则)】")
            lines.append(f"  通过: {'✅' if risk.get('passed') else '❌ 拒绝'}")
            lines.append(f"  合规分数: {risk.get('score','N/A')}/100")
            for v in risk.get('violations', []):
                lines.append(f"  ⚠️ [{v.get('severity','')}] {v.get('rule','')}: {v.get('detail','')}")
            for w in risk.get('warnings', []):
                lines.append(f"  ⚡ [{w.get('severity','')}] {w.get('rule','')}: {w.get('detail','')}")
            lines.append("")

        # Backtest
        if bt_summary:
            lines.append("【回测验证 (20情景)】")
            lines.append(f"  测试情景: {bt_summary.get('total_scenarios',0)}")
            lines.append(f"  历史胜率: {bt_summary.get('win_rate',0)*100:.1f}%")
            lines.append(f"  Top-pick准确率: {bt_summary.get('top_pick_accuracy',0)*100:.1f}%")
            lines.append(f"  平均PnL: ${bt_summary.get('avg_pnl_per_trade',0):+.2f}")

            bm_acc = bt_model.get('accuracy', {})
            if bm_acc:
                lines.append(f"  模型准确率: Bates={bm_acc.get('bates',0)*100:.1f}% "
                             f"Rough={bm_acc.get('rough',0)*100:.1f}% "
                             f"VG={bm_acc.get('vg',0)*100:.1f}% "
                             f"Consensus={bm_acc.get('consensus',0)*100:.1f}%")

            ev_bias = bt_model.get('ev_bias', {})
            if ev_bias:
                lines.append(f"  EV校准偏差: Bates={ev_bias.get('bates',0):+.3f} "
                             f"Rough={ev_bias.get('rough',0):+.3f} "
                             f"VG={ev_bias.get('vg',0):+.3f}")
            lines.append("")

        lines.append("=" * 60)
        return '\n'.join(lines)

    def _step6_json(self, results: Dict) -> Dict:
        """Generate JSON summary for dashboard."""
        profile = results.get('market_profile')
        recommendations = results.get('strategy_recommendations', [])
        optimization = results.get('optimization', {})
        pricing = results.get('pricing', {})
        backtest = results.get('backtest', {})

        top_rec = recommendations[0] if recommendations else None
        best = optimization.get('best_strategy', {})
        risk = optimization.get('risk_check', {})
        greeks = pricing.get('greeks', {})
        mc = pricing.get('monte_carlo', {})

        # Simplify legs for JSON
        legs_json = []
        if best and best.get('legs'):
            for leg in best['legs']:
                legs_json.append({
                    'contract': leg.name,
                    'type': leg.opt_type,
                    'strike': leg.strike,
                    'action': 'buy' if leg.quantity > 0 else 'sell',
                    'quantity': abs(leg.quantity),
                    'price': leg.ask,
                    'cost': round(leg.ask * abs(leg.quantity), 2),
                })

        return {
            'timestamp': datetime.now().isoformat(),
            'spot': profile.spot if profile else None,
            'budget': self.budget,
            'market_profile': ({
                'volatility_regime': profile.volatility_regime,
                'direction': profile.direction,
                'trend_strength': profile.trend_strength,
                'gamma_opportunity': profile.gamma_opportunity,
                'theta_risk': profile.theta_risk,
                'regime': profile.regime,
                'iv_rank': profile.iv_rank,
                'trade_confidence': profile.trade_confidence,
            } if profile else {}),
            'recommended_strategy': ({
                'name': top_rec.name,
                'type': top_rec.strategy_type,
                'fit_score': top_rec.fit_score,
                'rationale': top_rec.rationale,
                'risk_level': top_rec.risk_level,
                'suggested_strikes': top_rec.suggested_strikes,
            } if top_rec else None),
            'execution': {
                'legs': legs_json,
                'total_cost': best.get('cost'),
                'breakeven': best.get('breakeven', []),
                'max_profit': ('inf' if best.get('max_profit') == float('inf')
                               else best.get('max_profit')),
                'max_loss': best.get('max_loss'),
            },
            'greeks': greeks,
            'monte_carlo': {
                'win_rate': mc.get('mc_win_rate'),
                'ev': mc.get('mc_avg_pnl'),
                'sharpe': mc.get('sharpe'),
                'var95': mc.get('var95'),
                'cvar95': mc.get('cvar95'),
            },
            'risk_check': {
                'passed': risk.get('passed'),
                'score': risk.get('score'),
                'violation_count': len(risk.get('violations', [])),
                'warning_count': len(risk.get('warnings', [])),
            },
            'backtest': backtest.get('summary', {}),
        }

    # ── Helpers ──────────────────────────────────────

    @staticmethod
    def _chain_to_dicts(chain: List[OptionSpec]) -> List[Dict]:
        """Convert OptionSpec list to dict list for router compatibility."""
        return [
            {
                'strike': o.strike,
                'type': o.opt_type,
                'ask': o.ask,
                'bid': o.ask * 0.85,
                'oi': o.oi,
                'name': o.name,
            }
            for o in chain
        ]

    @staticmethod
    def _estimate_iv_rank_from_chain(chain: List[OptionSpec], spot: float) -> float:
        """Estimate IV rank from option chain."""
        T = 48 / (365.25 * 24)
        pipe = UnifiedPipeline(spot, 48)

        atm_iv = 0.50
        min_dist = float('inf')
        for opt in chain:
            if opt.ask <= 0.5:
                continue
            dist = abs(opt.strike - spot) / spot
            if dist < min_dist:
                try:
                    iv = pipe._implied_volatility(spot, opt.strike, T, opt.ask, opt.opt_type)
                    atm_iv = iv
                    min_dist = dist
                except Exception:
                    pass

        # Sigmoid-based rank (crypto mean ~60%, std ~20%)
        mean_iv, std_iv = 0.60, 0.20
        z = (atm_iv - mean_iv) / max(std_iv, 1e-9)
        rank = 1.0 / (1.0 + math.exp(z * 3)) * 100
        return round(rank, 1)


# ──────────────────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────────────────

def build_sample_chain(spot: float, hours: float) -> List[OptionSpec]:
    """Build a sample option chain for testing."""
    np.random.seed(42)
    strike_deltas = [-150, -100, -75, -50, -25, 0, 25, 50, 75, 100, 150]
    chain = []
    T = hours / (365.25 * 24)
    base_iv = 0.65

    for d in strike_deltas:
        K = round(spot + d, 0)
        for opt_type in ['CALL', 'PUT']:
            intrinsic = max(K - spot, 0) if opt_type == 'PUT' else max(spot - K, 0)
            dist = abs(K - spot) / spot
            iv = base_iv + 0.15 * dist + np.random.normal(0, 0.03)
            time_val = iv * math.sqrt(T) * spot * math.exp(-2.0 * dist) * 0.4
            ask = round(max(intrinsic + time_val, 2.0), 2)
            chain.append(OptionSpec(
                name=f'{int(K)}-{opt_type[0]}',
                opt_type=opt_type,
                strike=K,
                ask=ask,
                oi=int(np.random.randint(10, 500)),
            ))
    return chain


def main():
    parser = argparse.ArgumentParser(
        description='ETH期权量化 — 端到端决策工作流',
        epilog="示例: python strategies/workflow.py --spot 1706 --rsi 25 --hours 48",
    )
    parser.add_argument('--spot', type=float, help='ETH spot price')
    parser.add_argument('--rsi', type=float, default=None, help='RSI(14) value')
    parser.add_argument('--hours', type=float, default=48, help='Hours to expiry')
    parser.add_argument('--budget', type=float, default=600, help='Budget in USD')
    parser.add_argument('--boll', type=str, default=None,
                        choices=['above_upper', 'middle', 'below_lower'],
                        help='Bollinger Band position')
    parser.add_argument('--funding', type=float, default=None, help='Funding rate')
    parser.add_argument('--data', type=str, default=None, help='Option chain JSON file')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    parser.add_argument('--output', type=str, default=None, help='Output JSON path')
    parser.add_argument('--quiet', action='store_true', help='Suppress verbose output')

    args = parser.parse_args()

    # Interactive mode
    if args.interactive:
        print("\n" + "=" * 60)
        print("  ETH期权量化 — 交互模式")
        print("=" * 60)
        try:
            spot = float(input("  ETH Spot: $"))
        except (EOFError, ValueError):
            spot = 1706.0
        try:
            rsi_str = input("  RSI(14) [enter=skip]: ").strip()
            rsi = float(rsi_str) if rsi_str else None
        except (EOFError, ValueError):
            rsi = None
        try:
            hours_str = input("  距到期小时 [48]: ").strip()
            hours = float(hours_str) if hours_str else 48
        except (EOFError, ValueError):
            hours = 48
        budget = args.budget
    else:
        spot = args.spot
        rsi = args.rsi
        hours = args.hours
        budget = args.budget
        if spot is None:
            print("错误: 需要 --spot 参数或 --interactive")
            sys.exit(1)

    # Load option chain
    option_chain = None
    if args.data:
        try:
            with open(args.data, 'r') as f:
                raw = json.load(f)
            option_chain = []
            for item in raw:
                option_chain.append(OptionSpec(
                    name=item.get('name', f"{item['strike']}-{item['type'][0]}"),
                    opt_type=item.get('type', item.get('opt_type', 'CALL')),
                    strike=item['strike'],
                    ask=item.get('ask', item.get('price', 0)),
                    oi=item.get('oi', item.get('open_interest', 0)),
                ))
            print(f"从 {args.data} 加载 {len(option_chain)} 条期权")
        except Exception as e:
            print(f"加载期权链失败: {e}")

    if option_chain is None:
        option_chain = build_sample_chain(spot, hours)
        print(f"生成模拟期权链: {len(option_chain)} 条")

    # Price history
    np.random.seed(123)
    price_history = np.cumsum(np.random.randn(200) * 15) + spot - 100

    # Run workflow
    wf = QuantWorkflow(budget=budget, verbose=not args.quiet)
    results = wf.run(
        spot=spot,
        hours_to_expiry=hours,
        option_chain=option_chain,
        rsi=rsi,
        boll_position=args.boll or 'middle',
        funding_rate=args.funding or 0.0,
        price_history=price_history,
    )

    # Save output
    output_dir = Path(__file__).resolve().parent.parent / '.cluster' / 'eth-options-live'
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = args.output or str(output_dir / 'workflow_result.json')
    with open(json_path, 'w') as f:
        json.dump(results.get('json_summary', {}), f, indent=2,
                  ensure_ascii=False, default=str)
    print(f"\nJSON结果: {json_path}")

    report_path = str(output_dir / 'workflow_report.txt')
    with open(report_path, 'w') as f:
        f.write(results.get('report', ''))
    print(f"文本报告: {report_path}")

    return results


# ──────────────────────────────────────────────────────────
# Direct Test (昨天真实场景)
# ──────────────────────────────────────────────────────────

def run_test():
    """用昨天的真实场景跑一遍完整工作流。"""
    print("=" * 60)
    print("  ETH期权量化工作流 — 真实场景测试")
    print("  日期: 2026-07-08 | ETH ~$1706 | 48h to expiry")
    print("=" * 60)

    wf = QuantWorkflow(budget=600, verbose=True, fast_mode=True)

    chain = [
        OptionSpec('1750-C', 'CALL', 1750, 9.80, 0),
        OptionSpec('1775-C', 'CALL', 1775, 2.00, 0),
        OptionSpec('1725-C', 'CALL', 1725, 18.20, 0),
        OptionSpec('1800-C', 'CALL', 1800, 1.40, 0),
        OptionSpec('1700-P', 'PUT', 1700, 9.80, 0),
        OptionSpec('1725-P', 'PUT', 1725, 15.80, 0),
        OptionSpec('1750-P', 'PUT', 1750, 29.00, 0),
        OptionSpec('1675-P', 'PUT', 1675, 3.20, 0),
    ]

    np.random.seed(42)
    price_history = np.cumsum(np.random.randn(100) * 20) + 1730

    result = wf.run(
        spot=1706,
        hours_to_expiry=48,
        option_chain=chain,
        rsi=25,
        boll_position='below_lower',
        funding_rate=0.01,
        price_history=price_history,
    )
    return result


if __name__ == '__main__':
    if '--test' in sys.argv:
        run_test()
    else:
        main()
