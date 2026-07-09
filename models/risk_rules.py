"""
Position Risk Rule Engine
==========================
Structural risk checks to prevent position imbalance disasters.

Rules enforced:
  1. Single-leg concentration limit (CRITICAL): each contract cost <= 40% of total
  2. Breakeven distance (CRITICAL): <6h expiry <= spot*1.5%; else <= spot*3%
  3. IV upper bound (WARNING): bought IV > 120%
  4. Delta exposure (WARNING): |net delta| > 0.3 flagged as "directional bet"
  5. Theta decay (WARNING): <4h expiry, hourly theta > 20% of total cost
  6. Gamma symmetry (INFO): OTM CALL/PUT gamma ratio should be 0.5-2.0
  7. Total position limit (CRITICAL): total cost <= budget
  8. Time constraint (CRITICAL): <2h to expiry, reject opening

Usage:
    engine = RiskRuleEngine()
    result = engine.check_position(positions, spot=1706, hours_to_expiry=10.5, budget=600)
"""

import json
import math
from typing import List, Dict, Optional, Tuple
from scipy.stats import norm as sp_norm


class RiskRuleEngine:
    """Structural risk rule checker for options positions."""

    def __init__(self,
                 max_single_leg_pct: float = 40.0,
                 max_iv_for_buy: float = 120.0,
                 max_be_distance_pct: float = 2.0,
                 max_be_distance_pct_short: float = 1.5,
                 short_expiry_hours: float = 6.0,
                 min_hours_for_long: float = 2.0,
                 max_net_delta: float = 0.3,
                 max_theta_decay_pct_per_hour: float = 20.0,
                 theta_warning_hours: float = 4.0,
                 gamma_symmetry_min: float = 0.5,
                 gamma_symmetry_max: float = 2.0):
        """
        Args:
            max_single_leg_pct: Max % of total cost a single leg can consume
            max_iv_for_buy: IV (%) threshold above which a warning fires
            max_be_distance_pct: Max breakeven distance as % of spot (non-short-expiry)
            max_be_distance_pct_short: Max BE distance for short-expiry (< short_expiry_hours)
            short_expiry_hours: Threshold (hours) below which "short expiry" rules apply
            min_hours_for_long: Minimum hours to expiry; reject if less
            max_net_delta: Net portfolio delta threshold for directional flag
            max_theta_decay_pct_per_hour: Max hourly theta decay as % of total cost
            theta_warning_hours: Expiry threshold for theta decay warning
            gamma_symmetry_min/max: Acceptable OTM CALL/PUT gamma ratio range
        """
        self.max_single_leg_pct = max_single_leg_pct
        self.max_iv_for_buy = max_iv_for_buy
        self.max_be_distance_pct = max_be_distance_pct
        self.max_be_distance_pct_short = max_be_distance_pct_short
        self.short_expiry_hours = short_expiry_hours
        self.min_hours_for_long = min_hours_for_long
        self.max_net_delta = max_net_delta
        self.max_theta_decay_pct_per_hour = max_theta_decay_pct_per_hour
        self.theta_warning_hours = theta_warning_hours
        self.gamma_symmetry_min = gamma_symmetry_min
        self.gamma_symmetry_max = gamma_symmetry_max

    # ------------------------------------------------------------------
    # Greeks helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _bs_d1(S: float, K: float, T: float, sigma: float, r: float = 0.035) -> float:
        if T <= 1e-9 or sigma <= 1e-9:
            return 1e6 if S > K else -1e6
        return (math.log(max(S / K, 1e-10)) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))

    @staticmethod
    def _bs_delta(S: float, K: float, T: float, sigma: float, opt_type: str,
                  r: float = 0.035) -> float:
        d1 = RiskRuleEngine._bs_d1(S, K, T, sigma, r)
        if opt_type.upper() == 'CALL':
            return sp_norm.cdf(d1)
        else:
            return sp_norm.cdf(d1) - 1.0

    @staticmethod
    def _bs_gamma(S: float, K: float, T: float, sigma: float, r: float = 0.035) -> float:
        d1 = RiskRuleEngine._bs_d1(S, K, T, sigma, r)
        denom = S * sigma * math.sqrt(T)
        if denom <= 1e-12:
            return 0.0
        return sp_norm.pdf(d1) / denom

    @staticmethod
    def _bs_theta(S: float, K: float, T: float, sigma: float, opt_type: str,
                  r: float = 0.035) -> float:
        """BS theta per year (negative for long positions)."""
        d1 = RiskRuleEngine._bs_d1(S, K, T, sigma, r)
        d2 = d1 - sigma * math.sqrt(T)
        nd1_pdf = sp_norm.pdf(d1)
        sqrt_T = math.sqrt(T)
        term1 = -(S * nd1_pdf * sigma) / (2 * sqrt_T + 1e-12)
        if opt_type.upper() == 'CALL':
            term2 = -r * K * math.exp(-r * T) * sp_norm.cdf(d2)
        else:
            term2 = r * K * math.exp(-r * T) * sp_norm.cdf(-d2)
        return term1 + term2  # per year

    # ------------------------------------------------------------------
    # Rule checks
    # ------------------------------------------------------------------

    def _rule_single_leg_limit(self, positions: List[Dict], total_cost: float) -> List[Dict]:
        """Rule 1: Single leg cost <= max_single_leg_pct% of total."""
        violations = []
        for pos in positions:
            pct = (pos['cost'] / total_cost * 100) if total_cost > 0 else 100
            if pct > self.max_single_leg_pct:
                violations.append({
                    'rule': '单腿仓位超限',
                    'contract': pos.get('contract', pos.get('name', '?')),
                    'current': round(pct, 1),
                    'limit': self.max_single_leg_pct,
                    'unit': '%',
                    'severity': 'CRITICAL',
                    'detail': f"{pos.get('contract','')} 占比 {pct:.1f}% > {self.max_single_leg_pct}%"
                })
        return violations

    def _rule_be_distance(self, positions: List[Dict], spot: float,
                          hours: float) -> List[Dict]:
        """Rule 2: Breakeven distance check."""
        violations = []
        is_short = hours < self.short_expiry_hours
        limit = self.max_be_distance_pct_short if is_short else self.max_be_distance_pct

        for pos in positions:
            strike = pos['strike']
            entry = pos.get('entry_price', pos.get('cost', 0) / max(pos.get('qty', 1), 0.001))
            opt_type = pos.get('type', 'CALL').upper()

            if opt_type == 'CALL':
                be = strike + entry
                dist_pct = (be - spot) / spot * 100
            else:
                be = strike - entry
                dist_pct = (spot - be) / spot * 100

            if dist_pct > limit:
                violations.append({
                    'rule': '盈亏平衡距离超限',
                    'contract': pos.get('contract', pos.get('name', '?')),
                    'current': round(dist_pct, 2),
                    'limit': limit,
                    'unit': '%',
                    'severity': 'CRITICAL',
                    'is_short_expiry': is_short,
                    'be_price': round(be, 2),
                    'detail': f"BE距离 {dist_pct:.1f}% > {limit}%{' (末日期权)' if is_short else ''}"
                })
        return violations

    def _rule_iv_limit(self, positions: List[Dict], spot: float, hours: float) -> List[Dict]:
        """Rule 3: IV upper bound warning."""
        warnings = []
        T = hours / (365.25 * 24)
        for pos in positions:
            iv = pos.get('iv', 0)  # IV in percent (e.g., 109.4 means 109.4%)
            if iv > self.max_iv_for_buy:
                warnings.append({
                    'rule': 'IV过高',
                    'contract': pos.get('contract', pos.get('name', '?')),
                    'current': round(iv, 1),
                    'limit': self.max_iv_for_buy,
                    'unit': '%',
                    'severity': 'WARNING',
                    'detail': f"买入IV {iv:.1f}% > {self.max_iv_for_buy}%"
                })
        return warnings

    def _rule_delta_exposure(self, positions: List[Dict], spot: float,
                             hours: float, total_cost: float) -> List[Dict]:
        """Rule 4: Net Delta exposure check."""
        T = hours / (365.25 * 24)
        net_delta = 0.0

        for pos in positions:
            sigma = pos.get('iv', 50) / 100.0  # convert % to decimal
            qty = pos.get('qty', 0)
            strike = pos['strike']
            opt_type = pos.get('type', 'CALL')
            delta_i = self._bs_delta(spot, strike, T, sigma, opt_type)
            net_delta += qty * delta_i

        # Normalize: net delta in underlying units per unit of cost
        # |net_delta| > max_net_delta → directional bet flag
        warnings = []
        if abs(net_delta) > self.max_net_delta:
            direction = "看涨方向性" if net_delta > 0 else "看跌方向性"
            warnings.append({
                'rule': 'Delta暴露-方向性赌注',
                'current': round(net_delta, 4),
                'limit': self.max_net_delta,
                'unit': 'Δ',
                'severity': 'WARNING',
                'direction': direction,
                'detail': f"净Delta={net_delta:.3f} > {self.max_net_delta}，组合实为'{direction}'而非波动率交易"
            })
        return warnings

    def _rule_theta_decay(self, positions: List[Dict], spot: float, hours: float,
                          total_cost: float) -> List[Dict]:
        """Rule 5: Theta decay warning for short-expiry positions."""
        if hours >= self.theta_warning_hours:
            return []

        T = hours / (365.25 * 24)
        total_theta_per_year = 0.0

        for pos in positions:
            sigma = pos.get('iv', 50) / 100.0
            qty = pos.get('qty', 0)
            strike = pos['strike']
            opt_type = pos.get('type', 'CALL')
            theta_i = self._bs_theta(spot, strike, T, sigma, opt_type)
            total_theta_per_year += qty * theta_i

        # Convert annual theta to hourly (negative = losing money)
        theta_per_hour = -total_theta_per_year / (365.25 * 24)  # positive = decay loss
        theta_pct_per_hour = (theta_per_hour / total_cost * 100) if total_cost > 0 else 0

        warnings = []
        if theta_pct_per_hour > self.max_theta_decay_pct_per_hour:
            warnings.append({
                'rule': 'Theta衰减过快',
                'current': round(theta_pct_per_hour, 2),
                'limit': self.max_theta_decay_pct_per_hour,
                'unit': '%/h',
                'severity': 'WARNING',
                'total_cost': round(total_cost, 2),
                'theta_per_hour': round(theta_per_hour, 2),
                'detail': f"末日期权 Theta 衰减 {theta_pct_per_hour:.1f}%/h > {self.max_theta_decay_pct_per_hour}%/h"
            })
        return warnings

    def _rule_gamma_symmetry(self, positions: List[Dict], spot: float,
                             hours: float) -> List[Dict]:
        """Rule 6: OTM CALL vs OTM PUT gamma symmetry."""
        T = hours / (365.25 * 24)
        otm_call_gamma = 0.0
        otm_put_gamma = 0.0
        otm_call_names = []
        otm_put_names = []

        for pos in positions:
            sigma = pos.get('iv', 50) / 100.0
            qty = pos.get('qty', 0)
            strike = pos['strike']
            opt_type = pos.get('type', 'CALL').upper()
            name = pos.get('contract', pos.get('name', '?'))

            gamma_i = self._bs_gamma(spot, strike, T, sigma)
            total_gamma = qty * gamma_i

            if opt_type == 'CALL' and strike > spot:
                otm_call_gamma += total_gamma
                otm_call_names.append(name)
            elif opt_type == 'PUT' and strike < spot:
                otm_put_gamma += total_gamma
                otm_put_names.append(name)

        infos = []
        if otm_call_gamma > 0 and otm_put_gamma > 0:
            ratio = otm_call_gamma / otm_put_gamma
            if ratio < self.gamma_symmetry_min or ratio > self.gamma_symmetry_max:
                infos.append({
                    'rule': 'Gamma不对称',
                    'current': round(ratio, 2),
                    'limit': f"{self.gamma_symmetry_min}-{self.gamma_symmetry_max}",
                    'unit': 'ratio',
                    'severity': 'INFO',
                    'otm_call_gamma': round(otm_call_gamma, 6),
                    'otm_put_gamma': round(otm_put_gamma, 6),
                    'otm_calls': otm_call_names,
                    'otm_puts': otm_put_names,
                    'detail': f"OTM CALL/PUT Gamma 比={ratio:.2f}，不对称风险"
                })
        elif otm_call_gamma > 0 and otm_put_gamma == 0:
            infos.append({
                'rule': 'Gamma不对称',
                'current': float('inf'),
                'limit': f"{self.gamma_symmetry_min}-{self.gamma_symmetry_max}",
                'unit': 'ratio',
                'severity': 'INFO',
                'otm_call_gamma': round(otm_call_gamma, 6),
                'otm_put_gamma': 0,
                'otm_calls': otm_call_names,
                'otm_puts': [],
                'detail': '仅有 OTM CALL 无 OTM PUT 对冲，Gamma 完全不对称'
            })
        elif otm_put_gamma > 0 and otm_call_gamma == 0:
            infos.append({
                'rule': 'Gamma不对称',
                'current': 0.0,
                'limit': f"{self.gamma_symmetry_min}-{self.gamma_symmetry_max}",
                'unit': 'ratio',
                'severity': 'INFO',
                'otm_call_gamma': 0,
                'otm_put_gamma': round(otm_put_gamma, 6),
                'otm_calls': [],
                'otm_puts': otm_put_names,
                'detail': '仅有 OTM PUT 无 OTM CALL 对冲，Gamma 完全不对称'
            })

        return infos

    def _rule_total_budget(self, positions: List[Dict], budget: float) -> List[Dict]:
        """Rule 7: Total cost <= budget."""
        total_cost = sum(p.get('cost', 0) for p in positions)
        violations = []
        if budget > 0 and total_cost > budget:
            violations.append({
                'rule': '总仓位超预算',
                'current': round(total_cost, 2),
                'limit': round(budget, 2),
                'unit': '$',
                'severity': 'CRITICAL',
                'detail': f"总成本 ${total_cost:.2f} > 预算 ${budget:.2f}"
            })
        return violations

    def _rule_time_constraint(self, hours: float) -> List[Dict]:
        """Rule 8: Minimum time to expiry."""
        violations = []
        if hours < self.min_hours_for_long:
            violations.append({
                'rule': '时间约束-距到期过近',
                'current': round(hours, 2),
                'limit': self.min_hours_for_long,
                'unit': 'h',
                'severity': 'CRITICAL',
                'detail': f"距到期 {hours:.1f}h < {self.min_hours_for_long}h，拒绝开仓"
            })
        return violations

    # ------------------------------------------------------------------
    # Main check
    # ------------------------------------------------------------------

    def check_position(self, positions: List[Dict], spot: float,
                       hours_to_expiry: float, budget: float = 0.0) -> Dict:
        """
        Run all risk rules against a proposed position set.

        Args:
            positions: List of position dicts, each with:
                contract (str), type ('CALL'/'PUT'), strike (float),
                qty (float), entry_price (float), cost (float), iv (float, %).
            spot: Current underlying spot price.
            hours_to_expiry: Hours until expiry.
            budget: Maximum budget in USD (0 = no budget check).

        Returns:
            {
                'passed': bool,
                'violations': [{'rule', 'current', 'limit', 'severity', 'detail'}, ...],
                'warnings': [...],
                'infos': [...],
                'score': int (0-100),
                'recommendation': str,
                'summary': str,
            }
        """
        total_cost = sum(p.get('cost', 0) for p in positions)
        T = hours_to_expiry / (365.25 * 24)

        all_violations = []
        all_warnings = []
        all_infos = []

        # Rule 1: Single-leg limit
        all_violations.extend(
            self._rule_single_leg_limit(positions, total_cost))

        # Rule 2: BE distance
        all_violations.extend(
            self._rule_be_distance(positions, spot, hours_to_expiry))

        # Rule 3: IV limit
        all_warnings.extend(
            self._rule_iv_limit(positions, spot, hours_to_expiry))

        # Rule 4: Delta exposure
        all_warnings.extend(
            self._rule_delta_exposure(positions, spot, hours_to_expiry, total_cost))

        # Rule 5: Theta decay
        all_warnings.extend(
            self._rule_theta_decay(positions, spot, hours_to_expiry, total_cost))

        # Rule 6: Gamma symmetry
        all_infos.extend(
            self._rule_gamma_symmetry(positions, spot, hours_to_expiry))

        # Rule 7: Total budget
        if budget > 0:
            all_violations.extend(
                self._rule_total_budget(positions, budget))

        # Rule 8: Time constraint
        all_violations.extend(
            self._rule_time_constraint(hours_to_expiry))

        # --- Scoring ---
        n_critical = sum(1 for v in all_violations if v['severity'] == 'CRITICAL')
        n_warnings = len(all_warnings)
        n_infos = len(all_infos)

        # Base 100, deduct per violation
        deductions = n_critical * 30 + n_warnings * 10 + n_infos * 2
        score = max(0, 100 - deductions)

        # --- Recommendation ---
        has_critical = n_critical > 0
        has_warning = n_warnings > 0
        has_info = n_infos > 0

        violations_and_warnings = all_violations + all_warnings
        if has_critical:
            recommendation = '拒绝'
        elif has_warning:
            recommendation = '修改后通过'
        else:
            recommendation = '通过'

        # --- Summary ---
        summary_parts = []
        if has_critical:
            summary_parts.append(f"{n_critical} 条 CRITICAL 违规")
        if has_warning:
            summary_parts.append(f"{n_warnings} 条 WARNING")
        if has_info:
            summary_parts.append(f"{n_infos} 条 INFO")
        if not summary_parts:
            summary_parts.append("全部规则通过 ✓")

        summary = f"风控检查: {', '.join(summary_parts)} | 得分: {score}/100 | {recommendation}"

        return {
            'passed': not has_critical,
            'violations': all_violations,
            'warnings': all_warnings,
            'infos': all_infos,
            'score': score,
            'recommendation': recommendation,
            'summary': summary,
            'position_summary': {
                'total_cost': round(total_cost, 2),
                'n_positions': len(positions),
                'spot': spot,
                'hours_to_expiry': hours_to_expiry,
                'T_years': round(T, 6),
                'budget': budget if budget > 0 else None,
            }
        }

    # ------------------------------------------------------------------
    # Fix suggestions
    # ------------------------------------------------------------------

    def suggest_fix(self, positions: List[Dict], spot: float,
                    hours: float, budget: float) -> List[str]:
        """
        Suggest concrete fixes for violated rules.

        Returns a list of actionable suggestion strings.
        """
        result = self.check_position(positions, spot, hours, budget)
        suggestions = []

        critical_rules = {v['rule'] for v in result['violations']}
        warning_rules = {w['rule'] for w in result['warnings']}
        info_rules = {i['rule'] for i in result['infos']}

        total_cost = sum(p.get('cost', 0) for p in positions)

        if '单腿仓位超限' in critical_rules:
            max_cost = total_cost * self.max_single_leg_pct / 100
            suggestions.append(
                f"🎯 单腿仓位超限: 每合约成本应 ≤ ${max_cost:.2f} "
                f"({self.max_single_leg_pct}% × ${total_cost:.2f})。"
                f"减少重仓合约数量或增加其他腿以达到平衡。"
            )

        if '盈亏平衡距离超限' in critical_rules:
            is_short = hours < self.short_expiry_hours
            limit = self.max_be_distance_pct_short if is_short else self.max_be_distance_pct
            suggestions.append(
                f"🎯 盈亏平衡距离过远: 选择更接近平值的合约，"
                f"确保 BE 距离 ≤ 现价×{limit}%。"
                f"{'末日期权要求更严格（' + str(self.max_be_distance_pct_short) + '%）。' if is_short else ''}"
            )

        if '总仓位超预算' in critical_rules:
            suggestions.append(
                f"🎯 总仓位超预算: 当前总成本 ${total_cost:.2f} > 预算 ${budget:.2f}。"
                f"减少合约数量或选择更便宜的合约。"
            )

        if '时间约束-距到期过近' in critical_rules:
            suggestions.append(
                f"🎯 距到期过近 ({hours:.1f}h < {self.min_hours_for_long}h): "
                f"拒绝开仓，等待下一个到期周期。"
            )

        if 'IV过高' in warning_rules:
            suggestions.append(
                f"⚠️ IV 过高: 考虑卖出高 IV 期权而非买入，或等待 IV 回落。"
                f"当前买入 IV > {self.max_iv_for_buy}%，盈亏平衡难度大。"
            )

        if 'Delta暴露-方向性赌注' in warning_rules:
            suggestions.append(
                f"⚠️ 组合实为方向性赌注: 添加反向期权头寸以降低净 Delta，"
                f"或诚实地将策略更名为'方向性交易'而非'波动率交易'。"
            )

        if 'Theta衰减过快' in warning_rules:
            suggestions.append(
                f"⚠️ Theta 衰减过快: 考虑提前平仓或选择更远到期日的合约。"
                f"末日期权(<{self.theta_warning_hours}h) Theta 衰减可能迅速侵蚀本金。"
            )

        if 'Gamma不对称' in info_rules:
            suggestions.append(
                f"ℹ️ Gamma 不对称: OTM CALL 和 OTM PUT 的 Gamma 比例应接近 1.0。"
                f"当前不对称意味着对某一方向的 Gamma 风险暴露过大，"
                f"添加对侧期权以平衡 Gamma。"
            )

        if not suggestions:
            suggestions.append("✅ 仓位结构合规，无需修改。")

        return suggestions


# ------------------------------------------------------------------
# Quick single-option check (for pipeline integration)
# ------------------------------------------------------------------

def check_single_option(option: Dict, spot: float, hours_to_expiry: float,
                        budget: float = 0.0) -> Dict:
    """
    Quick risk check on a single option as a hypothetical 1-leg position.

    Args:
        option: Dict with keys matching position format.
        spot: Underlying spot.
        hours_to_expiry: Hours to expiry.
        budget: Budget (for total position check).

    Returns:
        Risk check result dict (same format as RiskRuleEngine.check_position).
    """
    engine = RiskRuleEngine()
    # Create a minimal position
    entry_price = option.get('ask', option.get('entry_price', 0))
    position = {
        'contract': option.get('name', option.get('contract', '?')),
        'type': option.get('type', option.get('opt_type', 'CALL')),
        'strike': option.get('strike', 0),
        'qty': 1.0,
        'entry_price': entry_price,
        'cost': entry_price,
        'iv': option.get('iv', 50),
    }
    return engine.check_position([position], spot, hours_to_expiry, budget)


# ------------------------------------------------------------------
# Test / verification
# ------------------------------------------------------------------

if __name__ == '__main__':
    # Replay the failed trade from yesterday
    engine = RiskRuleEngine()

    positions = [
        {'contract': '1750-C', 'type': 'CALL', 'strike': 1750, 'qty': 0.69,
         'entry_price': 9.80, 'cost': 6.76, 'iv': 109.4},
        {'contract': '1775-C', 'type': 'CALL', 'strike': 1775, 'qty': 0.70,
         'entry_price': 2.00, 'cost': 1.40, 'iv': 83.9},
        {'contract': '1700-P', 'type': 'PUT', 'strike': 1700, 'qty': 0.20,
         'entry_price': 9.80, 'cost': 1.96, 'iv': 53.6},
    ]

    result = engine.check_position(positions, spot=1706, hours_to_expiry=10.5, budget=600)

    print("=" * 60)
    print("RISK RULE ENGINE - Verification Test")
    print("=" * 60)
    print(f"\nPosition: 3-leg ETH option combo")
    print(f"Spot: $1706 | TTE: 10.5h | Budget: $600")
    print(f"Total Cost: ${sum(p['cost'] for p in positions):.2f}")
    print()

    print(json.dumps(result, indent=2, ensure_ascii=False))

    print("\n" + "=" * 60)
    print("FIX SUGGESTIONS:")
    print("=" * 60)
    fixes = engine.suggest_fix(positions, spot=1706, hours=10.5, budget=600)
    for i, fix in enumerate(fixes, 1):
        print(f"  {i}. {fix}")

    print("\n" + "=" * 60)
    print("SUMMARY:")
    print(f"  Passed: {result['passed']}")
    print(f"  Score: {result['score']}/100")
    print(f"  Recommendation: {result['recommendation']}")
    print(f"  Critical violations: {len(result['violations'])}")
    print(f"  Warnings: {len(result['warnings'])}")
    print(f"  Infos: {len(result['infos'])}")
    print("=" * 60)
