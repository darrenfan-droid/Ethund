"""
合约快速评估模块 — 输入期权参数，自动判断是否值得买入
用法: python run.py eval
"""
import json, numpy as np, os
from datetime import datetime
from scipy.stats import norm

class OptionEvaluator:
    """输入一个期权合约的参数，多因子综合打分"""
    
    SCORE_THRESHOLDS = {
        'STRONG_BUY': 75,   # 强烈建议买入
        'BUY': 60,          # 可以买入
        'WEAK_BUY': 45,     # 勉强可买
        'HOLD': 30,         # 观望
        'AVOID': 0,         # 不建议
    }
    
    def __init__(self, data_path='data/raw/full_eth_options_0709.json'):
        self._load_data(data_path)
        self._compute_market_state()
    
    def _load_data(self, path):
        with open(path) as f:
            bundle = json.load(f)
        self.eth_spot = bundle['eth_spot']
        self.btc_spot = bundle.get('btc_spot', 62890)
        self.eth_opts = bundle['eth_options_raw']
        self.funding_rates = bundle.get('funding_rate', [])
    
    def _compute_market_state(self):
        """计算当前市场状态"""
        # HV estimate
        self.hv_7d = 0.22
        self.regime = 'LOW' if self.hv_7d < 0.25 else ('MID' if self.hv_7d < 0.40 else 'HIGH')
        
        # MaxPain (simplified)
        weights = []; prices = []
        for o in self.eth_opts:
            oi = float(o.get('openInterest', 0) or 0)
            if oi > 10:
                try:
                    strike = float(o['symbol'].split('-')[2])
                    weights.append(oi); prices.append(strike)
                except: pass
        self.maxpain = np.average(prices, weights=weights) if sum(weights) > 0 else self.eth_spot
        
        # GEX
        total_gamma = 0
        for o in self.eth_opts:
            g = float(o.get('gamma', 0) or 0); oi = float(o.get('openInterest', 0) or 0)
            if g > 0: total_gamma += g * oi
        self.dealer_gamma = -total_gamma / 100
        
        # Funding
        if self.funding_rates:
            self.funding_annual = float(self.funding_rates[-1].get('r', 0)) * 365 * 3 * 100
        else:
            self.funding_annual = 8.0
    
    def lookup_or_calc(self, asset, strike, otype, expiry):
        """查数据或计算Greeks"""
        spot = self.eth_spot if asset.upper() == 'ETH' else self.btc_spot
        now = datetime(2026, 7, 9, 19, 40)
        
        # Try lookup first
        target_sym = f"{asset.upper()}-{expiry}-{strike:.0f}-{otype.upper()}"
        for o in self.eth_opts:
            if o['symbol'].startswith(target_sym):
                T = self._calc_T(expiry, now)
                return {
                    'price': float(o.get('markPrice', 0) or 0),
                    'iv': float(o.get('markIv', 0) or 0),
                    'delta': float(o.get('delta', 0) or 0),
                    'gamma': float(o.get('gamma', 0) or 0),
                    'theta': float(o.get('theta', 0) or 0),
                    'vega': float(o.get('vega', 0) or 0),
                    'oi': float(o.get('openInterest', 0) or 0),
                    'T': T, 'found': True
                }
        
        # Fallback: calculate
        T = self._calc_T(expiry, now)
        if T < 0.001:
            return None
        atm_iv = 0.47 if asset.upper() == 'ETH' else 0.32
        moneyness = (strike - spot) / spot
        iv = atm_iv * (1 + 0.15 * abs(moneyness))
        
        d1 = (np.log(spot/strike) + (0.02 + iv**2/2)*T) / (iv*np.sqrt(max(T, 1e-6)))
        d2 = d1 - iv*np.sqrt(max(T, 1e-6))
        
        if otype.upper() == 'C':
            price = spot * norm.cdf(d1) - strike * np.exp(-0.02*T) * norm.cdf(d2)
            delta = norm.cdf(d1)
        else:
            price = strike * np.exp(-0.02*T) * norm.cdf(-d2) - spot * norm.cdf(-d1)
            delta = norm.cdf(d1) - 1
        
        gamma = norm.pdf(d1) / (spot * iv * np.sqrt(max(T, 1e-6)))
        theta = -spot * iv * norm.pdf(d1) / (2 * np.sqrt(max(T, 1e-6))) / 365
        vega = spot * np.sqrt(max(T, 1e-6)) * norm.pdf(d1) / 100
        
        return {
            'price': max(price, 0.01), 'iv': iv, 'delta': delta, 'gamma': gamma,
            'theta': theta, 'vega': vega, 'oi': 0, 'T': T, 'found': False
        }
    
    def _calc_T(self, expiry_str, now):
        try:
            dt = datetime.strptime(
                expiry_str.replace('JUL','Jul').replace('JUN','Jun').replace('AUG','Aug'), '%d%b%y'
            ).replace(hour=8, minute=0)
            return max((dt - now).total_seconds() / (365.25 * 24 * 3600), 0.0001)
        except:
            return 0.02
    
    def evaluate(self, asset, strike, otype, expiry):
        """
        核心评估函数
        asset: 'ETH' or 'BTC'
        strike: float
        otype: 'C' or 'P'  
        expiry: e.g. '17JUL26'
        """
        otype = otype.upper()
        asset = asset.upper()
        spot = self.eth_spot if asset == 'ETH' else self.btc_spot
        
        opt = self.lookup_or_calc(asset, strike, otype, expiry)
        if opt is None:
            return {'error': '到期日已过或数据不可用'}
        
        factors = {}
        reasons = []
        
        # === Factor 1: IV vs RV Gap (权重 25%) ===
        rv_est = 0.80 if asset == 'ETH' else 0.75
        iv_gap = rv_est - opt['iv']
        iv_score = min(max(iv_gap * 100 / 0.3, 0), 100)  # 0-100
        factors['IV低估'] = {'score': iv_score, 'value': f"IV={opt['iv']*100:.0f}% vs RV={rv_est*100:.0f}% gap={iv_gap*100:+.0f}%"}
        if iv_gap > 0.10: reasons.append(f"IV显著低于RV({iv_gap*100:+.0f}pp)→期权便宜")
        elif iv_gap < 0: reasons.append(f"IV高于RV→期权偏贵")
        
        # === Factor 2: Delta合理性 (权重 15%) ===
        abs_d = abs(opt['delta'])
        if 0.10 <= abs_d <= 0.50:
            delta_score = 85
        elif 0.05 <= abs_d < 0.10:
            delta_score = 60 if opt['T'] > 0.01 else 40
        elif abs_d > 0.50:
            delta_score = 70  # ITM, higher certainty but more expensive
        else:
            delta_score = 20  # too deep OTM
        factors['Delta'] = {'score': delta_score, 'value': f"Δ={opt['delta']:+.3f}"}
        if abs_d < 0.05: reasons.append("Delta过低→深度虚值，概率极低")
        elif abs_d > 0.60: reasons.append("Delta过高→深度实值，杠杆不足")
        
        # === Factor 3: Theta可管理性 (权重 15%) ===
        daily_theta = abs(opt['theta'])
        theta_pct = daily_theta / max(opt['price'], 0.01) * 100
        if theta_pct < 3:
            theta_score = 90
        elif theta_pct < 8:
            theta_score = 70
        elif theta_pct < 15:
            theta_score = 50
        elif theta_pct < 25:
            theta_score = 30
        else:
            theta_score = 10
        factors['Theta'] = {'score': theta_score, 'value': f"日衰减${daily_theta:.2f}({theta_pct:.1f}%/天)"}
        if theta_pct > 15: reasons.append(f"Theta严重({theta_pct:.0f}%/天)→时间不够")
        
        # === Factor 4: 流动性 (权重 10%) ===
        oi = opt['oi']
        if oi > 500: oi_score = 90
        elif oi > 200: oi_score = 70
        elif oi > 50: oi_score = 50
        else: oi_score = 30
        factors['流动性'] = {'score': oi_score, 'value': f"OI={oi:.0f}"}
        
        # === Factor 5: 盈亏平衡距离 (权重 15%) ===
        be = strike + opt['price'] if otype == 'C' else strike - opt['price']
        be_pct = (be - spot) / spot * 100
        if abs(be_pct) < 3: be_score = 80
        elif abs(be_pct) < 6: be_score = 65
        elif abs(be_pct) < 10: be_score = 50
        elif abs(be_pct) < 15: be_score = 35
        else: be_score = 20
        factors['BE距离'] = {'score': be_score, 'value': f"BE=${be:,.0f}({be_pct:+.1f}%)"}
        if abs(be_pct) > 10: reasons.append(f"BE太远({abs(be_pct):.0f}%)→需要极端行情")
        
        # === Factor 6: MaxPain对齐 (权重 10%) ===
        mp_diff = (strike - self.maxpain) / spot * 100
        if otype == 'C' and mp_diff < 0: mp_score = 70  # Call strike below MaxPain→有利
        elif otype == 'P' and mp_diff > 0: mp_score = 70
        else: mp_score = 45
        factors['MaxPain'] = {'score': mp_score, 'value': f"MaxPain≈${self.maxpain:,.0f} 行权价距{mp_diff:+.1f}%"}
        
        # === Factor 7: GEX博弈 (权重 10%) ===
        if self.dealer_gamma < -2:
            gex_bullish = True
            gex_score = 70 if otype == 'C' else 40
        elif self.dealer_gamma > 2:
            gex_bullish = False
            gex_score = 40 if otype == 'C' else 70
        else:
            gex_score = 55
        factors['GEX博弈'] = {'score': gex_score, 'value': f"做市商Γ={self.dealer_gamma:.1f}"}
        if otype == 'C' and gex_score >= 65: reasons.append("做市商空Gamma→上涨加速有利Call")
        
        # === 加权总分 ===
        weights = {'IV低估':0.25, 'Delta':0.15, 'Theta':0.15, '流动性':0.10,
                   'BE距离':0.15, 'MaxPain':0.10, 'GEX博弈':0.10}
        total = sum(f['score'] * weights[k] for k, f in factors.items())
        
        # === MC快速验证 ===
        rv = rv_est
        N=3000; paths=spot*np.exp(np.random.randn(N)*rv*np.sqrt(opt['T']))
        payoffs=np.maximum(paths-strike,0)-opt['price'] if otype=='C' else np.maximum(strike-paths,0)-opt['price']
        mc_wr=np.mean(payoffs>0)*100; mc_ev=np.mean(payoffs)
        mc_sh=mc_ev/np.std(payoffs) if np.std(payoffs)>0 else 0
        mc_evpct=mc_ev/max(opt['price'],0.01)*100
        
        # === 判断 ===
        if total >= self.SCORE_THRESHOLDS['STRONG_BUY']:
            verdict = 'STRONG_BUY'
            emoji = '🟢🟢'
        elif total >= self.SCORE_THRESHOLDS['BUY']:
            verdict = 'BUY'
            emoji = '🟢'
        elif total >= self.SCORE_THRESHOLDS['WEAK_BUY']:
            verdict = 'WEAK_BUY'
            emoji = '🟡'
        elif total >= self.SCORE_THRESHOLDS['HOLD']:
            verdict = 'HOLD'
            emoji = '⚪'
        else:
            verdict = 'AVOID'
            emoji = '🔴'
        
        return {
            'contract': f"{asset}-{expiry}-{strike:.0f}-{otype}",
            'spot': spot, 'strike': strike, 'type': otype, 'expiry': expiry,
            'price': opt['price'], 'T_hours': opt['T'] * 365.25 * 24,
            'delta': opt['delta'], 'gamma': opt['gamma'], 'theta': opt['theta'],
            'vega': opt['vega'], 'iv': opt['iv'], 'oi': opt['oi'],
            'found_in_data': opt['found'],
            'score': total, 'verdict': verdict, 'emoji': emoji,
            'factors': factors, 'reasons': reasons,
            'mc': {'wr': mc_wr, 'ev': mc_ev, 'ev_pct': mc_evpct, 'sharpe': mc_sh},
            'lot_100': max(0.1, 100 / max(opt['price'], 0.01)),
        }


def interactive_eval():
    """交互式评估"""
    from datetime import datetime
    
    print("\n" + "=" * 70)
    print("  🧠 ETH/BTC 期权快速评估器")
    print("  输入合约参数 → 多因子打分 → 判断是否值得买")
    print("=" * 70)
    
    asset = input("\n  标的 [ETH/BTC]: ").strip().upper() or 'ETH'
    
    # Show available expiries
    now = datetime(2026, 7, 9, 19, 40)
    print(f"\n  可用到期日 (当前时间: {now.strftime('%Y-%m-%d %H:%M')}):")
    exps = {'17JUL26': '7月17日(8天)', '24JUL26': '7月24日(15天)', '31JUL26': '7月31日(22天)'}
    for k, v in exps.items():
        print(f"    {k} → {v}")
    
    expiry = input("\n  到期日: ").strip().upper() or '17JUL26'
    
    # Show spot and suggest strikes
    evaluator = OptionEvaluator()
    spot = evaluator.eth_spot if asset == 'ETH' else evaluator.btc_spot
    print(f"\n  当前{asset}现货: ${spot:,.0f}")
    
    # Suggest strikes around ATM
    if asset == 'ETH':
        if expiry == '11JUL26':
            suggestions = '1650/1700/1725/1750/1775/1800/1825/1850'
        elif expiry == '17JUL26':
            suggestions = '1600/1650/1700/1750/1800/1850/1900/1950'
        else:
            suggestions = '1500/1600/1700/1800/1900/2000/2100'
    else:
        suggestions = '58000/60000/62000/64000/66000/68000/70000'
    
    strike = input(f"  行权价 [{suggestions}]: ").strip()
    if not strike:
        strike = str(int(spot / 100 + 0.5) * 100)
    strike = float(strike)
    
    otype = input("  类型 [C/P]: ").strip().upper() or 'C'
    
    # Run evaluation
    print("\n  ⏳ 评估中...")
    result = evaluator.evaluate(asset, strike, otype, expiry)
    
    if 'error' in result:
        print(f"\n  ❌ {result['error']}")
        return
    
    # Pretty print
    print("\n" + "=" * 70)
    print(f"  {result['emoji']} 评估结果: {result['contract']}")
    print(f"  {'=' * 60}")
    print(f"  价格: ${result['price']:.2f} | {result['T_hours']:.0f}h到期 | $100可买{result['lot_100']:.1f}张")
    if not result['found_in_data']:
        print(f"  ⚠️ 合约未在数据中找到，Greeks为估算值")
    print()
    
    print(f"  {'因子':<12s} {'得分':>5s} {'数值'}")
    print(f"  {'-'*50}")
    for name, f in result['factors'].items():
        bar = '█' * int(f['score'] / 5) + '░' * (20 - int(f['score'] / 5))
        print(f"  {name:<12s} {f['score']:4.0f}/100 {bar} {f['value']}")
    
    print(f"\n  {'='*50}")
    print(f"  综合评分: {result['score']:.0f}/100 → {result['verdict']}")
    
    if result['reasons']:
        print(f"\n  关键判断:")
        for r in result['reasons']:
            print(f"    • {r}")
    
    print(f"\n  MC验证 (3000路径·RV=80%):")
    mc = result['mc']
    print(f"    胜率: {mc['wr']:.1f}% | EV: ${mc['ev']:+.2f}({mc['ev_pct']:+.0f}%) | Sharpe: {mc['sharpe']:.3f}")
    
    # Final recommendation
    if result['verdict'] in ('STRONG_BUY', 'BUY'):
        lots = result['lot_100']
        cost = lots * result['price']
        print(f"\n  ✅ 建议买入 {lots:.1f}张, 成本≈${cost:.0f}")
        print(f"     止盈: ${result['price']*1.35:.2f} (+35%) | 止损: ${result['price']*0.5:.2f} (-50%)")
    elif result['verdict'] == 'WEAK_BUY':
        print(f"\n  ⚠️ 可小仓位尝试，但风险偏高")
    elif result['verdict'] == 'HOLD':
        print(f"\n  ⏸ 当前不建议，等待更好时机")
    else:
        print(f"\n  ❌ 不推荐买入")
    
    print()


if __name__ == '__main__':
    # Test with our recommended option
    evaluator = OptionEvaluator()
    result = evaluator.evaluate('ETH', 1750, 'C', '31JUL26')
    print(json.dumps(result, indent=2, default=float, ensure_ascii=False))
