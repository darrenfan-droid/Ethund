#!/usr/bin/env python3
"""
ETH 博弈力场实时推演引擎
用法: python force_field_engine.py [--port 8090]
"""
import json, time, threading, os, sys, math
import numpy as np
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from scipy.stats import norm

# ==== 配置 ====
BUDGET = 1000
FORCE_WEIGHTS = {'gex': 0.25, 'maxpain': 0.15, 'funding': 0.20, 'etf': 0.10, 'vol_regime': 0.20, 'liquidation': 0.10}
MC_PATHS = 500
MC_STEPS = 100
REFRESH_SEC = 60

# ==== 全局状态 ====
state = {
    'spot': 1753.67, 'timestamp': '', 'hmm_regime': 'MID_VOL',
    'forces': {}, 'force_vector': {'direction': 0, 'strength': 0, 'confidence': 0},
    'paths': [], 'probability': {}, 'alerts': [], 'running': True
}

# ==== 力场计算 ================================================================
def compute_gex_force(spot, opts):
    """GEX做市商力场: 净空Gamma→上涨加速>下跌"""
    gex = 0; total_gamma = 0
    for o in opts:
        d = float(o.get('delta', 0) or 0)
        g = float(o.get('gamma', 0) or 0)
        oi = float(o.get('openInterest', 0) or 0)
        if g > 0 and abs(d) < 0.7:
            gex += g * oi * (1 if float(o['symbol'].split('-')[3]) == 'P' else -1)
            total_gamma += g * oi
    dealer_gamma = -total_gamma / 100
    force = 1.0 if dealer_gamma < 0 else -1.0
    strength = min(abs(dealer_gamma) / 5, 1.0)
    return {'name': 'GEX力场', 'direction': force, 'strength': strength,
            'value': f'做市商净空Γ={dealer_gamma:.0f}',
            'detail': '上涨加速>下跌' if dealer_gamma < 0 else '下跌减速>上涨'}

def compute_maxpain_force(spot, opts):
    """MaxPain引力: 期权利润最大损失点"""
    now = datetime(2026, 7, 9, 19, 20)
    expiry_map = {}
    for o in opts:
        parts = o['symbol'].split('-')
        if len(parts) >= 2:
            exp_str = parts[1]
            if exp_str not in expiry_map:
                try:
                    dt = datetime.strptime(exp_str.replace('JUL', 'Jul'), '%d%b%y')
                    dt = dt.replace(hour=8, minute=0)
                    expiry_map[exp_str] = dt
                except:
                    pass

    # 简化MaxPain: 加权OI价格中心
    weights = []; prices = []
    for o in opts:
        mp = float(o.get('markPrice', 0) or 0)
        oi = float(o.get('openInterest', 0) or 0)
        if oi > 10:
            try:
                strike = float(o['symbol'].split('-')[2])
                weights.append(oi)
                prices.append(strike)
            except:
                pass
    if not weights: return {'name': 'MaxPain', 'direction': 0, 'strength': 0, 'value': 'N/A', 'detail': ''}
    mp_est = np.average(prices, weights=weights) if sum(weights) > 0 else spot
    diff_pct = (spot - mp_est) / spot * 100
    force = -1 if diff_pct > 1 else (1 if diff_pct < -1 else 0)
    strength = min(abs(diff_pct) / 3, 1.0)
    return {'name': 'MaxPain引力', 'direction': force, 'strength': strength,
            'value': f'MaxPain≈${mp_est:,.0f} ({diff_pct:+.1f}%)',
            'detail': f'现货距MaxPain {abs(diff_pct):.1f}%，{"磁力向下" if diff_pct > 0 else "磁力向上" if diff_pct < 0 else "中性"}'}

def compute_funding_force(bundle):
    """资金费率力场: 正费率→多头拥挤→可能回调"""
    rates = bundle.get('funding_rate', [])
    if not rates:
        return {'name': '资金费率', 'direction': 0, 'strength': 0, 'value': '无数据', 'detail': ''}
    last_rate = float(rates[-1].get('r', 0))
    annual_rate = last_rate * 365 * 3 * 100
    if annual_rate > 50:
        force, desc = -1, '极端高'
    elif annual_rate > 20:
        force, desc = -0.5, '偏高'
    elif annual_rate > 5:
        force, desc = 0.3, '温和偏多'
    elif annual_rate < -10:
        force, desc = 1, '极端负'
    else:
        force, desc = 0, '中性'
    strength = min(abs(annual_rate) / 50, 1.0)
    return {'name': '资金费率', 'direction': force, 'strength': strength,
            'value': f'{annual_rate:.1f}%年化', 'detail': f'{desc}·杠杆需求{"高" if annual_rate>10 else "低"}'}

def compute_vol_regime_force(bundle):
    """波动率体制力场: 低波→震荡偏空，高波→趋势偏多"""
    hv_7d = 0.22
    iv_atm = 0.47
    if hv_7d < 0.25:
        force, regime = 0, 'LOW_VOL'
    elif hv_7d < 0.40:
        force, regime = 0.3, 'MID_VOL'
    else:
        force, regime = 0.7, 'HIGH_VOL'
    state['hmm_regime'] = regime
    strength = hv_7d / 0.8
    gap = iv_atm - hv_7d
    return {'name': '波动率体制', 'direction': force, 'strength': strength,
            'value': f'HV={hv_7d*100:.0f}% IV={iv_atm*100:.0f}% gap={gap*100:+.0f}%',
            'detail': f'{regime}·{"买方优势" if gap>0.05 else "卖方优势" if gap<-0.05 else "平衡"}'}

def compute_liquidation_force():
    """链上清算力场(简化: 基于价格的清算吸引)"""
    return {'name': '链上清算', 'direction': 0, 'strength': 0.1,
            'value': '数据受限', 'detail': '需DefiLlama/Parsec清算数据'}

# ==== 合成合力 ================================================================
def synthesize_force(field_results):
    """加权合成六力→[方向(-1→+1), 强度(0→1), 置信度]"""
    weighted_dir = 0
    total_weight = 0
    strengths = []
    for fr in field_results:
        w = FORCE_WEIGHTS.get(fr['name'].split()[0].lower(), 0.15)
        weighted_dir += fr['direction'] * fr['strength'] * w
        total_weight += w
        strengths.append(fr['strength'])
    net_dir = max(-1, min(1, weighted_dir / max(total_weight, 0.01)))
    net_strength = np.mean(strengths)
    variance = np.std([fr['direction'] for fr in field_results])
    confidence = max(0, 1 - variance)
    return {'direction': net_dir, 'strength': net_strength, 'confidence': confidence}

# ==== MC路径推演 ==============================================================
def project_paths(spot, force_vector):
    """力场偏移的MC路径推演"""
    rv_sq = 0.64
    kappa, theta_v, sigma_v, rho, v0 = 5.0, rv_sq, 0.45, -0.7, rv_sq
    lambda_j, mu_j, sigma_j = 0.2, 0.0, 0.03
    r = 0.02
    T = 1.0 / 365
    dt = T / MC_STEPS
    np.random.seed(int(time.time()) % 10000)

    drift_bias = force_vector['direction'] * force_vector['strength'] * 0.3
    paths = np.zeros((MC_PATHS, MC_STEPS + 1))
    paths[:, 0] = spot
    v = np.full(MC_PATHS, v0)

    for t in range(1, MC_STEPS + 1):
        Z1 = np.random.randn(MC_PATHS)
        Z2 = np.random.randn(MC_PATHS)
        Zv = rho * Z1 + np.sqrt(1 - rho ** 2) * Z2
        N = np.random.poisson(lambda_j * dt, MC_PATHS)
        J = N * (mu_j + sigma_j * np.random.randn(MC_PATHS))
        v = np.maximum(v + kappa * (theta_v - v) * dt + sigma_v * np.sqrt(np.abs(v) * dt) * Zv, 1e-8)
        paths[:, t] = paths[:, t - 1] * np.exp(
            (r + drift_bias - 0.5 * v) * dt + np.sqrt(v * dt) * Z1 + J)

    return paths

# ==== 数据拉取 ================================================================
def fetch_data():
    """从本地文件加载/API拉取"""
    data_path = 'data/raw/full_eth_options_0709.json'
    if os.path.exists(data_path):
        with open(data_path) as f:
            return json.load(f)
    # Fallback: try API
    try:
        from utils.options_fetcher import fetch_all_options
        from utils.binance_fetcher import fetch_spot_and_funding
        eth = fetch_all_options(symbol='ETH')
        spot_data = fetch_spot_and_funding(['ETHUSDT'])
        return {
            'eth_spot': spot_data.get('ETHUSDT', {}).get('price', 1753),
            'eth_options_raw': eth,
            'funding_rate': spot_data.get('funding', []),
            'timestamp': datetime.now().isoformat()
        }
    except:
        return None

# ==== 主循环 ================================================================
def engine_loop():
    while state['running']:
        try:
            bundle = fetch_data()
            if not bundle: continue
            spot = bundle['eth_spot']
            opts = bundle['eth_options_raw']

            fx = [
                compute_gex_force(spot, opts),
                compute_maxpain_force(spot, opts),
                compute_funding_force(bundle),
                compute_vol_regime_force(bundle),
                compute_liquidation_force(),
            ]

            fv = synthesize_force(fx)
            paths = project_paths(spot, fv)

            terminal = paths[:, -1]
            probs = {
                'up_1pct': np.mean(terminal > spot * 1.01) * 100,
                'up_3pct': np.mean(terminal > spot * 1.03) * 100,
                'up_5pct': np.mean(terminal > spot * 1.05) * 100,
                'dn_1pct': np.mean(terminal < spot * 0.99) * 100,
                'dn_3pct': np.mean(terminal < spot * 0.97) * 100,
                'dn_5pct': np.mean(terminal < spot * 0.95) * 100,
                'p10': np.percentile(terminal, 10),
                'p50': np.percentile(terminal, 50),
                'p90': np.percentile(terminal, 90),
            }

            # Alerts
            alerts = []
            if fv['strength'] > 0.6 and abs(fv['direction']) > 0.5:
                alerts.append(f"⚡ 强推力场: {'看涨' if fv['direction'] > 0 else '看跌'} 强度={fv['strength']:.2f}")
            if probs['up_5pct'] > 30:
                alerts.append(f"🔥 5%+上涨概率异常高: {probs['up_5pct']:.0f}%")
            if probs['dn_5pct'] > 30:
                alerts.append(f"🌊 5%+下跌概率异常高: {probs['dn_5pct']:.0f}%")
            if state['hmm_regime'] == 'HIGH_VOL':
                alerts.append(f"⚠️ 体制切换: 进入高波动率区间")

            state.update({
                'spot': spot, 'timestamp': datetime.now().strftime('%H:%M:%S'),
                'forces': fx, 'force_vector': fv, 'paths': paths.tolist() if hasattr(paths, 'tolist') else [],
                'terminal_paths': terminal.tolist() if hasattr(terminal, 'tolist') else [],
                'probability': probs, 'alerts': alerts[-5:]
            })

        except Exception as e:
            state['alerts'].append(f'❌ {str(e)[:80]}')

        time.sleep(REFRESH_SEC)

# ==== HTTP服务器 ==============================================================
class ForceFieldHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/api/state':
            resp = {'spot': state['spot'], 'timestamp': state['timestamp'],
                    'hmm_regime': state['hmm_regime'],
                    'forces': [{k: v for k, v in f.items()} for f in state['forces']],
                    'force_vector': state['force_vector'],
                    'terminal_paths': state.get('terminal_paths', []),
                    'probability': state['probability'],
                    'alerts': state['alerts']}
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(resp, default=float).encode())
        elif self.path == '/' or self.path == '/dashboard':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            with open(__file__.replace('.py', '.html'), 'r') as f:
                self.wfile.write(f.read().encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args): pass

# ==== 主入口 ================================================================
if __name__ == '__main__':
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8090
    print(f"╔══════════════════════════════════════╗")
    print(f"║  ETH 博弈力场实时推演引擎 v1.0       ║")
    print(f"║  Dashboard: http://localhost:{port}    ║")
    print(f"║  API:       http://localhost:{port}/api/state ║")
    print(f"╚══════════════════════════════════════╝")

    threading.Thread(target=engine_loop, daemon=True).start()
    time.sleep(2)
    HTTPServer(('0.0.0.0', port), ForceFieldHandler).serve_forever()
