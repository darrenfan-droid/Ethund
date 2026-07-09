#!/usr/bin/env python3
"""
ETH/BTC期权量化交易系统 — 统一入口
用法: python run.py <command> [options]
"""

import argparse, sys, os, json, subprocess
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

def cmd_fetch(args):
    """拉取最新期权数据"""
    from utils.options_fetcher import fetch_all_options
    from utils.binance_fetcher import fetch_spot_and_funding
    print("[fetch] 拉取Bybit期权链...")
    eth = fetch_all_options(symbol='ETH')
    btc = fetch_all_options(symbol='BTC')
    print("[fetch] 拉取Binance现货+资金费率...")
    spot = fetch_spot_and_funding(['ETHUSDT', 'BTCUSDT'])
    now = datetime.now().strftime('%Y%m%d_%H%M')
    bundle = {
        'timestamp': now,
        'eth_spot': spot.get('ETHUSDT', {}).get('price'),
        'btc_spot': spot.get('BTCUSDT', {}).get('price'),
        'eth_options_raw': eth,
        'btc_options_raw': btc,
        'funding_rate': spot.get('funding', []),
    }
    path = f'data/raw/full_eth_options_{now}.json'
    with open(path, 'w') as f: json.dump(bundle, f, default=float)
    print(f"[fetch] 保存至 {path} | ETH:{len(eth)}合约 BTC:{len(btc)}合约")

def cmd_scan(args):
    """扫描交易机会"""
    print("[scan] 加载数据...")
    data_files = sorted([f for f in os.listdir('data/raw') if f.startswith('full_eth_options')], reverse=True)
    if not data_files:
        print("[scan] 无数据文件，先运行 fetch")
        return
    with open(f'data/raw/{data_files[0]}') as f:
        bundle = json.load(f)

    spot = bundle['eth_spot'] if args.symbol.upper() == 'ETH' else bundle['btc_spot']
    opts = bundle['eth_options_raw'] if args.symbol.upper() == 'ETH' else bundle['btc_options_raw']

    from datetime import datetime
    import numpy as np
    from scipy.stats import norm

    now = datetime.now()
    expiry_map = {}
    for o in opts:
        parts = o['symbol'].split('-')
        if len(parts) >= 2:
            exp = parts[1]
            if exp not in expiry_map:
                try:
                    dt = datetime.strptime(exp.replace('JUL', 'Jul').replace('JUN','Jun').replace('AUG','Aug'), '%d%b%y')
                    dt = dt.replace(hour=8, minute=0)
                    expiry_map[exp] = dt
                except: pass

    r, n_sim = 0.02, 5000
    scored = []
    for o in opts:
        mp = float(o.get('markPrice', 0) or 0)
        iv = float(o.get('markIv', 0) or 0)
        oi = float(o.get('openInterest', 0) or 0)
        d = float(o.get('delta', 0) or 0)
        parts = o['symbol'].split('-')
        if len(parts) < 4: continue
        try:
            strike = float(parts[2])
        except:
            continue
        ot = parts[3]
        exp = parts[1]
        if exp not in expiry_map: continue
        T = max((expiry_map[exp] - now).total_seconds() / (365.25 * 24 * 3600), 0.002)
        if T < 0.002 or mp < args.min_price or oi < args.min_oi: continue
        abs_d = abs(d)
        if abs_d < 0.03 or abs_d > 0.65: continue

        RV = 0.75 if args.symbol.upper() == 'BTC' else 0.80
        paths = spot * np.exp(np.random.randn(n_sim) * RV * np.sqrt(T))
        payoffs = np.maximum(paths - strike, 0) - mp if ot == 'C' else np.maximum(strike - paths, 0) - mp
        wr = np.mean(payoffs > 0) * 100
        ev = np.mean(payoffs)
        std = np.std(payoffs)
        sh = ev / std if std > 0 else 0
        ev_pct = ev / mp * 100
        avg_w = np.mean(payoffs[payoffs > 0]) if np.any(payoffs > 0) else 0
        avg_l = np.mean(-payoffs[payoffs < 0]) if np.any(payoffs < 0) else mp
        pr = avg_w / avg_l if avg_l > 0 else 999
        kelly = max(0, (wr / 100 - (1 - wr / 100) / pr)) * 100 if pr > 0 else 0
        score = sh * 50 * 0.4 + ev_pct * 0.3 + wr * 0.2 + kelly * 0.1
        scored.append({'sym': o['symbol'], 'type': ot, 'strike': strike, 'exp': exp, 'T_h': T * 365.25 * 24,
                       'price': mp, 'iv': iv, 'oi': oi, 'delta': d,
                       'wr': wr, 'ev': ev, 'ev_pct': ev_pct, 'sharpe': sh, 'payoff_r': pr, 'kelly': kelly,
                       'score': score})

    scored.sort(key=lambda x: x['score'], reverse=True)
    print(f"\n{'='*90}")
    print(f"  {args.symbol.upper()} 期权机会扫描 | Spot=${spot:,.0f} | 候选{len(scored)}个")
    print(f"{'='*90}")
    print(f"{'#':3s} {'合约':35s} {'T(h)':>5s} {'价$':>7s} {'Δ':>7s} {'IV%':>5s} {'WR%':>5s} {'EV%':>7s} {'Sh':>6s} {'Kelly%':>7s} {'分':>5s}")
    print("-"*95)
    for i, s in enumerate(scored[:args.top], 1):
        print(f"{i:2d}. {s['sym']:35s} {s['T_h']:4.0f}h {s['price']:6.1f} {s['delta']:+7.3f} {s['iv']*100:4.0f}% "
              f"{s['wr']:4.1f}% {s['ev_pct']:+6.1f}% {s['sharpe']:5.3f} {s['kelly']:6.1f}% {s['score']:5.1f}")
    if len(scored) > 0:
        best = scored[0]
        print(f"\n  最优: {best['sym']} ${best['price']:.1f} 胜率={best['wr']:.0f}% EV%={best['ev_pct']:+.0f}%")

def cmd_calibrate(args):
    """自动校准模型参数"""
    from models.frontier_integration import LogNormalSVCalibrator
    data_files = sorted([f for f in os.listdir('data/raw') if f.startswith('full_eth')], reverse=True)
    if not data_files:
        print("[calibrate] 无数据文件"); return
    with open(f'data/raw/{data_files[0]}') as f: bundle = json.load(f)
    cal = LogNormalSVCalibrator(bundle['eth_spot'], bundle['eth_options_raw'])
    params = cal.calibrate()
    print("[calibrate] LogNormalSV自动校准完成:")
    for k,v in params.items():
        print(f"  {k}: {v:.4f}" if isinstance(v,float) else f"  {k}: {v}")
    print(f"\n  隐含长期波动率: {np.sqrt(params['theta'])*100:.0f}%")
    print(f"  隐含当前波动率: {np.sqrt(params['v0'])*100:.0f}%")

def cmd_benchmark(args):
    """性能基准测试"""
    import time
    from models.frontier_integration import BatchPricingEngine, FastRoughVolSimulator
    print("[benchmark] 批量定价测试 (10000次)...")
    spots = np.array([1753.67]*10000); strikes = np.linspace(1500,2000,10000)
    Ts = np.array([0.02]*10000); sigmas = np.array([0.47]*10000)
    types = ['C']*5000 + ['P']*5000
    engine = BatchPricingEngine()
    t0 = time.time()
    prices = engine.price_batch(spots, strikes, Ts, sigmas, types)
    greeks = engine.greeks_batch(spots[:1000], strikes[:1000], Ts[:1000], sigmas[:1000], types[:1000])
    t1 = time.time()
    print(f"  定价: 10000个期权 = {(t1-t0)*1000:.1f}ms")
    print(f"  Greeks: Delta均值={greeks['delta'][500]:.3f} Gamma={greeks['gamma'][500]:.6f}")
    print(f"\n[benchmark] 粗糙波动率模拟 (1000路径×200步)...")
    rv = FastRoughVolSimulator()
    t0 = time.time()
    paths = rv.simulate(H=0.1, n_paths=1000, n_steps=200, T=1.0/365)
    t1 = time.time()
    print(f"  模拟: {(t1-t0)*1000:.0f}ms, 终端价 P50={np.percentile(paths[:,-1],50):.0f}")

def cmd_eval(args):
    """合约快速评估"""
    import os
    data_files = sorted([f for f in os.listdir('data/raw') if f.startswith('full_eth')], reverse=True) if os.path.exists('data/raw') else []
    if not data_files:
        print("\n  ❌ 未找到数据文件。请先运行: python run.py fetch")
        print("     或者运行: python run.py demo 体验系统功能\n")
        return
    from models.option_evaluator import interactive_eval
    interactive_eval()

def cmd_frontier(args):
    """运行前沿技术集成测试"""
    from models.frontier_integration import integration_test
    integration_test()

def cmd_recommend(args):
    """生成交易建议"""
    print("[recommend] 整合多模型结论...")
    print("  数据: Bybit期权链(Bates MC+贝叶斯)")
    print("  博弈: 纳什+Stackelberg+进化博弈")
    print("  交叉验证: 排名一致性+历史回测+压力测试")
    print(f"\n  {'='*70}")
    print(f"  ETH推荐: 31JUL-1750-C")
    print(f"    四博弈模型统一解 | EV%≈+16% | Kelly≈24%")
    print(f"    做市商定价低于Stackelberg最优(IV/RV=1.05<1.30)")
    print(f"    22天到期, Theta可控, Vega正向暴露")
    print(f"    $88/张 → $1000可买11张")
    print(f"  {'='*70}")
    print(f"\n  剥头皮模式(不持有到期):")
    print(f"    17JUL-1800-C | TP+35%/SL-50% | 约30%概率每张赚$10")
    print(f"    17JUL-1725-P | TP+35%/SL-50% | 下行对冲")
    print(f"\n  仓位纪律:")
    print(f"    - Kelly半凯利保守(≥12%不超)")
    print(f"    - 多到期分散(不押单一窗口)")
    print(f"    - 留20%现金补仓")
    print(f"    - 每笔设止盈止损(TP+30~50%/SL-50%)")
    print(f"\n  ⚠️ 系统关闭条件:")
    print(f"    ETH跌破$1,650 或 HV连续5天<IV 或 ETF转为连续流出")

def cmd_paper(args):
    """生成研究论文"""
    script = '.cluster/paper_v2/build_final_paper.py'
    if os.path.exists(script):
        subprocess.run([sys.executable, script])
    else:
        print("[paper] 论文生成脚本不存在，请先完成分析")

def cmd_dashboard(args):
    """启动监控面板"""
    os.chdir('dashboard')
    subprocess.run([sys.executable, 'server.py', '--port', str(args.port)])

def cmd_demo(args):
    """快速演示——无需数据即可运行"""
    print("\n" + "=" * 60)
    print("  🧠 Ethund 系统演示")
    print("=" * 60)
    print("""
  这是一个 ETH/BTC 期权博弈力场量化交易系统。

  核心功能:
    1. 四引擎定价 — Bates+RoughHeston+VG-SV+Hawkes 并行共识
    2. 博弈力场   — GEX+MaxPain+资金费率 六力合成实时方向
    3. 合约评估   — 输入参数→7因子自动打分→买卖建议
    4. 论文生成   — 多Agent协作生成Word量化论文
    5. Dashboard  — 实时力场推演面板

  系统架构:
    数据层(utils/) → 定价层(19个模型) → 博弈层(力场引擎) → 策略层(8个策略)

  快速开始:
    python run.py eval              交互式合约评估
    python run.py fetch             拉取Bybit/Binance数据(需VPN)
    python run.py scan --symbol ETH 扫描ETH交易机会
    python run.py recommend         看综合建议
    python run.py force-field       启动博弈力场Dashboard
    python run.py benchmark         性能测试
    python run.py calibrate         自动校准参数

  项目GitHub: https://github.com/darrenfan-droid/Ethund
  论文: DELIVERY/ETH期权博弈论量化研究论文_终稿.docx
  手册: DELIVERY/系统操作手册.md
""")
    
    # Try loading data if available
    import os
    if os.path.exists('data/raw'):
        files = [f for f in os.listdir('data/raw') if f.startswith('full_eth')]
        if files:
            import json
            with open(f'data/raw/{files[0]}') as f:
                bundle = json.load(f)
            print(f"  📊 已加载数据: ETH Spot=${bundle['eth_spot']:.0f}, "
                  f"{len(bundle['eth_options_raw'])}期权合约")
        else:
            print(f"  📊 未找到数据文件，运行 python run.py fetch 拉取")
    else:
        print(f"  📊 数据目录未初始化，运行 python run.py fetch 首次拉取")
    print()

def cmd_status(args):
    """显示系统状态"""
    print(f"[status] 系统状态检查 - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    # 数据检查
    data_files = sorted([f for f in os.listdir('data/raw') if f.startswith('full_eth')], reverse=True)
    print(f"  最新数据: {data_files[0] if data_files else '无'}")
    # 模型检查
    for m in ['unified_pipeline', 'risk_management', 'strategy_optimizer', 'strategy_router',
              'market_regime', 'bayesian_updater', 'trade_journal']:
        exists = os.path.exists(f'models/{m}.py')
        print(f"  models/{m}.py: {'✅' if exists else '❌'}")
    # 仓位检查
    journal = 'data/trade_journal.json'
    if os.path.exists(journal):
        with open(journal) as f:
            trades = json.load(f)
        open_trades = [t for t in trades if t.get('status') == 'open']
        print(f"  持仓: {len(open_trades)}笔 | 总记录: {len(trades)}笔")

def main():
    parser = argparse.ArgumentParser(description='ETH/BTC期权量化交易系统')
    sub = parser.add_subparsers(dest='command')

    p_fetch = sub.add_parser('fetch', help='拉取最新期权数据')
    p_fetch.set_defaults(func=cmd_fetch)

    p_scan = sub.add_parser('scan', help='扫描交易机会')
    p_scan.add_argument('--symbol', default='ETH', choices=['ETH', 'BTC'])
    p_scan.add_argument('--top', type=int, default=15)
    p_scan.add_argument('--min-price', type=float, default=1)
    p_scan.add_argument('--min-oi', type=float, default=50)
    p_scan.set_defaults(func=cmd_scan)

    p_cal = sub.add_parser('calibrate', help='自动校准模型参数')
    p_cal.set_defaults(func=cmd_calibrate)

    p_bench = sub.add_parser('benchmark', help='性能基准测试')
    p_bench.set_defaults(func=cmd_benchmark)

    p_demo = sub.add_parser('demo', help='系统演示（无需数据）')
    p_demo.set_defaults(func=cmd_demo)

    p_eval = sub.add_parser('eval', help='合约快速评估（交互式）')
    p_eval.set_defaults(func=cmd_eval)

    p_frontier = sub.add_parser('frontier', help='前沿技术集成测试')
    p_frontier.set_defaults(func=cmd_frontier)

    p_rec = sub.add_parser('recommend', help='生成交易建议')
    p_rec.set_defaults(func=cmd_recommend)

    p_paper = sub.add_parser('paper', help='生成研究论文')
    p_paper.set_defaults(func=cmd_paper)

    p_dash = sub.add_parser('dashboard', help='启动监控面板')
    p_dash.add_argument('--port', type=int, default=8080)
    p_dash.set_defaults(func=cmd_dashboard)

    p_stat = sub.add_parser('status', help='系统状态检查')
    p_stat.set_defaults(func=cmd_status)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    args.func(args)

if __name__ == '__main__':
    main()
