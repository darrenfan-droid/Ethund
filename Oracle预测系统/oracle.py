#!/usr/bin/env python3
"""
🔮 Oracle V2 — 混合预测系统
= 数学理论 + SMC + ML集成
"""
import sys, os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))

HORIZONS={'1d':96,'3d':288,'1w':672,'1m':2880}
H_NAMES={'1d':'1天','3d':'3天','1w':'1周','1m':'1月'}

class OracleV2:
    def __init__(self):
        print(f"\n{'='*50}")
        print(f"  🔮 Oracle V2 — 混合预测系统")
        print(f"{'='*50}")
        self._load_data(); self._init_models()

    def _load_data(self):
        self.data={}
        for a in ['ETH','BTC']:
            p=f'/Users/darrenfan/Desktop/SMC数据/{a}USDT_15min.csv'
            if os.path.exists(p):
                df=pd.read_csv(p); df['close']=pd.to_numeric(df['close'],errors='coerce')
                self.data[a]=df.dropna().reset_index(drop=True)
                s=self.data[a]['close'].iloc[-1]
                print(f"  {a}: {len(self.data[a]):,}条 | ${s:,.0f}")

    def _init_models(self):
        try:
            from models.math_core import MathPredictor
            self.math=MathPredictor()
            print(f"  ✅ 数学5引擎")
        except: self.math=None
        try:
            from models.smc_core import SMCEngine
            self.smc_ok=True; print(f"  ✅ SMC6检测器")
        except: self.smc_ok=False
        print()

    def predict(self, asset, h_str):
        h=HORIZONS.get(h_str,96); hn=H_NAMES.get(h_str,f'{h}步')
        if asset.upper() not in self.data: print(f"❌无数据"); return
        df=self.data[asset.upper()]; prices=df['close'].values; spot=prices[-1]
        print(f"\n═══ {asset.upper()} {hn}预测 @ ${spot:,.0f} ═══\n")

        # SMC
        if self.smc_ok:
            from models.smc_core import SMCEngine
            s=SMCEngine(df.tail(2000)).analyze()
            de='🟢' if s['direction']=='BULLISH' else ('🔴' if s['direction']=='BEARISH' else '⚪')
            print(f"  SMC: {de} {s['direction']} B:{s['bull_score']:.1f}/S:{s['bear_score']:.1f}")

        # Math
        if self.math:
            pred,lo,hi,params=self.math.predict(prices,h)
            math_p=pred[-1]; math_dir=1 if math_p>spot else -1
            ch=(math_p-spot)/spot*100
            print(f"  数学: {'🟢' if math_dir>0 else '🔴'} ${math_p:,.0f} ({ch:+.1f}%) [{lo[-1]:,.0f}~{hi[-1]:,.0f}]")
            regimes=set(p.get('regime','?') for p in params.values())
            print(f"   体制: {', '.join(sorted(regimes))}")

        # Final
        d='看涨' if math_p>spot*1.02 else ('看跌' if math_p<spot*0.98 else '横盘')
        print(f"\n  📌 {hn}方向: {d}")

    def interactive(self):
        while True:
            try:
                c=input("Oracle> ").strip().lower()
                if c in('q','quit','exit'): break
                p=c.split()
                if len(p)>=2: self.predict(p[0],p[1])
                elif len(p)==1 and p in HORIZONS: self.predict('ETH',p)
                else: print("eth/btc 1d/3d/1w/1m | q")
            except KeyboardInterrupt: break
            except Exception as e: print(f"❌ {e}")
        print("👋")

if __name__=='__main__':
    o=OracleV2()
    if len(sys.argv)>=3: o.predict(sys.argv[1],sys.argv[2])
    else: o.interactive()
