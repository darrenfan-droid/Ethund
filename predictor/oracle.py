#!/usr/bin/env python3
"""
🧠 Oracle — ETH/BTC 超级预测机器人 v1.0
用法: python oracle.py          # 交互模式
      python oracle.py eth 1d   # 快速预测
      python oracle.py btc 1w   # 快速预测
"""
import sys, os, numpy as np, pandas as pd
from datetime import datetime
sys.path.insert(0, os.path.dirname(__file__))

BOLD='\033[1m';CYAN='\033[96m';GREEN='\033[92m';RED='\033[91m';YELLOW='\033[93m';RESET='\033[0m'
HORIZONS={'1d':96,'3d':288,'1w':672,'1m':2880}
H_NAMES={'1d':'1天','3d':'3天','1w':'1周','1m':'1月'}

class Oracle:
    def __init__(self):
        print(f"\n{CYAN}{'='*55}{RESET}")
        print(f"{BOLD}  🔮 Oracle — ETH/BTC 超级预测机器人 v1.0{RESET}")
        print(f"{CYAN}{'='*55}{RESET}")
        self.data={}
        for asset in ['ETH','BTC']:
            path=f'/Users/darrenfan/Desktop/SMC数据/{asset}USDT_15min.csv'
            if os.path.exists(path):
                df=pd.read_csv(path); df['close']=pd.to_numeric(df['close'],errors='coerce')
                self.data[asset]=df.dropna().reset_index(drop=True)
                print(f"  {asset}: {len(self.data[asset]):,}条15min | ${self.data[asset]['close'].min():.0f}-${self.data[asset]['close'].max():.0f}")
        from models.math_core import MathPredictor
        self.math=MathPredictor()
        print(f"  ✅ 数学模型:5个 分数阶/Langevin/Edgeworth/熵/微分几何")
        print(f"  ✅ SMC引擎:6个检测器 OB/FVG/Sweep/Breaker/ChoCH/OI背离")
        print()

    def predict(self, asset, horizon_str):
        horizon=HORIZONS.get(horizon_str,96); h_name=H_NAMES.get(horizon_str,f'{horizon}步')
        if asset.upper() not in self.data:
            print(f"  ❌ 无{asset}数据"); return
        df=self.data[asset.upper()]; prices=df['close'].values; spot=prices[-1]
        print(f"\n{BOLD}═══ {asset.upper()} {h_name}预测 @ ${spot:,.0f} ═══{RESET}\n")

        # SMC
        from models.smc_core import SMCEngine
        smc=SMCEngine(df.tail(2000)); smc_r=smc.analyze()
        dir_e='🟢'if smc_r['direction']=='BULLISH'else('🔴'if smc_r['direction']=='BEARISH'else'⚪')
        print(f"  {dir_e} SMC: {smc_r['direction']} B:{smc_r['bull_score']:.1f}vsS:{smc_r['bear_score']:.1f} 置信:{smc_r['confidence']:.0%}")
        if smc_r['signals']['choch']:
            for c in smc_r['signals']['choch']: print(f"    ⚡ ChoCh: {c['type']}")

        # Math
        print(f"\n  🧮 数学模型集成...")
        math_pred,math_lo,math_hi,math_params=self.math.predict(prices,horizon)
        adj=1.0
        if smc_r['direction']=='BULLISH':adj=1.0+smc_r['confidence']*0.1
        elif smc_r['direction']=='BEARISH':adj=1.0-smc_r['confidence']*0.1
        ensemble=adj*math_pred; ensemble_lo=math_lo; ensemble_hi=math_hi

        # Results
        print(f"\n{BOLD}{'─'*50}{RESET}")
        print(f"{BOLD}  📈 {asset.upper()} {h_name}预测{RESET}")
        print(f"{BOLD}{'─'*50}{RESET}")
        ms={'1d':[-1],'3d':[-1,95,191],'1w':[-1,191,383,575],'1m':[-1,287,671,1343,2015,2687]}
        for s in ms.get(horizon_str,[-1]):
            if s<len(ensemble):
                v=ensemble[s];lo=ensemble_lo[s];hi=ensemble_hi[s];ch=(v-spot)/spot*100
                d=max(1,int(s/96));l=f'Day{d}'if horizon_str!='1d'else'24h后'
                c=GREEN if ch>0 else(RED if ch<-2 else YELLOW)
                print(f"  {l:6s}: {c}${v:,.0f} ({ch:+.1f}%) [{lo:,.0f}~{hi:,.0f}]{RESET}")

        # Regime
        regimes=set(p.get('regime','?') for p in math_params.values())
        print(f"\n  体制: {', '.join(sorted(regimes))}")
        lp=ensemble[-1]
        pd='看涨' if lp>spot*1.02 else('看跌' if lp<spot*0.98 else'横盘')
        if smc_r['direction']=='BULLISH' and pd=='看涨': print(f"  ✅ 数学+SMC双确认→偏多")
        elif smc_r['direction']=='BEARISH' and pd=='看跌': print(f"  ✅ 数学+SMC双确认→偏空")
        else: print(f"  ⚠️ 数学/SMC信号不一致→谨慎")
        print(f"  📌 {h_name}方向: {pd} | 区间: ${ensemble_lo[-1]:,.0f}~${ensemble_hi[-1]:,.0f}")
        print()

    def interactive(self):
        while True:
            try:
                cmd=input(f"{CYAN}Oracle> {RESET}").strip().lower()
                if cmd in('q','quit','exit'):break
                if cmd in('h','help'):print("  eth/btc 1d/3d/1w/1m | q退出");continue
                p=cmd.split()
                if len(p)>=2:self.predict(p[0],p[1])
                elif len(p)==1 and p[0] in HORIZONS:self.predict('ETH',p[0])
                else:print("  用法: eth 1d | btc 1w | q")
            except KeyboardInterrupt:break
            except Exception as e:print(f"  ❌ {e}")
        print(f"\n  👋 Oracle关闭")

if __name__=='__main__':
    oracle=Oracle()
    if len(sys.argv)>=3:oracle.predict(sys.argv[1],sys.argv[2])
    else:oracle.interactive()
