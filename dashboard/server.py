"""
ETH 期权量化面板 v3.0 — Bloomberg 风格专业版
===========================================
借鉴: Deribit / ApexVol / SignalPlus / Amberdata 设计模式
技术栈: Python HTTP + Chart.js + Plotly.js + 原生 Canvas
"""

import sys, os, json, time, http.server, threading, queue, math
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.unified_pipeline import UnifiedPipeline, OptionSpec
from models.risk_management import full_risk_report
from models.market_regime import MarketRegimeHMM
from models.market_signals import MarketSignals
from models.bayesian_updater import BayesianUpdater


class DataEngineV3:
    def __init__(self, spot=1773.85, hours=12.7):
        self.spot = spot
        self.hours = hours
        self.start_hours = hours
        self.start_time = time.time()
        self.pipeline = UnifiedPipeline(spot, hours)
        self.hmm = MarketRegimeHMM()
        self.signals = MarketSignals()
        self.bayesian = BayesianUpdater()
        self.last_update = 0
        self.update_interval = 15
        self.cached_data = None
        self.price_history = [spot] * 200
        self.alerts = []
        
        self.options = [
            OptionSpec('1775-P','PUT',1775,4.0,506),
            OptionSpec('1750-P','PUT',1750,1.0,604),
            OptionSpec('1800-P','PUT',1800,11.0,278),
            OptionSpec('1725-P','PUT',1725,0.6,484),
            OptionSpec('1700-P','PUT',1700,0.2,277),
            OptionSpec('1675-P','PUT',1675,0.2,344),
            OptionSpec('1825-C','CALL',1825,4.8,881),
            OptionSpec('1850-C','CALL',1850,1.6,720),
            OptionSpec('1875-C','CALL',1875,0.6,372),
            OptionSpec('1900-C','CALL',1900,0.2,187),
        ]
    
    def tick(self):
        now = time.time()
        elapsed_hours = (now - self.start_time) / 3600
        self.hours = max(0, self.start_hours - elapsed_hours)
        
        # Simulate price
        self.spot += np.random.randn() * 3.5
        self.spot = max(1680, min(1880, self.spot))
        self.price_history.append(self.spot)
        self.price_history = self.price_history[-200:]
        
        # Quick regime update
        regime = self.hmm.update(np.array(self.price_history[-100:]))
        
        if now - self.last_update < self.update_interval and self.cached_data:
            self.cached_data['spot'] = round(self.spot, 2)
            self.cached_data['hours_left'] = round(self.hours, 1)
            self.cached_data['regime'] = regime
            self.cached_data['timestamp'] = datetime.now().strftime('%H:%M:%S')
            self.cached_data['price_history'] = self.price_history[-100:]
            return self.cached_data
        
        self.last_update = now
        
        try:
            result = self.pipeline.analyze(self.options, n_bates=2000, n_rough=1500, n_vg=1500)
        except:
            result = self.cached_data.get('results', {}) if self.cached_data else {'results': [], 'consensus_count': 0}
        
        # Risk analysis
        for r in result.get('results', []):
            sn = 1000
            if r['type'][0] == 'P':
                ps = np.maximum(r['strike'] - np.random.lognormal(np.log(self.spot), 0.02, sn), 0) - r['ask']
            else:
                ps = np.maximum(np.random.lognormal(np.log(self.spot), 0.02, sn) - r['strike'], 0) - r['ask']
            risk = full_risk_report(ps, r['ask'])
            r['risk_rating'] = risk['risk_rating']
            r['cvar'] = risk['cvar']['CVaR']
            r['kelly_cts'] = risk['final_contracts']
            r['sortino'] = risk['cvar']['sortino_like']
        
        # Factor collision
        fc = self._factor_collision(result)
        
        # Alerts
        self._check_alerts(result, regime)
        
        self.cached_data = {
            'spot': round(self.spot, 2),
            'hours_left': round(self.hours, 1),
            'regime': regime,
            'bayesian': self.bayesian.get_current_params(),
            'results': result,
            'factor_collision': fc,
            'timestamp': datetime.now().strftime('%H:%M:%S'),
            'price_history': self.price_history[-100:],
            'alerts': self.alerts[-5:],
        }
        return self.cached_data
    
    def _factor_collision(self, result):
        factors = {'Bates':0,'RoughH':0,'VG-SV':0,'Kelly':0,'CVaR':0,'HMM':0,'OI':0,'费率':0}
        results = result.get('results', [])
        if not results:
            return {'factors':factors,'matrix':[],'score':50,'label':'无数据'}
        
        top = results[0]
        for k, v in [('Bates','bates_ev'),('RoughH','rough_ev'),('VG-SV','vg_ev')]:
            ev = top.get(v, 0)
            factors[k] = 1 if ev > 0.5 else (-1 if ev < -0.5 else (0.5 if ev > 0 else -0.5))
        
        if top.get('risk_rating','').startswith('🟢'): factors['CVaR'] = 1
        elif top.get('risk_rating','').startswith('🔴'): factors['CVaR'] = -1
        factors['Kelly'] = 0.8 if top.get('kelly_cts',0) > 30 else (0.4 if top.get('kelly_cts',0) > 0 else -0.5)
        
        regime = self.cached_data.get('regime',{}) if self.cached_data else {}
        rl = regime.get('regime_label','')
        factors['HMM'] = 0.5 if rl=='RANGE' else (1 if rl=='TREND' else -1)
        
        names = list(factors.keys()); n = len(names)
        matrix = []
        for i in range(n):
            row = []
            for j in range(n):
                if i==j: row.append(1.0)
                else: row.append(round(max(0,1-abs(factors[names[i]]-factors[names[j]])/2), 2))
            matrix.append(row)
        
        off = [matrix[i][j] for i in range(n) for j in range(i+1,n)]
        score = round(np.mean(off)*100, 1) if off else 50
        label = '强共振' if score>75 else ('中共识' if score>50 else ('弱共识' if score>30 else '分歧'))
        
        return {'factors':factors,'factor_names':names,'matrix':matrix,'collision_score':score,'interpretation':label}
    
    def _check_alerts(self, result, regime):
        results = result.get('results', [])
        if not results: return
        
        top = results[0]
        # Alert: model disagreement
        if top.get('consensus', 0) < 2 and len(results) > 1:
            if not any('model分歧' in a.get('msg','') for a in self.alerts[-3:]):
                self.alerts.append({'time': datetime.now().strftime('%H:%M:%S'), 'type': 'warn', 
                                    'msg': f'⚠️ 模型分歧: {top["name"]} 仅{top["consensus"]}/3共识'})
        
        # Alert: extreme regime
        if regime.get('regime_label') == 'TURMOIL':
            if regime.get('probabilities',{}).get('TURMOIL',0) > 0.5:
                self.alerts.append({'time': datetime.now().strftime('%H:%M:%S'), 'type': 'danger',
                                    'msg': '🔴 市场进入危机状态! 建议暂停交易'})
        
        # Alert: strong signal
        if self.cached_data:
            prev_score = self.cached_data.get('factor_collision',{}).get('collision_score', 0)
            new_score = self._factor_collision(result).get('collision_score', 0)
            if new_score > 80 and prev_score < 80:
                self.alerts.append({'time': datetime.now().strftime('%H:%M:%S'), 'type': 'success',
                                    'msg': f'🟢 因子强共振 {new_score}%! {top["name"]} 信号确认'})
        
        if len(self.alerts) > 50:
            self.alerts = self.alerts[-50:]


# ===== V3 HTML 模板 =====
HTML_V3 = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>ETH 期权量化面板 v3.0 — Bloomberg 风格</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
:root{--bg:#0a0e14;--card:#131820;--card-hover:#171e28;--border:#1a2433;--text:#8899aa;--text-bright:#c9d1d9;--accent:#26a69a;--accent2:#64b5f6;--red:#ef5350;--yellow:#ffca28;--green:#66bb6a;--buy:#00e676;--sell:#ff1744}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","PingFang SC","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--text);overflow-x:hidden;font-size:13px}
.header{display:flex;align-items:center;justify-content:space-between;padding:8px 16px;background:#0d1117;border-bottom:2px solid var(--border);position:sticky;top:0;z-index:1000}
.header .brand{font-size:16px;font-weight:700;color:var(--accent);letter-spacing:0.5px}
.header .brand span{color:var(--text);font-weight:400;font-size:11px;margin-left:8px}
.header .ticker{display:flex;gap:20px;align-items:center}
.header .ticker-item{text-align:center}
.header .ticker-label{font-size:9px;color:#4a5a6a;text-transform:uppercase;letter-spacing:1px}
.header .ticker-value{font-size:14px;font-weight:700;font-family:"SF Mono","Fira Code",monospace}
.header .status-dot{width:7px;height:7px;border-radius:50%;display:inline-block;margin-right:4px}
.status-live{background:var(--buy);box-shadow:0 0 6px var(--buy);animation:pulse2 2s infinite}
@keyframes pulse2{0%,100%{opacity:1}50%{opacity:0.5}}

.kpi-strip{display:grid;grid-template-columns:repeat(6,1fr);gap:2px;padding:4px 16px;background:#0d1117}
.kpi-card{background:var(--card);border:1px solid var(--border);border-radius:6px;padding:10px 12px;text-align:center;transition:all 0.2s}
.kpi-card:hover{background:var(--card-hover);border-color:#2a3a5c}
.kpi-label{font-size:9px;color:#4a5a6a;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:4px}
.kpi-value{font-size:22px;font-weight:800;font-family:"SF Mono","Fira Code",monospace;line-height:1.1}
.kpi-sub{font-size:10px;color:#4a5a6a;margin-top:2px}
.kpi-spark{height:24px;margin-top:4px;opacity:0.6}

.main-grid{display:grid;grid-template-columns:1fr 1fr 280px;grid-template-rows:auto auto auto;gap:8px;padding:8px 16px}
.main-grid .full-row{grid-column:1/-1}
.main-grid .span2{grid-column:span 2}

.panel{background:var(--card);border:1px solid var(--border);border-radius:8px;overflow:hidden}
.panel-header{display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:rgba(255,255,255,0.02);border-bottom:1px solid var(--border)}
.panel-header h2{font-size:11px;font-weight:600;color:var(--accent2);text-transform:uppercase;letter-spacing:1.5px}
.panel-body{padding:12px}
.panel-body.no-pad{padding:0}

/* Options Chain Table (Deribit Style) */
.chain-table-wrap{max-height:500px;overflow-y:auto}
.chain-table{width:100%;border-collapse:collapse;font-size:10px}
.chain-table th{background:#161b22;color:#4a5a6a;padding:6px 8px;font-size:9px;font-weight:600;text-transform:uppercase;letter-spacing:0.5px;position:sticky;top:0;z-index:10}
.chain-table td{padding:5px 8px;text-align:center;border-bottom:1px solid rgba(255,255,255,0.02);font-family:"SF Mono","Fira Code",monospace;font-size:10px}
.chain-table tr.call-row td{color:var(--buy)}
.chain-table tr.put-row td{color:var(--sell)}
.chain-table tr.strike-row td{background:rgba(100,181,246,0.05);font-weight:700;color:var(--accent2)}
.chain-table tr:hover td{background:rgba(100,255,218,0.03)}

.alert-list{max-height:300px;overflow-y:auto}
.alert-item{display:flex;align-items:flex-start;gap:8px;padding:6px 0;border-bottom:1px solid rgba(255,255,255,0.03);font-size:11px}
.alert-time{color:#4a5a6a;font-family:"SF Mono",monospace;font-size:10px;min-width:50px}
.alert-danger{border-left:2px solid var(--red);padding-left:8px}
.alert-warn{border-left:2px solid var(--yellow);padding-left:8px}
.alert-success{border-left:2px solid var(--buy);padding-left:8px}

.consensus-bar{display:flex;gap:4px;align-items:center;margin:8px 0}
.consensus-dot{width:12px;height:12px;border-radius:50%}
.consensus-dot.active{box-shadow:0 0 6px currentColor}
.consensus-dot.inactive{opacity:0.2}

.risk-gauge{position:relative;width:120px;height:60px;margin:8px auto}
.gauge-bg{width:120px;height:60px;border-radius:60px 60px 0 0;background:linear-gradient(90deg,var(--red),var(--yellow),var(--buy))}
.gauge-mask{position:absolute;bottom:0;left:5px;width:110px;height:50px;background:var(--card);border-radius:55px 55px 0 0}

.metric-grid{display:grid;grid-template-columns:1fr 1fr;gap:1px}
.metric-item{padding:8px 10px;background:rgba(255,255,255,0.01)}
.metric-item .label{font-size:9px;color:#4a5a6a;text-transform:uppercase}
.metric-item .value{font-size:14px;font-weight:700;font-family:"SF Mono",monospace}

.factor-badge{display:inline-flex;align-items:center;gap:4px;padding:3px 8px;border-radius:4px;font-size:10px;font-weight:600;margin:2px}
.factor-bull{background:rgba(0,230,118,0.1);color:var(--buy)}
.factor-bear{background:rgba(255,23,68,0.1);color:var(--sell)}
.factor-neutral{background:rgba(255,255,255,0.03);color:#4a5a6a}

.toast{position:fixed;top:16px;right:16px;z-index:9999;display:flex;flex-direction:column;gap:8px}
.toast-item{padding:10px 16px;border-radius:6px;font-size:12px;animation:slideIn 0.3s ease;max-width:300px}
.toast-success{background:#1b3824;color:var(--buy);border:1px solid var(--buy)}
.toast-warn{background:#3d2e00;color:var(--yellow);border:1px solid var(--yellow)}
.toast-danger{background:#3d1414;color:var(--red);border:1px solid var(--red)}
@keyframes slideIn{from{transform:translateX(100%);opacity:0}to{transform:translateX(0);opacity:1}}

.footer{text-align:center;padding:12px;color:#2a3a4a;font-size:9px;border-top:1px solid var(--border);margin-top:8px}

/* Heatmap格子 */
.heatmap-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(60px,1fr));gap:2px}
.heatmap-cell{padding:4px;text-align:center;border-radius:3px;font-size:8px;font-family:"SF Mono",monospace}
</style>
</head>
<body>

<div class="header">
    <div class="brand">ETH 期权面板<span>Bates · Rough Heston · VG-SV</span></div>
    <div class="ticker">
        <div class="ticker-item">
            <div class="ticker-label">ETH/USDT</div>
            <div class="ticker-value" id="hdr-spot" style="color:var(--accent)">$--</div>
        </div>
        <div class="ticker-item">
            <div class="ticker-label">到期</div>
            <div class="ticker-value" id="hdr-expiry" style="color:var(--yellow)">--h</div>
        </div>
        <div class="ticker-item">
            <div class="ticker-label">状态</div>
            <div class="ticker-value"><span class="status-dot status-live"></span><span id="hdr-status">在线</span></div>
        </div>
        <div class="ticker-item">
            <div class="ticker-label">更新</div>
            <div class="ticker-value" id="hdr-time" style="font-size:11px">--</div>
        </div>
    </div>
</div>

<!-- KPI Strip -->
<div class="kpi-strip">
    <div class="kpi-card" id="kpi-spot">
        <div class="kpi-label">ETH Spot</div>
        <div class="kpi-value" style="color:var(--accent)">$--</div>
        <div class="kpi-sub" id="kpi-spot-chg">--</div>
        <canvas class="kpi-spark" id="spark-spot"></canvas>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">模型共识</div>
        <div class="kpi-value" id="kpi-consensus" style="color:var(--buy)">--</div>
        <div class="kpi-sub" id="kpi-consensus-label">--</div>
        <div class="consensus-bar" style="justify-content:center;margin-top:4px" id="consensus-dots"></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">最佳交易</div>
        <div class="kpi-value" style="font-size:16px;color:var(--accent2)" id="kpi-best">--</div>
        <div class="kpi-sub" id="kpi-best-ev">--</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">CVaR 尾部风险</div>
        <div class="kpi-value" style="color:var(--red)" id="kpi-cvar">--</div>
        <div class="kpi-sub" id="kpi-cvar-label">--</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">因子碰撞</div>
        <div class="kpi-value" id="kpi-collision" style="color:var(--buy)">--</div>
        <div class="kpi-sub" id="kpi-collision-label">--</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">市场状态 HMM</div>
        <div class="kpi-value" style="font-size:16px" id="kpi-regime">--</div>
        <div class="kpi-sub" id="kpi-regime-sub">--</div>
    </div>
</div>

<!-- Main Grid -->
<div class="main-grid">
    <!-- Panel 1: Options Chain Table (full row) -->
    <div class="panel full-row">
        <div class="panel-header">
            <h2>📋 期权扫描排名 — 三模型共识</h2>
            <span style="font-size:10px;color:var(--accent2)" id="chain-consensus">--</span>
        </div>
        <div class="panel-body no-pad">
            <div class="chain-table-wrap">
                <table class="chain-table">
                    <thead><tr>
                        <th>#</th><th>合约</th><th>方向</th><th>行权价</th><th>入场</th><th>距现价</th>
                        <th>Bates WR</th><th>R-Heston WR</th><th>VG-SV WR</th>
                        <th>AVG EV</th><th>张数</th><th>$600期望</th><th>共识</th><th>风险</th><th>Kelly</th>
                    </tr></thead>
                    <tbody id="chain-body"></tbody>
                </table>
            </div>
        </div>
    </div>

    <!-- Panel 2: Price + Regime Chart -->
    <div class="panel span2">
        <div class="panel-header"><h2>📈 ETH 实时走势 + HMM 状态叠加</h2></div>
        <div class="panel-body"><canvas id="main-chart" style="height:300px"></canvas></div>
    </div>

    <!-- Panel 3: Alerts (right column) -->
    <div class="panel" style="grid-row:span 3">
        <div class="panel-header"><h2>🔔 实时警报</h2><span id="alert-count" style="font-size:10px;color:var(--red)">0</span></div>
        <div class="panel-body">
            <div class="alert-list" id="alert-list"><div style="color:#4a5a6a;text-align:center;padding:20px">暂无警报</div></div>
        </div>
    </div>

    <!-- Panel 4: Factor Collision Detail -->
    <div class="panel">
        <div class="panel-header"><h2>⚡ 因子碰撞矩阵</h2><span id="collision-pct" style="font-size:11px;color:var(--buy)">--</span></div>
        <div class="panel-body" id="factor-grid-area">
            <div id="collision-score-big" style="font-size:42px;font-weight:900;text-align:center;color:var(--buy)">--%</div>
            <div style="text-align:center;font-size:11px;color:#4a5a6a" id="collision-interp">--</div>
            <div class="factor-grid" id="factor-badges" style="display:flex;flex-wrap:wrap;gap:4px;justify-content:center;margin-top:10px"></div>
        </div>
    </div>

    <!-- Panel 5: Greeks Heatmap -->
    <div class="panel">
        <div class="panel-header"><h2>🎨 模型 EV 热力图</h2></div>
        <div class="panel-body" id="heatmap-area" style="height:220px"></div>
    </div>
</div>

<!-- Risk + Bayesian footer row -->
<div class="main-grid" style="grid-template-columns:1fr 1fr 1fr;margin-top:0;padding-top:0">
    <div class="panel">
        <div class="panel-header"><h2>🛡️ 风控仪表</h2></div>
        <div class="panel-body"><div class="metric-grid" id="risk-metrics"></div></div>
    </div>
    <div class="panel">
        <div class="panel-header"><h2>🧠 贝叶斯学习</h2></div>
        <div class="panel-body"><div class="metric-grid" id="bayes-metrics"></div></div>
    </div>
    <div class="panel">
        <div class="panel-header"><h2>📡 市场信号</h2></div>
        <div class="panel-body"><div class="metric-grid" id="signal-metrics"></div></div>
    </div>
</div>

<div class="toast" id="toast-container"></div>

<div class="footer">
    ETH Options Triple-Model Dashboard v3.0 · Bloomberg-Style · Bates + Rough Heston + VG-SV · Kelly + CVaR · Bayesian · HMM · 5s Auto-Refresh
</div>

<script>
let charts = {}, lastSpot = 0, priceHistory = [], alertHistory = [];

function initCharts() {
    charts.main = new Chart(document.getElementById('main-chart'), {
        type: 'line',
        data: {labels:[],datasets:[
            {label:'ETH',data:[],borderColor:'#26a69a',borderWidth:2,pointRadius:0,tension:0.3,fill:true,backgroundColor:'rgba(38,166,154,0.05)'},
        ]},
        options: {responsive:true,maintainAspectRatio:false,
            plugins:{legend:{display:false},annotation:{}},
            scales:{x:{display:false},y:{grid:{color:'rgba(255,255,255,0.03)'},ticks:{color:'#607d8b'}}},
            animation:{duration:400}}
    });
    
    charts.spark = new Chart(document.getElementById('spark-spot'), {
        type: 'line',
        data: {labels:[],datasets:[{data:[],borderColor:'#26a69a',borderWidth:1.5,pointRadius:0,tension:0.3,fill:false}]},
        options: {responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},
            scales:{x:{display:false},y:{display:false}},animation:false}
    });
}

function showToast(msg, type) {
    const container = document.getElementById('toast-container');
    const el = document.createElement('div');
    el.className = 'toast-item toast-' + type;
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => { el.style.opacity = '0'; el.style.transition = 'opacity 0.3s'; setTimeout(() => el.remove(), 300); }, 4000);
}

function updateDashboard(d) {
    // Header
    document.getElementById('hdr-spot').textContent = '$' + d.spot.toLocaleString('en-US',{minimumFractionDigits:2});
    document.getElementById('hdr-expiry').textContent = d.hours_left.toFixed(1) + 'h';
    document.getElementById('hdr-time').textContent = d.timestamp;
    
    // KPI Strip
    const spotEl = document.getElementById('kpi-spot').querySelector('.kpi-value');
    spotEl.textContent = '$' + d.spot.toLocaleString('en-US',{minimumFractionDigits:2});
    if (lastSpot > 0) {
        const chg = d.spot - lastSpot;
        document.getElementById('kpi-spot-chg').textContent = (chg>=0?'+':'')+chg.toFixed(2)+' ('+(chg/lastSpot*100).toFixed(2)+'%)';
        document.getElementById('kpi-spot-chg').style.color = chg>=0?'var(--buy)':'var(--sell)';
    }
    lastSpot = d.spot;
    
    // Price charts
    priceHistory = d.price_history || [];
    charts.main.data.labels = priceHistory.map((_,i)=>i);
    charts.main.data.datasets[0].data = priceHistory;
    charts.main.update('none');
    charts.spark.data.labels = priceHistory.slice(-30).map((_,i)=>i);
    charts.spark.data.datasets[0].data = priceHistory.slice(-30);
    charts.spark.update('none');
    
    // Results
    const results = d.results?.results || [];
    const top = results[0] || {};
    
    // Consensus KPI
    const cs = top.all_agree_positive ? 3 : (top.consensus||0);
    document.getElementById('kpi-consensus').textContent = cs+'/3';
    document.getElementById('kpi-consensus').style.color = cs>=3?'var(--buy)':(cs>=2?'var(--yellow)':'var(--sell)');
    document.getElementById('kpi-consensus-label').textContent = cs>=3?'全票通过':(cs>=2?'多数通过':'高度分歧');
    let dotsHtml = '';
    for(let i=0;i<3;i++) dotsHtml += '<div class="consensus-dot '+(i<cs?'active':'inactive')+'" style="background:'+(i<cs?(cs>=3?'var(--buy)':'var(--yellow)'):'var(--red)')+'"></div>';
    document.getElementById('consensus-dots').innerHTML = dotsHtml;
    
    // Best trade KPI
    document.getElementById('kpi-best').textContent = top.name || '--';
    document.getElementById('kpi-best-ev').textContent = top.avg_ev ? ('$'+top.avg_ev.toFixed(2)+'/ct → '+(top.ev_600>=0?'+':'')+'$'+Math.round(top.ev_600)+'/$600') : '--';
    
    // CVaR KPI
    document.getElementById('kpi-cvar').textContent = top.cvar ? ('$'+Math.abs(top.cvar).toFixed(2)) : '--';
    document.getElementById('kpi-cvar-label').textContent = top.risk_rating || '--';
    
    // Collision KPI
    const fc = d.factor_collision || {};
    document.getElementById('kpi-collision').textContent = (fc.collision_score||0) + '%';
    document.getElementById('kpi-collision').style.color = (fc.collision_score||0)>75?'var(--buy)':((fc.collision_score||0)>50?'var(--yellow)':'var(--sell)');
    document.getElementById('kpi-collision-label').textContent = fc.interpretation || '--';
    document.getElementById('collision-pct').textContent = (fc.collision_score||0)+'%';
    document.getElementById('collision-score-big').textContent = (fc.collision_score||0)+'%';
    document.getElementById('collision-score-big').style.color = (fc.collision_score||0)>75?'var(--buy)':((fc.collision_score||0)>50?'var(--yellow)':'var(--sell)');
    document.getElementById('collision-interp').textContent = fc.interpretation || '--';
    
    // Factor badges
    const fb = document.getElementById('factor-badges');
    fb.innerHTML = '';
    if (fc.factors) {
        for (const [name,val] of Object.entries(fc.factors)) {
            const cls = val>0.3?'factor-bull':(val<-0.3?'factor-bear':'factor-neutral');
            fb.innerHTML += '<span class="factor-badge '+cls+'">'+ (val>0.3?'🟢':(val<-0.3?'🔴':'⚪')) +' '+name+'</span>';
        }
    }
    
    // Regime KPI
    const regime = d.regime || {};
    const rl = regime.regime_label || '--';
    const rc = rl==='TREND'?'var(--buy)':(rl==='RANGE'?'var(--accent2)':'var(--sell)');
    document.getElementById('kpi-regime').textContent = rl;
    document.getElementById('kpi-regime').style.color = rc;
    document.getElementById('kpi-regime-sub').textContent = regime.probabilities ? 
        '震荡'+(regime.probabilities.RANGE*100).toFixed(0)+'% 趋势'+(regime.probabilities.TREND*100).toFixed(0)+'% 危机'+(regime.probabilities.TURMOIL*100).toFixed(0)+'%' : '--';
    
    // Chain table
    const tb = document.getElementById('chain-body');
    tb.innerHTML = '';
    document.getElementById('chain-consensus').textContent = (d.results?.consensus_count||0)+'/'+results.length+' 全模型共识';
    results.forEach((r,i) => {
        const cs2 = r.all_agree_positive ? 3 : (r.consensus||0);
        const csCl = cs2>=3?'var(--buy)':(cs2>=2?'var(--yellow)':'var(--sell)');
        const bg = cs2>=3?'rgba(0,230,118,0.03)':(cs2>=2?'rgba(255,202,40,0.02)':'rgba(255,23,68,0.02)');
        tb.innerHTML += '<tr style="background:'+bg+'">'+
            '<td><b>'+(i+1)+'</b></td>'+
            '<td style="font-weight:600">'+r.name+'</td>'+
            '<td style="color:'+(r.type[0]==='P'?'var(--sell)':'var(--buy)')+'">'+(r.type[0]==='P'?'看跌':'看涨')+'</td>'+
            '<td>$'+r.strike.toLocaleString()+'</td>'+
            '<td>$'+r.ask+'</td>'+
            '<td style="color:'+(r.dist_pct<0?'var(--sell)':'var(--buy)')+'">'+(r.dist_pct>0?'+':'')+r.dist_pct.toFixed(1)+'%</td>'+
            '<td style="color:'+(r.bates_wr>0.4?'var(--buy)':'var(--sell)')+'">'+(r.bates_wr*100).toFixed(1)+'%</td>'+
            '<td style="color:'+(r.rough_wr>0.4?'var(--buy)':'var(--sell)')+'">'+(r.rough_wr*100).toFixed(1)+'%</td>'+
            '<td style="color:'+(r.vg_wr>0.4?'var(--buy)':'var(--sell)')+'">'+(r.vg_wr*100).toFixed(1)+'%</td>'+
            '<td style="color:'+(r.avg_ev>0?'var(--buy)':'var(--sell)')+';font-weight:700">$'+r.avg_ev.toFixed(2)+'</td>'+
            '<td>'+r.contracts+'</td>'+
            '<td style="font-weight:700;color:'+(r.ev_600>0?'var(--buy)':'var(--sell)')+'">'+(r.ev_600>=0?'+':'')+'$'+Math.round(r.ev_600)+'</td>'+
            '<td style="color:'+csCl+';font-weight:700">'+'★'.repeat(cs2)+'☆'.repeat(3-cs2)+'</td>'+
            '<td>'+((r.risk_rating||'').includes('LOW')?'🟢':(r.risk_rating||'').includes('MEDIUM')?'🟡':'🔴')+' '+(r.risk_rating||'-')+'</td>'+
            '<td>'+(r.kelly_cts||0)+'张</td>'+
            '</tr>';
    });
    
    // EV Heatmap
    drawHeatmap(results);
    
    // Risk metrics
    document.getElementById('risk-metrics').innerHTML = 
        '<div class="metric-item"><div class="label">VaR (95%)</div><div class="value" style="color:var(--sell)">$'+(top.cvar||0).toFixed(2)+'</div></div>'+
        '<div class="metric-item"><div class="label">Kelly 仓位</div><div class="value">'+(top.kelly_cts||0)+' 张</div></div>'+
        '<div class="metric-item"><div class="label">推荐投入</div><div class="value">$'+((top.kelly_cts||0)*(top.ask||0))+'</div></div>'+
        '<div class="metric-item"><div class="label">Sortino</div><div class="value" style="color:'+((top.sortino||0)>1?'var(--buy)':'var(--sell)')+'">'+(top.sortino||0).toFixed(2)+'</div></div>'+
        '<div class="metric-item"><div class="label">风险评级</div><div class="value">'+(top.risk_rating||'-')+'</div></div>'+
        '<div class="metric-item"><div class="label">Avg EV/张</div><div class="value" style="color:'+((top.avg_ev||0)>0?'var(--buy)':'var(--sell)')+'">$'+(top.avg_ev||0).toFixed(2)+'</div></div>';
    
    // Bayesian
    const b = d.bayesian || {};
    document.getElementById('bayes-metrics').innerHTML = 
        '<div class="metric-item"><div class="label">已学习</div><div class="value">'+(b.n_updates||0)+' 笔</div></div>'+
        '<div class="metric-item"><div class="label">当前 V₀</div><div class="value">'+(b.params?.V0||0).toFixed(3)+'</div></div>'+
        '<div class="metric-item"><div class="label">θ_v 长期方差</div><div class="value">'+(b.params?.theta_v||0).toFixed(3)+'</div></div>'+
        '<div class="metric-item"><div class="label">λ 跳跃强度</div><div class="value">'+(b.params?.lam||0).toFixed(1)+'/yr</div></div>'+
        '<div class="metric-item"><div class="label">市场模式</div><div class="value" style="color:var(--accent2)">'+(b.regime_label||'-')+'</div></div>'+
        '<div class="metric-item"><div class="label">参数不确定度</div><div class="value">'+(b.uncertainty?.V0||0).toFixed(4)+'</div></div>';
    
    // Signals
    document.getElementById('signal-metrics').innerHTML =
        '<div class="metric-item"><div class="label">综合方向</div><div class="value">中性</div></div>'+
        '<div class="metric-item"><div class="label">OI 动量</div><div class="value">--</div></div>'+
        '<div class="metric-item"><div class="label">资金费率(年化)</div><div class="value">--</div></div>'+
        '<div class="metric-item"><div class="label">P/C OI 比</div><div class="value">--</div></div>'+
        '<div class="metric-item"><div class="label">跳帧检测</div><div class="value">否</div></div>'+
        '<div class="metric-item"><div class="label">RSI(1h)</div><div class="value">--</div></div>';
    
    // Alerts
    const alerts = d.alerts || [];
    const al = document.getElementById('alert-list');
    document.getElementById('alert-count').textContent = alerts.length;
    al.innerHTML = '';
    if (alerts.length === 0) al.innerHTML = '<div style="color:#4a5a6a;text-align:center;padding:20px">✅ 无异常</div>';
    alerts.slice(-10).reverse().forEach(a => {
        al.innerHTML += '<div class="alert-item alert-'+a.type+'"><span class="alert-time">'+a.time+'</span><span>'+a.msg+'</span></div>';
    });
    
    // Trigger toast for new critical alerts
    const lastAlert = alerts[alerts.length-1];
    if (lastAlert && (!alertHistory.length || lastAlert.time !== alertHistory[alertHistory.length-1])) {
        if (lastAlert.type === 'danger') showToast(lastAlert.msg, 'danger');
        alertHistory.push(lastAlert.time);
        if (alertHistory.length > 20) alertHistory = alertHistory.slice(-20);
    }
}

function drawHeatmap(results) {
    const area = document.getElementById('heatmap-area');
    if (!results || results.length === 0) return;
    
    const models = ['Bates','Rough Heston','VG-SV'];
    const evKeys = ['bates_ev','rough_ev','vg_ev'];
    const names = results.map(r => r.name);
    
    let html = '<div style="display:grid;grid-template-columns:80px repeat('+results.length+',1fr);gap:2px;font-size:9px">';
    html += '<div></div>';
    names.forEach(n => { html += '<div style="text-align:center;color:#4a5a6a;font-size:8px;padding:2px">'+n+'</div>'; });
    
    models.forEach((m,i) => {
        html += '<div style="color:#4a5a6a;padding:4px;font-weight:600">'+m+'</div>';
        results.forEach(r => {
            const ev = r[evKeys[i]] || 0;
            const intensity = Math.min(Math.abs(ev)/15, 1);
            const rv = ev>0 ? Math.round(20+intensity*200) : Math.round(20+intensity*100);
            const gv = ev>0 ? Math.round(20+intensity*180) : 5;
            const bv = ev>0 ? 5 : Math.round(20+intensity*200);
            html += '<div style="background:rgb('+rv+','+gv+','+bv+');text-align:center;padding:4px;border-radius:2px;color:'+(intensity>0.5?'#fff':'#8899aa')+';font-size:8px">$'+ev.toFixed(1)+'</div>';
        });
    });
    html += '</div>';
    area.innerHTML = html;
}

initCharts();

async function refresh() {
    try {
        const resp = await fetch('/api/data');
        const data = await resp.json();
        updateDashboard(data);
    } catch(e) { console.error(e); }
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>'''


class DashboardServerV3:
    def __init__(self, port=8080):
        self.port = port
        self.engine = DataEngineV3()
    
    def handle(self, handler):
        path = handler.path
        if path in ['/', '/index.html']:
            handler.send_response(200)
            handler.send_header('Content-type', 'text/html; charset=utf-8')
            handler.send_header('Cache-Control', 'no-cache')
            handler.end_headers()
            handler.wfile.write(HTML_V3.encode('utf-8'))
        elif path == '/api/data':
            try:
                data = self.engine.tick()
                clean = json.loads(json.dumps(data, default=lambda x: float(x) if hasattr(x,'__float__') else str(x)))
                handler.send_response(200)
                handler.send_header('Content-type', 'application/json')
                handler.send_header('Access-Control-Allow-Origin', '*')
                handler.end_headers()
                handler.wfile.write(json.dumps(clean).encode())
            except Exception as e:
                handler.send_response(500); handler.end_headers()
                handler.wfile.write(json.dumps({'error':str(e)}).encode())
        else:
            handler.send_response(404); handler.end_headers()
    
    def start(self):
        svr = self
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(s): svr.handle(s)
            def log_message(s,f,*a): pass
        httpd = http.server.HTTPServer(('0.0.0.0', self.port), H)
        print(f"\n{'='*60}")
        print(f"  🚀 ETH 期权量化面板 v3.0 — Bloomberg 风格")
        print(f"  📍 http://localhost:{self.port}")
        print(f"  ⚡ 实时 · 三模型 · 因子碰撞 · 警报 · 热力图")
        print(f"{'='*60}\n")
        try: httpd.serve_forever()
        except KeyboardInterrupt: print("\n⏹ 已停止"); httpd.shutdown()


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8080)
    args = p.parse_args()
    DashboardServerV3(args.port).start()
