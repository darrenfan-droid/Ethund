# ETH 期权量化系统 — 下一步升级路线

> 生成时间: 2026-07-09 12:00 CST  
> 评估者: 量化系统架构师 (subagent)  
> 基于: 实地代码审计 + Python 可行性验证

---

## 1. 现有代码健康检查

### 1.1 模块可导入性

| 模块 | 文件 | 状态 | 备注 |
|------|------|------|------|
| Bates (内联) | `unified_pipeline.py` | ✅ OK | 内嵌在 pipeline 中，20K路径 MC |
| Rough Heston | `rough_heston.py` | ✅ OK | Davies-Harte fBM 生成器可导入 |
| VG-SV | `vg_model.py` | ✅ OK | VG Lévy + Heston SV 可导入 |
| RL Exit | `rl_exit.py` | ✅ OK | Q-Learning 80-state tabular |
| Signature | `signature_features.py` | ✅ OK | 纯 numpy，不依赖 esig |
| Bayesian Updater | `bayesian_updater.py` | ✅ OK | EMA 贝叶斯，轻量级 |
| Risk Management | `risk_management.py` | ✅ OK | 纯函数模块（Kelly/CVaR） |
| Market Regime | `market_regime.py` | ✅ OK | `MarketRegimeHMM` 类 |
| SVI | `svi.py` | ✅ OK | `SVIParams` + 拟合函数 |
| Bayesian SVI | `bayesian_svi.py` | ✅ OK | `BayesianSVIFit` 类 |
| Options Fetcher | `utils/options_fetcher.py` | ✅ OK | `OptionsFetcher` 类，ccxt-based |

### 1.2 关键问题诊断

#### 🔴 问题 1: RL 归一化 Bug（严重）

**位置:** `unified_pipeline.py` → `_compute_option_prices()` 方法，约 L178-184

```python
# 当前代码：用 BS(σ=0.50) 定价所有路径上的期权，然后全局缩放使 t=0 = ask
from scipy.stats import norm
# ... BS pricing with sigma=0.50 ...
# Normalize: ensure price at t=0 equals ask (fixes RL training leak)
if ask > 0 and sn > 0:
    t0_prices = prices[:sn, 0].copy()
    t0_mean = np.mean(t0_prices)
    if abs(t0_mean - ask) > 0.01 and t0_mean > 0.01:
        scale = ask / t0_mean
        prices[:sn, :] *= scale
```

**根因分析:**
- ETH 短期期权 IV 通常在 60-120%，但 `_compute_option_prices` 用固定 `σ=0.50`（50%）定价
- 导致 t=0 BS 价格 ≈ $12.76（以 $3000 ATM put 为例），远低于市场 ask（典型 $25-50）
- 全局缩放因子 `ask/t0_mean ≈ 2-4x` 将所有路径价格等比例放大
- 这等价于**对路径加杠杆**，破坏了路径特征的统计性质
- RL 学到的退出策略实际上在学习"被放大的波动率"，而非真实市场行为

**影响范围:**
- RL Q-Learning 训练数据失真
- Bates/Rough Heston/VG 三模型的 EV 计算均受影响
- 2x 止盈概率被系统性高估

**修复方案:**
- 使用已完成的 SVI/Bayesian SVI 模块拟合 IV 曲面
- 对每条路径的每个时间点，用对应期限和 moneyness 的 IV 插值定价
- 确保 t=0 价格自然匹配 ask，无需缩放
- 或者：直接用 `np.maximum(K-S,0)` 的 payoff 路径替代 BS 价格路径（去掉 BS 中间层）

---

#### 🟡 问题 2: 缺少 `pip install schedule`（非阻塞）

`schedule` 库未安装。数据管线自动化需要安装：
```bash
pip install schedule
```

#### 🟡 问题 3: `esig/iisignature` 不兼容 numpy 2.x

当前 numpy==2.2.6，而 `esig`/`iisignature` 需要 numpy<2。但好消息是 `signature_features.py` 已经是**纯 numpy 实现**，不依赖这两个包。无需解决。

#### 🟢 问题 4: `risk_management.py` 无类封装

当前是纯函数模块（`kelly_fraction`, `cvar_analysis`, `full_risk_report`）。功能完整但缺少面向对象封装，不便集成到 pipeline。低优先级改进。

---

### 1.3 环境状态

```
Python:      3.10
numpy:       2.2.6
scipy:       1.15.3
pandas:      2.3.3
numpyro:     0.19.0 (JAX backend)
jax:         0.6.2
matplotlib:  3.10.9
aiohttp:     3.14.1
websocket:   1.9.0
schedule:    NOT INSTALLED ⚠️
hmmlearn:    NOT INSTALLED (market_regime.py ingests pre-trained params)
numba:       NOT INSTALLED
torch:       NOT INSTALLED
esig:        NOT INSTALLED (not needed — pure numpy signature)
```

---

## 2. 升级项评估矩阵

### 2.1 评分方法论

每个升级项从四个维度打分（1-10）：
- **工作量 (Work):** 估算开发行数 + 集成复杂度（1=极小, 10=极大）
- **价值 (Value):** 对系统整体能力的提升（1=装饰性, 10=结构性）
- **风险 (Risk):** 失败概率 + 引入新 bug 的可能（1=几乎为零, 10=极高）
- **综合分:** `(Value × 2 — Work — Risk) / 2`（价值加权）

### 2.2 评分表

| # | 升级项 | 工作量 | 价值 | 风险 | 综合分 | 依赖项 |
|---|--------|--------|------|------|--------|--------|
| **b** | **修复 RL 归一化 bug** | **2** | **9** | **2** | **7.0** | svi.py, bayesian_svi.py |
| **d** | **实战交易日志 + P&L 追踪** | **2** | **10** | **1** | **8.5** | 无 |
| **e** | 数据管线自动化 (cron) | 3 | 8 | 3 | 5.0 | utils/options_fetcher.py |
| **f** | Dashboard 历史 P&L 面板 | 2 | 8 | 2 | 6.0 | trade_log (d) |
| **c** | 系统化回测框架 | 7 | 10 | 5 | 4.0 | unified_pipeline.py, 全部模型 |
| **g** | 多腿策略优化器 | 5 | 8 | 6 | 2.5 | unified_pipeline.py |
| **a** | Hawkes L4 跳跃模型 | 7 | 8 | 5 | 2.0 | rough_heston.py |
| **h** | 实时价格 + 期权数据推流 | 7 | 6 | 6 | -0.5 | utils/options_fetcher.py |

### 2.3 Python 可行性验证输出

以下是在实际环境中运行的验证结果摘要：

```
--- (a) Hawkes L4 ---
  基础 Hawkes 过程模拟成功（Ogata thinning 算法）
  可集成到 Rough Heston 中替代 Poisson 跳跃
  风险：Hawkes 参数校准需要真实 tick 数据

--- (b) RL norm fix ---
  BS put price (σ=0.50): $12.76
  市场 IV 60-120% → ask 约 $25-50
  scale = ask/t0_mean ≈ 2-4x → 路径被系统性放大
  修复方向明确：用 SVI 曲面替代固定 σ

--- (c) Backtest Framework ---
  现有 7 个策略 .py 文件可作为回测素材
  需要新建 backtests/ 目录 + 统一引擎 + 指标套件

--- (d) Trade Log ---
  SQLite schema 原型验证通过
  包含完整的 trade 生命周期字段

--- (e) Pipeline Cron ---
  schedule 库未安装，pip install 即可
  OptionsFetcher 类可正常调用

--- (f) Dashboard P&L ---
  Dashboard 已有 Chart.js 集成
  只需添加 P&L 时序图 + 累计 P&L + 胜率仪表盘

--- (g) Multi-leg Optimizer ---
  Straddle/Strangle/Butterfly payoff 函数验证通过
  可复用 _compute_option_prices 为每条腿定价

--- (h) Real-time Stream ---
  websocket-client 已安装
  Bybit 提供公开 WS API (wss://stream.bybit.com)
  asyncio 可用于异步推流
```

---

## 3. 优先级分级

### 🔴 立即（本周，7月9日-7月13日）

| 优先级 | 升级项 | 理由 |
|--------|--------|------|
| **P0** | **b) 修复 RL 归一化 bug** | 当前所有模型输出的 EV/胜率都基于错误定价。不修的话后续所有工作建立在不准确基础上。这是**阻塞性 bug**。 |
| **P0** | **d) 实战交易日志 + P&L 追踪** | 零依赖、两天可交付。这是后续 Dashboard P&L 面板和回测验证的**数据基础**。不记日志就无法验证模型。 |

### 🟡 短期（2周，7月14日-7月27日）

| 优先级 | 升级项 | 理由 |
|--------|--------|------|
| **P1** | **f) Dashboard 历史 P&L 面板** | 依赖 (d) 的 trade_log。工作量小（前端 JS 为主），但交付感强，提供视觉反馈闭环。Chart.js 已集成，只需加图表。 |
| **P1** | **e) 数据管线自动化** | `pip install schedule` + 100行 cron 封装。确保数据始终新鲜，支撑策略运行。 |
| **P2** | **c) 系统化回测框架** | 这是**最大价值**的单项升级。但需要 1-2 周专注开发。依赖 (b) 修复后的正确定价。放在短期是合理的——修好 bug 后立即建立验证基础设施。 |

### 🟢 中期（1个月，7月28日-8月10日）

| 优先级 | 升级项 | 理由 |
|--------|--------|------|
| **P3** | **g) 多腿策略优化器** | 扩展策略宇宙。依赖 unified_pipeline 定价，而 unified_pipeline 依赖 (b) 修复。风险中等（多腿 bid-ask spread 侵蚀利润）。 |
| **P3** | **a) Hawkes L4 跳跃模型** | 模型进化 L3→L4。Hawkes 自激励跳跃适配 crypto 的波动聚类特征。但校准需要真实 tick 数据，且 Roug Heston 已有跳跃组件，边际增益有限。 |
| **P4** | **h) 实时数据推流** | 锦上添花。模型验证不需要实时数据，分钟级 polling 已足够。WS 推流在模型验证阶段是过度工程。 |

---

## 4. 依赖关系图

```
(b) RL归一化修复 ─────────────────────┐
                                       ├──→ (c) 回测框架 ──→ (g) 多腿优化器
(d) 交易日志 ──→ (f) Dashboard P&L ────┘
                                       │
(e) 数据管线自动化 ────────────────────┤
                                       │
                                       └──→ (a) Hawkes L4 → (h) 实时推流
                                          (模型进化线，独立于交易线)
```

**关键洞察:**
- **(b) + (d)** 是两条独立的并行线，可以同时开工
- **(b) 是阻塞项**：在归一化 bug 修复前，所有依赖模型定价的升级（c, g, a）都是建立在错误基础上的
- **(d) 是基础设施**：交易日志是 Dashboard P&L 和回测验证的数据源

---

## 5. 具体实施计划

### 5.1 P0: 修复 RL 归一化 bug（预计 2-3 天）

**文件修改:**
- `models/unified_pipeline.py` → `_compute_option_prices()`

**实施方案 A（推荐 — 最小改动）:**
1. 在 `_compute_option_prices` 中，对每条路径的每个时间步，用 SVI 曲面插值得到对应期限和 moneyness 的 IV
2. 用该 IV 替代固定 `σ=0.50` 做 BS 定价
3. t=0 的 IV 应自然匹配 ask → 移除全局缩放代码
4. SVI 参数可从 `bayesian_svi.py` 的 `BayesianSVIFit` 获取

**实施方案 B（备选 — 更激进但更干净）:**
1. 不再用 BS 中间定价，直接用 `np.maximum(K-S_path[:,t], 0)` 作为路径上的期权"内在价值"
2. 将时间价值衰减建模为指数衰减加在内在价值上
3. RL 完全基于 payoff 路径学习，消除 BS 定价模型风险

**验收标准:**
- `_compute_option_prices(ask=X)` 返回的 `prices[:,0]` 均值 = X（误差 < 1%）
- 无需全局缩放
- RL train/evaluate 输出与修复前对比，差异可解释

**预估产出:**
- 修改 ~30 行代码
- 回归测试脚本

---

### 5.2 P0: 实战交易日志 + P&L 追踪（预计 1-2 天）

**新建文件:**
- `models/trade_logger.py` — SQLite 交易日志核心
- `data/trades/` — 日志存储目录

**Schema:**
```sql
CREATE TABLE trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    opened_at TEXT NOT NULL,          -- ISO8601
    closed_at TEXT,
    contract TEXT NOT NULL,           -- "ETH-12JUL-3000-P"
    opt_type TEXT NOT NULL,           -- "PUT" | "CALL"
    strike REAL NOT NULL,
    entry_ask REAL NOT NULL,
    contracts INTEGER NOT NULL,
    budget REAL NOT NULL,
    entry_spot REAL NOT NULL,
    entry_signal TEXT,                -- "triple_model" | "manual"
    model_consensus INTEGER,           -- 0-3
    bates_ev REAL, rough_ev REAL, vg_ev REAL,
    exit_price REAL,
    exit_spot REAL,
    exit_ts TEXT,
    exit_reason TEXT,                  -- "2x_target" | "rl_signal" | "expiry" | "stop_loss" | "manual"
    pnl REAL,
    pnl_pct REAL,
    regime INTEGER,                    -- 0=normal, 1=high_vol, 2=crash
    notes TEXT
);
```

**核心 API:**
```python
class TradeLogger:
    def open_trade(contract, strike, ask, contracts, spot, signal, model_stats) -> int
    def close_trade(trade_id, exit_price, exit_spot, reason) -> dict
    def get_open_positions() -> list
    def get_pnl_history(days=30) -> pd.DataFrame
    def get_stats() -> dict  # total_pnl, win_rate, avg_win, avg_loss, sharpe, max_drawdown
    def export_csv(filepath)
```

**预估产出:**
- ~250 行 Python（TradeLogger 类 + 测试）
- P&L 统计 API（总盈亏/胜率/平均盈亏/夏普/最大回撤）

---

### 5.3 P1: Dashboard 历史 P&L 面板（预计 1-2 天）

**依赖:** (d) TradeLogger 完成

**文件修改:**
- `dashboard/server.py` — 添加 `/api/pnl_history`, `/api/pnl_stats` 端点
- `data/processed/eth_options_dashboard.html` — 添加 P&L 面板

**新增组件:**
1. **累计 P&L 曲线图**（Chart.js 折线图，X=时间 Y=累计盈亏）
2. **胜率仪表盘**（环形图，绿色=赢/红色=输）
3. **最近 20 笔交易列表**（带渐变色的盈亏行）
4. **月/周 P&L 摘要卡片**

**预估产出:**
- ~100 行 Python（API 端点）
- ~150 行 HTML/CSS/JS（前端面板）

---

### 5.4 P1: 数据管线自动化（预计 1 天）

**依赖:** `pip install schedule`

**新建文件:**
- `scripts/data_scheduler.py`

**功能:**
```python
import schedule

def job_fetch_options():
    """每5分钟拉取 Bybit/Gate 期权链"""
    
def job_fetch_spot():
    """每分钟拉取 ETH 现货价格"""

def job_cleanup():
    """每日清理过期数据"""

schedule.every(5).minutes.do(job_fetch_options)
schedule.every(1).minutes.do(job_fetch_spot)
schedule.every().day.at("00:00").do(job_cleanup)
```

**启动方式:**
```bash
nohup python scripts/data_scheduler.py > logs/scheduler.log 2>&1 &
```

**预估产出:**
- ~120 行 Python
- `pip install schedule`

---

### 5.5 P2: 系统化回测框架（预计 5-7 天）

**依赖:** (b) RL bug 修复、数据管线

**新建目录结构:**
```
backtests/
├── __init__.py
├── engine.py          -- Walk-forward 回测引擎
├── metrics.py         -- 性能指标（Sharpe, Sortino, Calmar, MaxDD, WinRate）
├── reporter.py        -- HTML/Markdown 报告生成
├── scenario.py        -- 场景定义（单腿/多腿/跨到期日）
└── tests/
    └── test_engine.py
```

**核心设计:**
```python
class WalkForwardBacktest:
    """
    滚动窗口回测：
    1. 训练窗口：过去 N 天数据，校准模型参数
    2. 测试窗口：未来 M 天数据，执行策略
    3. 窗口前移，重复
    """
    def __init__(self, train_days=30, test_days=3, step_days=1):
        ...
    def run(self, start_date, end_date, strategy, models) -> BacktestReport:
        ...
```

**验收标准:**
- 对过去 30 天 ETH 期权数据回测，输出完整报告
- 防止 look-ahead bias（严格按时间顺序切分）
- 包含交易成本（slippage = 0.5% of ask）

**预估产出:**
- ~1000 行 Python（引擎 + 指标 + 报告）
- 1 个完整回测报告示例

---

### 5.6 P3: 多腿策略优化器（预计 3-4 天）

**依赖:** (b) 修复 + (c) 回测框架

**新建文件:**
- `models/multi_leg.py`

**支持策略:**
| 策略 | 腿数 | 方向 | 典型场景 |
|------|------|------|----------|
| Straddle | 2 | Long Call + Long Put (同 K) | 高 IV 预期大波动 |
| Strangle | 2 | Long OTM Call + Long OTM Put | 更便宜的波动率赌注 |
| Butterfly | 3 | Long K1 + Short 2×K2 + Long K3 | 窄幅震荡 |
| Iron Condor | 4 | Short OTM Put + Long Far OTM Put + Short OTM Call + Long Far OTM Call | 卖方策略（暂不做） |

**核心算法:**
1. 枚举所有可行的 strike 组合（给定距 ATM 距离范围）
2. 对每个组合，用 unified_pipeline 三条腿分别跑 EV
3. 综合评分：`组合EV = Σ(各腿EV) — 交易成本 — spread冲击`
4. 输出 Top-N 推荐

**预估产出:**
- ~500 行 Python
- 3 个策略模板

---

### 5.7 P3: Hawkes L4 跳跃模型（预计 4-5 天）

**依赖:** `rough_heston.py`

**新建文件:**
- `models/hawkes_jump.py`

**技术路线:**
```
Rough Heston (L3): dS/S = μdt + √V·dW + J·dN  (N ~ Poisson(λ))
                              ↓ 升级
Hawkes-Rough Heston (L4):   λ(t) = μ + Σ α·exp(-β(t-t_i))
                             跳跃强度 λ 具有自激励性
```

**核心挑战:**
- Hawkes 参数校准：需要真实的 tick 级价格数据来估计 α, β, μ
- Ogata thinning 算法在 MC 中效率较低（每个路径每个时间步需要 rejection sampling）

**预估产出:**
- ~600 行 Python
- 与 L3 的对比分析（跳跃聚类程度、尾部风险差异）

---

### 5.8 P4: 实时数据推流（预计 4-5 天）

**依赖:** `utils/options_fetcher.py`, websocket-client

**新建文件:**
- `streams/bybit_ws.py` — Bybit WebSocket 客户端
- `streams/data_buffer.py` — 环形缓冲区

**现状:** websocket-client==1.9.0 已安装，Bybit 提供:
- `wss://stream.bybit.com/v5/public/option` — 期权行情
- `wss://stream.bybit.com/v5/public/spot` — 现货行情

**推迟理由:**
- 分钟级 polling 对模型验证完全足够
- WS 推流的主要价值在实盘执行阶段
- WebSocket 断线重连、心跳维护、背压处理都是工程陷阱
- 当前阶段投入产出比最低（综合分 -0.5）

---

## 6. 里程碑时间线

```
Week 1 (7/9-7/13)     │  Week 2-3 (7/14-7/27)     │  Week 4-5 (7/28-8/10)
══════════════════════╪═══════════════════════════╪══════════════════════════
                      │                           │
P0: RL归一化修复 ████ │                           │
P0: 交易日志+P&L  ███ │ P1: Dashboard P&L面板 ██ │
                      │ P1: 数据管线自动化    ██ │ P3: 多腿优化器   ████
                      │ P2: 回测框架    ████████ │ P3: Hawkes L4    █████
                      │                           │ P4: 实时推流 (可选)
                      │                           │
━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━
 交付: 修复版pipeline  │ 交付: Dashboard v2 +      │ 交付: 完整量化系统 v1.0
       + SQLite日志   │       自动化管线 + 回测     │       + 多腿 + Hawkes
```

---

## 7. 风险提示

1. **SVI 曲面数据依赖:** 修复 (b) 需要 SVI 曲面能覆盖所有到期日和行权价的 IV。如果 SVI 拟合的数据不够密集，插值可能不准确。**缓解:** 先用线性插值 + constant IV bump 做 fallback。

2. **回测数据完整性:** (c) 回测框架需要多日连续期权链数据。Bybit 数据管线可能在某些时段无数据。**缓解:** 接受数据缺失日的回测 gap，不强求连续。

3. **多腿策略的 bid-ask spread:** Straddle/Strangle 两腿 spread 叠加，可能吃掉大部分预期利润。**缓解:** 在优化器中加入 spread 惩罚项，对流动性差的行权价降低评分。

4. **Hawkes 校准过拟合:** 短期 tick 数据噪声大，Hawkes 参数估计可能不稳定。**缓解:** 使用多窗口交叉验证，优先保证参数的符号（α>0, β>0）而非精确值。

---

## 附录 A: 命令速查

```bash
# 安装缺失依赖
pip install schedule

# 运行现有 pipeline（修复后回归测试）
cd /Users/darrenfan/Desktop/期权
venv/bin/python3 -c "
from models.unified_pipeline import UnifiedPipeline, OptionSpec
pipe = UnifiedPipeline(spot=3000, hours_to_expiry=4)
opts = [OptionSpec('TEST', 'PUT', 3000, 25.0)]
result = pipe.analyze(opts, n_bates=5000, n_rough=2000, n_vg=2000)
print(result['rank_table'])
"

# 启动 Dashboard
venv/bin/python3 dashboard/server.py --port 8080

# 启动数据调度器（完成后）
nohup venv/bin/python3 scripts/data_scheduler.py > logs/scheduler.log 2>&1 &
```

---

## 附录 B: 文件清单（修改/新建）

| 阶段 | 文件 | 操作 | 预估行数 |
|------|------|------|----------|
| P0 | `models/unified_pipeline.py` | 修改 | ~30 |
| P0 | `models/trade_logger.py` | 新建 | ~250 |
| P0 | `data/trades/` | 新建目录 | — |
| P1 | `dashboard/server.py` | 修改 | ~100 |
| P1 | `data/processed/eth_options_dashboard.html` | 修改 | ~150 |
| P1 | `scripts/data_scheduler.py` | 新建 | ~120 |
| P2 | `backtests/engine.py` | 新建 | ~400 |
| P2 | `backtests/metrics.py` | 新建 | ~250 |
| P2 | `backtests/reporter.py` | 新建 | ~250 |
| P2 | `backtests/scenario.py` | 新建 | ~100 |
| P3 | `models/multi_leg.py` | 新建 | ~500 |
| P3 | `models/hawkes_jump.py` | 新建 | ~600 |
| P4 | `streams/bybit_ws.py` | 新建 | ~350 |
| P4 | `streams/data_buffer.py` | 新建 | ~150 |
| **Total** | | | **~3200** |
