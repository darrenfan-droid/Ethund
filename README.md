# Ethund — ETH/BTC 期权博弈力场量化交易系统

> **不做价格预测，做博弈格局解读。**  
> 四引擎共识定价 · 博弈力场实时推演 · 十引擎论文生成 · 7因子合约评估

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Models](https://img.shields.io/badge/Models-37%20files-orange)](models/)
[![Commands](https://img.shields.io/badge/CLI-10%20commands-purple)](run.py)

---

## 🤔 这个项目解决什么问题

加密货币期权市场存在一个根本性的信息不对称：**做市商掌握着OI分布、GEX敞口和MaxPain引力等博弈信息，而散户只能看到价格和IV。** 本项目把隐藏的博弈结构量化成可视化的"力场"，让你看到市场当前的博弈格局。

## 🧠 核心哲学

```
传统量化: 用历史价格拟合 → 预测未来价格 → 赌方向
本项目:   用博弈论建模   → 解读当前力场 → 赚定价错误

我们不问"ETH明天涨还是跌"
我们问"做市商现在被迫站在哪边""IV被低估了多少""MaxPain在往哪拉"
```

## 🏗 系统架构

```
┌─────────────────────────────────────────────────────┐
│                   python run.py                      │
│         fetch │ scan │ eval │ calibrate │ ...        │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────┴──────────────────────────────┐
│  数据层            📊 options_fetcher                │
│  Bybit API(期权链+IV+Greeks+OI)                     │
│  Binance API(现货/永续K线/资金费率)                   │
│  ETH 15min 历史数据(2017-2026, ~31万行)              │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────┴──────────────────────────────┐
│  定价层 (models/)   🧮 四引擎并行共识                  │
│  ┌─────────┐  ┌──────────┐  ┌────────┐  ┌────────┐ │
│  │  Bates  │  │ Rough    │  │ VG-SV  │  │ Hawkes │ │
│  │跳扩散   │  │ Heston   │  │ Lévy   │  │自激跳  │ │
│  │基准模型 │  │ fBM H≈0.1│  │纯跳跃  │  │集聚效应│ │
│  └────┬────┘  └────┬─────┘  └───┬────┘  └───┬────┘ │
│       └────────────┴────────────┴───────────┘       │
│                      ↓ MC 20K路径                   │
│              至少3/4引擎共识 → 开仓信号              │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────┴──────────────────────────────┐
│  博弈层 (force_field_engine.py)  ⚡ 力场推演          │
│  ┌──────┐ ┌────────┐ ┌────────┐ ┌──────┐ ┌──────┐  │
│  │ GEX  │ │MaxPain │ │Funding │ │Vol   │ │Liq   │  │
│  │力场  │ │引力    │ │费率力  │ │体制  │ │清算  │  │
│  └──┬───┘ └───┬────┘ └───┬────┘ └──┬───┘ └──┬───┘  │
│     └─────────┴─────────┴─────────┴────────┘       │
│                      ↓ 加权合成                      │
│            [方向, 强度, 置信度] + MC路径推演          │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────┴──────────────────────────────┐
│  策略层 (strategies/)   🎯 执行                      │
│  单边扫描 · 多腿优化 · 剥头皮 · Kelly仓位 · RL退出   │
└─────────────────────────────────────────────────────┘
```

## ⚡ 快速开始

```bash
git clone https://github.com/darrenfan-droid/Ethund.git
cd Ethund
source venv/bin/activate
python run.py
```

### 10条命令

| 命令 | 功能 | 示例 |
|------|------|------|
| `fetch` | 拉取Bybit/Binance最新期权数据 | `python run.py fetch` |
| `scan` | 扫描ETH/BTC交易机会(TopN排名) | `python run.py scan --symbol ETH` |
| `eval` | **交互式合约评估**(7因子打分) | `python run.py eval` |
| `calibrate` | 自动校准Bates模型参数 | `python run.py calibrate` |
| `benchmark` | 性能基准(10000期权2.8ms) | `python run.py benchmark` |
| `recommend` | 多模型综合策略建议 | `python run.py recommend` |
| `force-field` | **启动博弈力场Dashboard** | `python run.py force-field` |
| `paper` | 十引擎协作生成研究论文 | `python run.py paper` |
| `frontier` | 前沿论文集成测试 | `python run.py frontier` |
| `status` | 系统健康检查 | `python run.py status` |

## 🎲 合约快速评估 — 最常用的功能

```bash
$ python run.py eval

  标的 [ETH/BTC]: ETH
  到期日: 31JUL26
  行权价: 1750
  类型 [C/P]: C

  🟢🟢 STRONG_BUY — 评分 78/100

  IV低估    100/100  ████████████████████  IV=50% vs RV=80% gap=+30%
  Delta      70/100  ██████████████░░░░░░  Δ=+0.535
  Theta      90/100  ██████████████████░░  日衰减$1.93(2.2%/天)
  BE距离     65/100  █████████████░░░░░░░  BE=$1,838(+4.8%)
  流动性     50/100  ██████████░░░░░░░░░░  OI=123
  MaxPain    70/100  ██████████████░░░░░░  行权价在MaxPain下方
  GEX博弈    70/100  ██████████████░░░░░░  做市商空Gamma→上涨加速

  MC验证: 胜率=41% | EV=$+72 | Sharpe=0.300
```

## 📊 核心模块一览

| 模块 | 文件数 | 关键文件 |
|------|:------:|---------|
| **统一入口** | 1 | `run.py` — 10命令统一调度 |
| **定价引擎** | 19 | `unified_pipeline.py`(四引擎), `rough_heston.py`, `vg_model.py`, `hawkes_model.py` |
| **博弈力场** | 2 | `force_field_engine.py` + Dashboard HTML |
| **合约评估** | 1 | `option_evaluator.py` — 7因子打分 |
| **前沿集成** | 1 | `frontier_integration.py` — 5篇论文代码化 |
| **策略优化** | 8 | `workflow.py`(887行), `strategy_optimizer.py` |
| **风险控制** | 3 | `risk_management.py`, `risk_rules.py`(8规则), `bayesian_updater.py` |
| **波动率曲面** | 4 | `svi.py`, `vol_surface.py`, `bayesian_svi.py` |
| **市场体制** | 2 | `market_regime.py`(HMM), `market_signals.py` |
| **学习引擎** | 2 | `rl_exit.py`(Q-Learning), `signature_features.py` |
| **Dashboard** | 1 | `server.py` — 实时监控面板 |
| **数据管线** | 10 | `options_fetcher.py`, `binance_fetcher.py`, `api_relay.py` |

## 📚 论文文档

| 文档 | 路径 | 说明 |
|------|------|------|
| **博弈论终稿** | `DELIVERY/ETH期权博弈论量化研究论文_终稿.docx` | 7章·9500字·博弈论视角·20+图表 |
| **V1论文** | `DELIVERY/ETH期权单边策略量化研究论文.docx` | 经典量化框架 |
| **操作手册** | `DELIVERY/系统操作手册.md` | 11章·完整操作流程·FAQ |
| **前沿调研** | `.cluster/paper/frontier_research.md` | 10个开源项目/论文评测 |

## 🎨 可视化

| 图表 | 文件 |
|------|------|
| Stangle策略全场景推演 | `data/processed/strangle_all_scenarios_visualization.png` |
| 实盘Greeks深度分析 | `data/processed/strangle_actual_greeks_analysis.png` |
| 博弈力场Dashboard | `force_field_engine.html` (实时交互) |

## 🔬 核心技术

### 1. 多模型共识投票
四个独立定价引擎并行运行，只有至少3/4给出正EV才建议开仓。交叉验证结果显示Bates-Bayesian是唯一显著正相关的模型对(ρ=0.567, p=0.001)，其余模型间相关性低——意味着它们在捕捉不同的风险维度。

### 2. 博弈力场
不做价格预测。把市场建模为五方博弈（做市商/机构/散户/矿工/ETF发行商），量化各自的行为驱动力，合成为力场矢量。当前力场：BULL(+0.31)，强度40%，置信55%。

### 3. 贝叶斯自适应
先验RV=80%经过历史波动率观测后更新为后验RV=62%。每个完成的交易进一步更新参数，系统随市场进化。

### 4. 论文→代码闭环
调研10篇前沿论文/项目，24小时内将5个核心思路整合进系统：StochVolModels校准器、GPU级批量定价、快速粗糙波动率、RL做市策略、VAE曲面压缩。

## ⚠️ 重要声明

**本系统仅供研究和教育目的。** 加密货币期权交易具有极高风险。所有模型结论基于统计推断和历史数据，不构成投资建议。实际交易可能产生重大损失。使用者应充分理解风险并独立做出交易决策。

## 📈 项目统计

- **代码**: ~15,000行 Python
- **模型文件**: 37个
- **CLI命令**: 10条
- **论文生成引擎**: 18个Agent
- **数据库存**: 556 ETH期权 + 694 BTC期权 + 31万条历史K线
- **定价速度**: 10,000个期权 < 3ms

## 🚀 下一步

```bash
# 1. 拉数据
python run.py fetch

# 2. 看看市场
python run.py scan --symbol ETH

# 3. 评估一个合约
python run.py eval

# 4. 看力场Dashboard
python run.py force-field --port 8090
# 浏览器打开 http://localhost:8090
```

---

**Made with ❤️ by Darren · 2026**
