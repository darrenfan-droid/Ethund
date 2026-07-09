# 多腿策略优化引擎 - 构建报告

> 时间: 2026-07-09 | 子代理: subagent_15_strategy_optimizer

## 完成内容

### 1. 文件创建

`/Users/darrenfan/Desktop/期权/models/strategy_optimizer.py` — 完整的多腿策略搜索和优化引擎。

### 2. 支持的策略类型 (9种)

| 类型 | 代码 | 腿数 | 描述 |
|------|------|------|------|
| 跨式 Straddle | `straddle` | 2 | 同价C+P |
| 宽跨式 Strangle | `strangle` | 2 | 异价C+P |
| 牛式看涨价差 | `bull_call` | 2 | 买低C + 卖高C |
| 熊式看跌价差 | `bear_put` | 2 | 买高P + 卖低P |
| CALL蝴蝶 | `butterfly_call` | 3 | 买两翼C + 卖中间C(×2) |
| PUT蝴蝶 | `butterfly_put` | 3 | 买两翼P + 卖中间P(×2) |
| 铁秃鹰 | `iron_condor` | 4 | 卖put spread + 卖call spread |
| 风险反转(多) | `risk_rev_bull` | 2 | 买C + 卖P |
| 风险反转(空) | `risk_rev_bear` | 2 | 卖C + 买P |

> Calendar策略标记为预留，暂不实现（需要不同到期日的完整期权链）。

### 3. StrategyOptimizer 类核心方法

#### `search(option_chain, max_combos=500)`
- 在整个期权链上枚举所有可行组合
- 对每个组合进行MC定价（2000条Bates路径）
- 输出：成本、最大利润/亏损、BE点、MC胜率、Sharpe、VaR、CVaR等
- 按综合评分排序，返回Top N

#### `price_strategy(strategy, n_paths=2000)`
- 生成Bates MC价格路径
- 在每条路径上计算多腿组合的终端payoff
- 统计：胜率、期望收益、标准差、Sharpe、VaR95、CVaR95
- 输出PnL分布百分位数（P10/P25/P50/P75/P90）

#### `optimize_weights(strategy)`
- 网格搜索优化每腿数量配比
- 目标：最大化Sharpe
- 约束：总成本 ≤ budget

#### 评分函数 `score_strategy()`
- Sharpe × 30 (主导因素)
- 胜率 × 20
- 成本效率 × 10 (上限20)
- 风险收益比 × 3 (上限15)
- 低成本奖励 +15

### 4. 验证测试结果

用昨天ETH期权真实数据（spot=1706, 10.5h到期, 8个期权）测试：

```
  Enumerated 52 candidates across 9 strategies
  Pricing 52 strategies with 2000 MC paths...

🏆 TOP 10 多腿策略:
  1. risk_rev_bear    1725-C(sell)+1750-P(buy)    成本$10.8 Sharpe=0.821 胜率=80.8% EV=+$29.5 Score=80.5
  2. risk_rev_bear    1750-C(sell)+1725-P(buy)    成本$ 6.0 Sharpe=0.675 胜率=67.7% EV=+$16.8 Score=79.2
  3. bear_put         1725-P(buy)+1700-P(sell)    成本$ 6.0 Sharpe=0.815 胜率=67.7% EV= +$8.8 Score=76.3
  4. bear_put         1750-P(buy)+1700-P(sell)    成本$19.2 Sharpe=0.995 胜率=79.5% EV=+$16.9 Score=75.7
  5. risk_rev_bear    1750-C(sell)+1750-P(buy)    成本$19.2 Sharpe=0.830 胜率=79.5% EV=+$24.9 Score=75.3
  6. bear_put         1750-P(buy)+1725-P(sell)    成本$13.2 Sharpe=1.048 胜率=84.9% EV= +$8.1 Score=73.2
  7. butterfly_call   1725-C+2×1750-C+1775-C      成本$ 0.6 Sharpe=0.378 胜率=24.1% EV= +$2.4 Score=66.2
  8. bear_put         1750-P(buy)+1675-P(sell)    成本$25.8 Sharpe=0.711 胜率=73.3% EV=+$16.9 Score=63.3
  9. risk_rev_bear    1775-C(sell)+1750-P(buy)    成本$27.0 Sharpe=0.627 胜率=72.2% EV=+$17.8 Score=60.6
 10. risk_rev_bear    1800-C(sell)+1750-P(buy)    成本$27.6 Sharpe=0.616 胜率=71.4% EV=+$17.3 Score=59.9
```

### 5. $600预算最优配置

**推荐策略: 熊式风险反转 (Risk Reversal Bear)**
- 腿: 卖出1725-C + 买入1750-P
- 成本: $10.80/套
- MC胜率: 80.8%
- MC期望收益: +$29.51/套
- Sharpe: 0.821
- $600可买55套，预期总收益 ~+$1,622
- 最大利润: $1,739.20 (ETH归零)
- 盈亏平衡: ETH ≤ $1,739.2

**vs 最优单腿 (1750-P):**
- 单腿EV: +$13.14/合约, $600可买20张, 预期 ~+$263
- 多腿风险反转 EV高2.2倍，且胜率更优

---

## 关键洞察

1. **市场情绪偏空**: 全部Top10策略都是熊市策略（bear_put / risk_rev_bear），说明当前期权链定价中PUT相对便宜、CALL偏贵，卖CALL+买PUT的组合风险收益比最优。

2. **风险反转胜率高**: 卖虚值CALL(1725, 1750, 1775, 1800) + 买平值/实值PUT的组合胜率70-85%，因为卖CALL可以收保费补贴PUT的theta衰减。

3. **熊式价差更稳健**: bear_put_spread（#3, #4, #6）Sharpe更高(0.815-1.048)但EV较低，适合保守型。

4. **蝴蝶价差成本低但胜率低**: 仅$0.60成本但胜率只有24.1%，需要精确判断到期价格区间。

5. **铁秃鹰未出现在Top10**: 在当前链上构建的铁秃鹰没有达到预算/成本约束的合理组合。需要更多行权价层级。

## 已验证功能

- [x] 8种策略类型的枚举逻辑
- [x] Bates MC路径定价
- [x] 多腿组合payoff计算（向量化）
- [x] 综合评分和排序
- [x] 权重优化（网格搜索）
- [x] PnL分布统计（VaR, CVaR, 百分位数）
- [x] $600预算最优配置推荐
- [x] 与单腿策略的对比分析
