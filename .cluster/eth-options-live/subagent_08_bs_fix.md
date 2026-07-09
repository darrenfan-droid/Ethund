# BS定价归一化Bug修复

**日期**: 2026-07-09
**文件**: `models/unified_pipeline.py`

## 问题

`_compute_option_prices()` 使用固定 σ=0.50 对所有期权做 Black-Scholes 定价，但ETH期权实际隐含波动率在60-120%之间。然后用全局缩放因子暴力调整（2-4x），破坏路径特征的统计性质，导致三模型EV/胜率输出基于失真数据。

### 验证数据

| 期权 | ask | 旧BS(σ=0.50) | 旧缩放因子 | 新IV | 新BS(IV) |
|------|-----|-------------|-----------|------|----------|
| 1750-C | $9.80 | $0.94 | 10.43x | 109.36% | $9.80 |
| 1775-C | $2.00 | $0.11 | 17.56x | 83.85% | $2.00 |
| 1700-P | $9.80 | $8.97 | 1.09x | 53.60% | $9.80 |

旧方法下，OTM Call 的 BS 理论价只有市场价的 1/10~1/17，需要巨大的缩放因子。

## 修复方案

### 1. 新增 `_implied_volatility()` 方法

- 使用 Newton-Raphson 从市场 ask 价格反解 IV
- 初始猜测 σ=0.80（适合加密货币）
- 牛顿法失败时自动切换到二分法（搜索范围 5%-500%）
- 深度 OTM（ask < $0.005）回退到 σ=0.50 默认值

### 2. 修改 `_compute_option_prices()`

- 从市场 ask 价格提取 IV，替代固定 σ=0.50
- 移除全局缩放因子 hack
- 路径定价直接使用市场 IV，BS 理论价自然接近市场价

### 3. 修改 `analyze()` 中的 BS 公平价计算

- 原代码 `_bs_price(opt.strike, self.T, 0.50, opt.opt_type)` 
- 改为先提取 IV，再 `_bs_price(opt.strike, self.T, opt_iv, opt.opt_type)`
- `discount` 字段现在反映真实的 IV 偏差而非 σ 错配

### 4. 附带修复 `_simulate_bates()` numpy dtype bug

- `np.full(..., self.spot)` 当 spot 为整数时创建 int64 数组
- 改为 `np.full(..., float(self.spot))` 确保 float64

## 影响

- **BS fair price** 现在精确匹配市场 ask（discount ≈ 0%），因为就是按市场 IV 定价的
- **EV/胜率** 现在基于实际市场定价而非人为缩放数据
- **模型一致性** 提升，三个模型在同一真实数据上训练
- **discount 字段** 语义改变：从反映 σ 错配变成了一个冗余字段（总是 ≈0%）。如果未来需要判断"被低估/高估"，需要引入第三方 IV 来源（如 Deribit IV index）做对比
