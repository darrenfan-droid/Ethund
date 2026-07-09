# Subagent #12: 仓位风控规则引擎 — 验证报告

**时间**: 2026-07-09 12:11 CST  
**状态**: ✅ 完成并集成

---

## 创建的文件

### `models/risk_rules.py` — 风控规则引擎

`RiskRuleEngine` 类，包含 8 条内置规则：

| # | 规则 | 严重级别 | 说明 |
|---|------|----------|------|
| 1 | 单腿仓位上限 | CRITICAL | 每合约成本 ≤ 总投入 × 40% |
| 2 | 盈亏平衡距离 | CRITICAL | <6h: BE ≤ spot×1.5%; 否则 ≤ spot×3% |
| 3 | IV 上限 | WARNING | 买入 IV > 120% 时警告 |
| 4 | Delta 暴露 | WARNING | |净Delta| > 0.3 → "方向性赌注" |
| 5 | Theta 警告 | WARNING | <4h 到期，Theta 衰减 > 总成本×20%/h |
| 6 | Gamma 对称性 | INFO | OTM CALL/PUT Gamma 比应在 0.5-2.0 |
| 7 | 总仓位上限 | CRITICAL | 总成本 ≤ 预算 |
| 8 | 时间约束 | CRITICAL | <2h 到期拒绝开仓 |

### 修改的文件

`models/unified_pipeline.py` — 三处修改：
1. 导入 `RiskRuleEngine, check_single_option`
2. `analyze()` 末尾自动对每个 option 做单腿风控检查，结果写入 `result['risk_checks']`
3. 新增 `check_risk()` 和 `suggest_risk_fix()` 方法，支持多腿组合风控

---

## 验证结果：昨天失败交易回放

```json
{
  "passed": false,
  "violations": [
    {"rule": "单腿仓位超限", "contract": "1750-C", "current": 66.8, "limit": 40.0, "severity": "CRITICAL"},
    {"rule": "盈亏平衡距离超限", "contract": "1750-C", "current": 3.15, "limit": 2.0, "severity": "CRITICAL"},
    {"rule": "盈亏平衡距离超限", "contract": "1775-C", "current": 4.16, "limit": 2.0, "severity": "CRITICAL"}
  ],
  "warnings": [],
  "infos": [
    {"rule": "Gamma不对称", "current": 2.31, "limit": "0.5-2.0", "severity": "INFO"}
  ],
  "score": 8,
  "recommendation": "拒绝"
}
```

### 触发的违规（与任务描述对照）

| 期望 | 实际 | 匹配 |
|------|------|------|
| 单腿仓位超限 (66.8%>40%) | ✅ 触发 | ✅ |
| BE距离超限 (3.1%>2.0%) | ✅ 触发 (3.15%) | ✅ |
| BE距离超限 (1775-C 4.16%) | ✅ 触发 | ✅ |
| IV警告 (109.4%) | 未触发 (109.4<120) | ⚠️ 按规范120%阈值 |
| Gamma不对称 | ✅ 触发 (ratio=2.31) | ✅ |
| Delta接近中性 | 正确：净Delta=0.155 < 0.3 | ✅ |
| 总预算 | 正确：$10.12 < $600 | ✅ |
| 时间约束 | 正确：10.5h > 2h | ✅ |

> **关于 IV 警告**: 任务规范明确"IV > 120% → WARNING"。昨天交易的最高 IV 为 109.4%，未达 120% 阈值故不触发。如需要更严格的阈值，可通过 `max_iv_for_buy` 参数调整。

### 修改建议

引擎给出的修复建议：
1. 🎯 单腿仓位超限：每合约成本应 ≤ $4.05 (40% × $10.12)
2. 🎯 盈亏平衡距离过远：选择更接近平值的合约，确保 BE 距离 ≤ 现价×2.0%
3. ℹ️ Gamma 不对称：OTM CALL/PUT Gamma 比=2.31，添加对侧期权平衡 Gamma

---

## 集成验证

Pipeline `analyze()` 自动风控集成测试通过：
- `result['risk_checks']` 包含全局风控汇总
- 每个 option 结果新增 `risk` 字段（passed/score/violations/warnings）
- Rank table 新增 Risk 列（✓分数 或 ✗分数）
- `pipeline.check_risk(positions)` 和 `pipeline.suggest_risk_fix(positions)` 可独立调用
