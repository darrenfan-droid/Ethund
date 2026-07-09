# MEMORY.md - Long-Term Memory

## 数据源偏好

- **BTC/ETH 期权数据：不要单一依赖 Deribit。** 获取期权链、Greeks、历史波动率等数据时，优先尝试多个渠道（如交易所 API、聚合数据平台等），交叉验证后再使用。
- 当前已验证的数据源：Bybit（500 BTC + 488 ETH 期权，含完整 IV + Greeks + OI）、Gate（618 BTC + 578 ETH）、Binance（现货/永续K线+资金费率，无期权链）。
- Bybit 是当前主力期权数据源，Gate 可作为交叉验证备选。

## Dashboard 交付偏好（evo-2026-07-08-dashboard-chinese-dynamic 已批准）

- **语言：中文。** 所有 dashboard、报告、图表标签、标题、注释均使用中文。
- **专业级视觉：** 暗色主题（#0a0e14）、渐变光效、卡片式布局、专业配色方案。
- **实时状态：** SSE/轮询实时数据推送，5s 刷新周期，存续状态脉冲灯。
- **因子碰撞：** 8 因子独立打分（Bates/RH/VG/Kelly/CVaR/HMM/OI/费率）→ 成对一致矩阵 → 热力图 + 总碰撞得分%。
- **高级动态视觉：** Chart.js 实时图表、CSS 动画过渡、Canvas 热力矩阵、渐变排名表。
- Dashboard 文件：`dashboard/server.py`（启动：`python dashboard/server.py --port 8080`）

## 项目状态（2026-07-08）

- Python 3.10 环境就绪，venv 位于 `/Users/darrenfan/Desktop/期权/venv`
- 数据管线：`utils/options_fetcher.py`（Bybit/Gate 期权）、`utils/binance_fetcher.py`（现货/永续）
- 模型层：SVI + 贝叶斯推断 + 波动率曲面构建器，已用 Bybit 真实数据验证通过
- **新增：三模型共识定价框架** — Bates 跳扩散 + Rough Heston (H≈0.1) + VG-SV Lévy，三模型交叉验证后方可给出结论
- **新增：RL 最优退出策略** — Q-Learning 学习退出时机，替代 naive 2x 止盈
- **新增：Signature 路径特征** — 模型无关的交易筛选，辅助定价与退出决策

---

## 三模型共识工作流（2026-07-08 确立·evo-2026-07-08-triple-model-extension 已批准）

用户给出 spot 价 + 期权单子列表后，标准流程：

1. **Bates 跳-扩散 MC**（基准模型）：Heston SV + 不对称跳跃
2. **Rough Heston MC**（进化模型）：fBM 驱动方差过程，H≈0.1（ETH）/ 0.07（BTC）
3. **VG-SV MC**（Lévy 模型）：VG 纯跳跃 + Heston SV，替代 Bates 跳跃组件
4. **策略**：RL Q-Learning 学习最优退出时机（替代固定 2x 止盈）+ naive 2x 对比
5. **输出**：三模型下各期权的 胜率 / EV / 盈亏比 / $600 期望，三模型共识度 + Signature 评分
5. **交付**：排名表 + 对比可视化（价格分布/CDF/EV柱状图/H敏感性/推荐卡）

**硬规则**：
- 只推荐三模型均正 EV 的合约（至少 2/3 共识）
- 只做买方（long calls/puts），不做卖方
- $600 预算
- 优先到期前卖出策略（gamma scalping），其次持有到期
- 所有 CALL 和 PUT 都跑，不预判方向

**模型文件**：
- Bates：内联 MC（已有完整参数集）
- Rough Heston：`models/rough_heston.py` — Davies-Harte fBM 生成 + 粗波动率模拟 + 2x止盈分析
- VG-SV：`models/vg_model.py` — VG Lévy 跳跃 + Heston SV，Bates→VG 参数校准
- RL Exit：`models/rl_exit.py` — Q-Learning 最优退出，含多策略对比器
- Signature：`models/signature_features.py` — 纯 numpy 路径签名 + 交易评分器
- Pipeline：`models/unified_pipeline.py` — 三引擎并行 + 共识投票 + 排名输出

**模型进化路线**（evo-2026-07-08-triple-model-extension）：
- L2 Bates → L3 Rough Heston（✅）→ L3.5 VG-SV（✅ 新增）
- 退出层：naive 2x → RL Optimal Stop（✅ 新增）→ PPO/DQN（待实现）
- 筛选层：无 → Signature（✅ 新增）→ 全量过滤（待积累数据）
- L4 Rough Heston-Hawkes（待实现）→ L5 Neural SDE（未来）
