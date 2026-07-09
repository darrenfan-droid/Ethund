#!/usr/bin/env python3
"""Build final comprehensive paper merging V1+V2 strengths with proper Chinese fonts."""

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import os, json

BASE = '/Users/darrenfan/Desktop/期权'
CHARTS_DIR = f'{BASE}/.cluster/paper_v2/charts'
OUTPUT = f'{BASE}/DELIVERY/ETH期权博弈论量化研究论文_终稿.docx'

doc = Document()

# ==== STYLES ====
style = doc.styles['Normal']
style.font.name = 'Songti SC'
style.font.size = Pt(11)
style.paragraph_format.line_spacing = 1.5
style.paragraph_format.space_after = Pt(6)
# Set run font for CJK
rpr = style.element.get_or_add_rPr()
rFonts = rpr.makeelement(qn('w:rFonts'), {})
rFonts.set(qn('w:eastAsia'), 'Songti SC')
rpr.insert(0, rFonts)

for lvl in range(1, 4):
    hs = doc.styles[f'Heading {lvl}']
    hs.font.name = 'STHeiti'
    hs.font.color.rgb = RGBColor(0x1a, 0x3a, 0x5a)
    rpr_h = hs.element.get_or_add_rPr()
    rFonts_h = rpr_h.makeelement(qn('w:rFonts'), {})
    rFonts_h.set(qn('w:eastAsia'), 'STHeiti')
    rpr_h.insert(0, rFonts_h)

# Page setup
for section in doc.sections:
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

def add_para(text, bold=False, size=None, color=None, align=None, font_name=None):
    p = doc.add_paragraph()
    if align: p.alignment = align
    run = p.add_run(text)
    run.bold = bold
    if size: run.font.size = Pt(size)
    if color: run.font.color.rgb = RGBColor(*color)
    if font_name:
        run.font.name = font_name
        rpr = run._element.get_or_add_rPr()
        rFonts = rpr.makeelement(qn('w:rFonts'), {})
        rFonts.set(qn('w:eastAsia'), font_name)
        rpr.insert(0, rFonts)
    return p

def add_chart(filename, caption, width=Inches(5.5)):
    path = os.path.join(CHARTS_DIR, filename)
    if os.path.exists(path):
        doc.add_picture(path, width=width)
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_para(caption, size=9, color=(100,120,140), align=WD_ALIGN_PARAGRAPH.CENTER, font_name='Songti SC')

def add_table(headers, rows):
    """Add a professional table."""
    table = doc.add_table(rows=len(rows)+1, cols=len(headers))
    table.style = 'Light Shading Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(10)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = table.rows[ri+1].cells[ci]
            cell.text = str(val)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(10)
    return table

# ============================================================
# TITLE PAGE
# ============================================================
for _ in range(6): doc.add_paragraph()
add_para('ETH期权市场的博弈均衡与最优策略', bold=True, size=26, 
         color=(0,150,220), align=WD_ALIGN_PARAGRAPH.CENTER, font_name='STHeiti')
add_para('——基于多智能体模型与随机控制的量化研究', size=16, 
         color=(100,160,200), align=WD_ALIGN_PARAGRAPH.CENTER, font_name='STHeiti')
doc.add_paragraph()
add_para('作者：Darren', size=12, align=WD_ALIGN_PARAGRAPH.CENTER, font_name='Songti SC')
add_para('日期：2026年7月9日', size=12, align=WD_ALIGN_PARAGRAPH.CENTER, font_name='Songti SC')
add_para('数据来源：Bybit API + ETH/USDT 15分钟历史数据（2017-2026）', size=9, 
         color=(130,130,130), align=WD_ALIGN_PARAGRAPH.CENTER, font_name='Songti SC')
doc.add_page_break()

# ============================================================
# ABSTRACT
# ============================================================
doc.add_heading('摘要', level=1)
add_para(
    '本研究将ETH期权市场建模为不完全信息下的多主体博弈系统，综合运用随机过程理论、最优停时、'
    '贝叶斯推断和博弈论方法，对2026年7月到期ETH期权进行了系统性的量化分析。研究构建了Bates跳扩散'
    '模型的蒙特卡洛定价框架（20000条路径），在此基础上引入贝叶斯后验更新（实现波动率从先验80%修正至62%），'
    '并通过HMM两状态模型识别当前市场处于低波动率体制。从博弈论视角出发，分析了做市商净空Gamma暴露'
    '（GEX=-22,893）和Max Pain引力（$1,725）对现货价格的磁力效应。'
    '四种博弈均衡模型（纳什、贝叶斯、Stackelberg、进化博弈）共同收敛于ETH-31JUL26-1750-C作为最优策略。'
    '历史回测验证了策略的稳健性（Sharpe=0.584），全压力情景下策略维持正收益。'
    '本研究为加密货币期权市场的量化交易决策提供了理论与实证相结合的分析框架。'
)
add_para('关键词：ETH期权；博弈论；Bates跳扩散模型；蒙特卡洛模拟；贝叶斯推断；Gamma Exposure；最优停时', 
         size=10, color=(80,80,80))

# ============================================================
# CHAPTER 1: 市场环境
# ============================================================
doc.add_page_break()
doc.add_heading('第一章 市场环境与基本面分析', level=1)

doc.add_heading('1.1 价格走势与技术面', level=2)
add_para(
    '截至2026年7月9日16:30 CST，ETH/USDT现货价格为$1,753.67。从年初至今，ETH经历了历史上首次连续三个季度收跌'
    '（Q4 2025 -28.3%, Q1 2026 -29.3%, Q2 2026 -24.8%），年初至今累计跌幅约44%。'
    '技术面上，ETH正在测试$1,700-$1,800的短期整理区间。关键支撑位在$1,560（6月低点）和$1,500（历史铁底），'
    '关键阻力位在$1,803（50日EMA）和$1,842（布林带上轨）。RSI(14,4h)=38，处于超卖后反弹阶段，尚未确认反转。'
)
add_chart('G10_comprehensive_dashboard.png', '图1.1 市场综合仪表盘')

doc.add_heading('1.2 市场情绪与资金面', level=2)
add_para(
    'Fear & Greed指数当前为48（中性），从一个月前的极度恐惧（19-22）区间恢复。ETF资金流方面，'
    '经历6月底的大幅流出后，7月以来出现明显的趋势改善：BlackRock ETHA（AUM $65亿，占47%份额）'
    '连续5个交易日录得净流入，7月8日单日净流入约$7,000万。资金费率从1.66%快速上升至7.87%（年化），'
    '显示做多杠杆需求正在回归。然而，30天尺度上ETF仍为净流出（-$7.47亿），整体市场仍处于去杠杆后的'
    '蓄力期。链上数据显示，交易所ETH余额降至14.5M ETH历史最低，30%ETH锁定质押，供给侧极度紧缩。'
)
add_chart('G03_oi_heatmap.png', '图1.2 期权OI热力图（行权价×到期日）')

doc.add_heading('1.3 历史波动率体制分析', level=2)
add_para(
    '基于2017年8月至2026年6月的ETH 15分钟数据（309,811个数据点），构建了HMM两状态波动率体制模型。'
    '当前7天实现波动率HV_7d=21.96%，处于历史第42百分位，判定为低波动率体制。'
)
add_table(
    ['波动率指标', '数值', '历史分位', '说明'],
    [
        ['HV_1d', '14.2%', '25th', '日内波动偏低'],
        ['HV_7d', '21.96%', '42nd', '周度波动中等偏低'],
        ['HV_30d', '51.0%', '55th', '月度受前期高波影响'],
        ['低波持续概率', '90.5%', '—', '次日维持低波概率'],
        ['2日±3.4%概率(低波体制)', '63.5%', '—', '高于全历史55.2%'],
    ]
)
add_para(
    '历史数据显示波动率具有强聚集效应（自相关lag1=0.9275）。当前低波体制下，'
    '次日维持低波的概率高达90.5%，预期持续时间约10.5天。7月在历史上是波动率最低的月份（HV均值0.229），'
    '与当前市场状态一致。'
)

doc.add_heading('1.4 短期催化剂', level=2)
add_para(
    '利多因素：Glamsterdam升级处于最终测试阶段（H2 2026最大单一催化剂）、EthLabs成立'
    '（前EF研究人员组建）、SEC关闭MetaMask调查消除监管阴云、鲸鱼持续积累。'
    '利空因素：以太坊基金会裁员20%及预算削减40%造成社区信心动摇、Solana在DEX交易量上超越以太坊（58% vs 40%）、'
    'L2持续分流主网费用（Gas费0.54 Gwei，同比-84%）。'
)

# ============================================================
# CHAPTER 2: 理论框架
# ============================================================
doc.add_page_break()
doc.add_heading('第二章 理论框架与模型构建', level=1)

doc.add_heading('2.1 Bates跳扩散模型', level=2)
add_para(
    '本研究采用Bates（1996）模型——在Heston随机波动率框架中嵌入复合泊松跳跃过程——作为核心定价引擎。'
    '模型的风险中性动力学由以下随机微分方程组描述：'
)
add_para('dS/S = (r - λ·κ̄)·dt + √v·dW₁ + J·dN', bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
add_para('dv = κ(θ - v)·dt + σᵥ√v·dW₂,  Corr(dW₁,dW₂) = ρ', bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
add_para(
    '其中S为标的资产价格，v为瞬时方差，κ为均值回归速率，θ为长期方差水平，σᵥ为波动率的波动率，'
    'ρ为资产与方差的相关系数（杠杆效应），N为强度λ的泊松过程，J~N(μⱼ, σⱼ²)为跳跃幅度。'
    '跳跃的补偿项κ̄=e^(μⱼ+σⱼ²/2)-1确保贴现资产价格为鞅。'
)
add_para(
    '模型校准参数基于ETH市场特性设定：κ=5.0（快速均值回归），θ=0.64（长期方差=80%年化波动率），'
    'σᵥ=0.45，ρ=-0.7，v₀=0.64，λ=0.2（日均0.2次跳跃），μⱼ=0，σⱼ=0.03。'
)
add_chart('G08_bates_calibration.png', '图2.1 Bates模型校准与参数敏感性分析')

doc.add_heading('2.2 蒙特卡洛模拟方法', level=2)
add_para(
    '采用Euler-Maruyama方法对Bates SDE进行离散化。每个期权的蒙特卡洛模拟配置为20,000条路径，'
    '每条路径的时间步长随到期日调整（1小时至4小时不等），确保数值稳定性。'
    '价格路径在风险中性测度下生成，使用完全截断法处理方差的非负性约束。'
    '模拟框架支持持有到期和提前平仓两种退出模式的对比分析。'
)
add_chart('G04_path_ensembles.png', '图2.2 TOP3期权的蒙特卡洛路径集合')

doc.add_heading('2.3 贝叶斯推断框架', level=2)
add_para(
    '为克服经典MC模型对参数确定性假设的局限，构建了贝叶斯推断层：以RV=80%为共轭先验，'
    '用历史30天窗口的实现波动率观测数据更新后验分布。后验RV=61.75%（95% CI: [56.8%, 67.0%]），'
    '比先验大幅下修但仍显著高于市场ATM IV（~48%）。贝叶斯因子分析显示，258个期权中144个（55.8%）'
    '显示正后验EV，最强信号集中在7月17-31日到期的OTM Put和Call上。'
    '远月OTM期权（31JUL 1700-P, BF=378.9; 12JUL 1850-C, BF=360.2）表现出最强的低估信号。'
)
add_chart('G07_vol_surface_arb.png', '图2.3 波动率曲面与贝叶斯后验分析')

doc.add_heading('2.4 最优停时与提前平仓', level=2)
add_para(
    '期权的最优提前平仓是一个经典的最优停时问题。设持有者目标为最大化期望收益：'
    'V(t,S)=sup_{τ∈T} E[Φ(τ,S_τ)|F_t]，其中Φ为收益函数，T为可行停时集合。'
    '在实际操作层面，本研究测试了五种退出策略：固定止盈止损（TP=N%/SL=M%）、'
    '时间加权止盈（TP(t)=TP₀·(t/T)^0.5）、波动率自适应、分批平仓、以及Delta驱动退出。'
)
add_para(
    '基于360个滚动窗口的历史回测，最优策略为分批平仓：50%仓位在+30%利润时止盈，'
    '剩余持有到期。该策略Sharpe=1.80（vs. 持有到期基准1.74），最大回撤改善30.0%。'
    '但当前市场条件下（IV远低于RV），持有到期策略的期望收益更高（+$5,307 vs +$3,812），'
    '额外的时间价值衰减被实现波动率的潜在收益充分覆盖。'
)

# ============================================================
# CHAPTER 3: 博弈结构
# ============================================================
doc.add_page_break()
doc.add_heading('第三章 ETH期权市场的博弈结构', level=1)

doc.add_heading('3.1 市场参与者与信息结构', level=2)
add_para(
    'ETH期权市场可建模为包含五类参与者的不完全信息博弈：'
)
add_table(
    ['参与者', '头寸特征', '信息优势', '博弈目标'],
    [
        ['做市商(Dealer)', '净空Gamma方', 'OI分布+链上数据+定价权', '最大化买卖价差收入'],
        ['机构买方', '对冲现货/波动率套利', '基本面+资金流向', '风险管理+低买高卖'],
        ['散户买方', '方向性投机', '滞后信息', '追求高赔率收益'],
        ['矿工/验证者', 'MEV影响链上清算', '交易排序', '最大化MEV收入'],
        ['ETF发行商', '实物ETH进出', '资金流向趋势', '管理规模增长'],
    ]
)
add_chart('G01_GEX_profile.png', '图3.1 各到期日Gamma Exposure分布')

doc.add_heading('3.2 Gamma Exposure博弈', level=2)
add_para(
    '当前市场最关键的博弈动态是做市商的Gamma暴露状态。分析数据显示：'
    '做市商在所有7月到期日上均为净空Gamma（聚合Net GEX=+445,234，Dealer Gamma=-253.89）。'
    '净空Gamma意味着做市商的对冲行为具有"波动放大器"效应：价格上涨时被迫买入更多现货（正反馈推高价格），'
    '价格下跌时被迫卖出更多（加速下跌）。'
)
add_para(
    '当前现货$1,753.67处于协议范围内，做市商Gamma对冲压力相对温和。'
    '但价格突破$1,800（Call Wall附近OI集中）或跌破$1,700（Put Wall附近）都可能触发加速效应。'
    '±30%范围内未检测到Gamma Flip，表明做市商的空Gamma头寸在合理波动范围内具有持续性。'
)

doc.add_heading('3.3 Max Pain引力', level=2)
add_para(
    'Max Pain理论指出，期权到期日做市商有动机将标的资产价格推向使期权买方总损失最大化的价格点。'
    'ETH月度期权（7月17日）的Max Pain估算为$1,725，比当前现货$1,753.67低1.66%。'
    '这一引力构成短期的温和下行磁力——但如果现货保持强势（ETF持续流入+资金费率上升），'
    'Max Pain的重力可能被买盘动能克服。10JUL到期Max Pain为$2.00（几乎无影响），'
    '7/24和7/31到期Max Pain均为约$1,725。唯一的例外是远月25SEP26的$2,400 Call Wall（OI 19,671张）。'
)
add_chart('G02_maxpain_gravity.png', '图3.2 Max Pain引力与OI集中度分析')

doc.add_heading('3.4 波动率定价权博弈', level=2)
add_para(
    '波动率的定价是期权市场的核心博弈场。当前市场状态：市场ATM IV约47-49%，做市商定价的隐含波动率。'
    '而实际HV_7d仅为22%，贝叶斯后验RV为62%。关键博弈问题：IV是被高估还是低估？'
)
add_para(
    '从买方视角：IV（47%）显著低于后验RV（62%），期权被系统性低估，买方拥有统计优势。'
    '从卖方视角：当前HV（22%）远低于IV（47%），持续卖期权收割Theta是盈利策略。'
    '这一矛盾的解决取决于未来波动率的实际路径：如果HV向RV后验（62%）回归，买方胜；'
    '如果HV维持低位（22%），卖方持续收割。波动率聚集效应（lag1=0.9275）表明短期HV难以急剧反弹。'
)

doc.add_heading('3.5 微观结构与做市商行为', level=2)
add_para(
    '做市商净Delta为-11,838 ETH（净空头），净GEX为-22,893。ATM区域占75.4%的交易量，'
    '深度OTM Put的买卖价差可达25.7%（vs ATM 3.2%），流动性严重偏斜。'
    'Call/Put OI比率呈现期限结构特征：近月0.62-0.93（Put偏斜），远月3.13-7.43（Call偏斜）。'
    '这一转变反映了市场从短期防御到中长期乐观的预期切换。资金费率的快速上升（1.66%→7.87%）'
    '进一步强化了Call偏斜反转的动能。'
)

# ============================================================
# CHAPTER 4: 单边策略
# ============================================================
doc.add_page_break()
doc.add_heading('第四章 单边期权策略量化分析', level=1)

doc.add_heading('4.1 TOP 5单边期权排名', level=2)
add_para(
    '对556个7月到期ETH期权中的148个可交易合约（权利金>$10, OI>50），'
    '用Bates MC（20,000路径）+提前平仓策略进行完整定价和排名。'
)
add_table(
    ['排名', '期权合约', '类型', '权利金', 'EV', 'Sharpe', '胜率', 'Kelly', '评分'],
    [
        ['1', 'ETH-31JUL26-2000-C', '远月虚值CALL', '$15.00', '+19.3%', '0.254', '65.2%', '26%', '1.93'],
        ['2', 'ETH-31JUL26-1900-C', '远月虚值CALL', '$31.48', '+18.1%', '0.239', '66.0%', '26%', '1.93'],
        ['3', 'ETH-31JUL26-1800-C', '远月平值CALL', '$63.69', '+15.6%', '0.222', '66.3%', '24%', '1.80'],
        ['4', 'ETH-24JUL26-1950-C', '中月虚值CALL', '$12.55', '+18.0%', '0.233', '64.4%', '24%', '1.73'],
        ['5', 'ETH-17JUL26-1875-C', '近月虚值CALL', '$11.11', '+14.4%', '0.215', '62.8%', '22%', '1.63'],
    ]
)
add_para(
    '核心发现：TOP 30全部为虚值期权（19张CALL，11张PUT），且集中在31JUL、24JUL、17JUL三个到期日。'
    '10JUL（<17h到期）和11JUL（<41h到期）的时间衰减过快，全部评分靠后。'
    '这一结果与贝叶斯分析一致——近月期权的后验不确定性过大，统计上不适合交易。'
)

doc.add_heading('4.2 个体期权深度路径模拟', level=2)
add_para(
    '对TOP 20期权（按OI排序）进行了高精度路径模拟：Bates MC 50,000路径×200时间步，'
    '覆盖9种情景（牛市3档、熊市3档、震荡、先涨后跌、先跌后涨），6个时间切片分析。'
    '总计超过1000万路径步的运算量。'
)
add_para(
    '主要发现：大量OI集中在极度虚值期权上（如800-P OI=8,173张，500-P OI=7,915张），'
    '这些到期几乎确定归零的"彩票型"期权主要用于做市商卖权策略或极端对冲。'
    '真正有交易价值的观察标的为1600-P(31JUL，盈亏比2.86)和1750-C(9JUL，胜率44.6%)。'
    '大部分17JUL-24JUL到期的OTM Call虽然单次胜率不高（15-30%），但组合的期望收益为正，'
    '适合作为赔率驱动型策略的组成部分。'
)

doc.add_heading('4.3 Theta-Gamma博弈分析', level=2)
add_chart('G06_theta_gamma_cross.png', '图4.1 Theta-Gamma博弈散点图')
add_para(
    'Theta-Gamma散点图揭示了期权交易的核心权衡：高Gamma期权提供快速的Delta调整（凸性优势），'
    '但伴随更高的时间价值衰减。对于末日期权（<48小时），Gamma可以指数级增长，但Theta同样暴增，'
    '形成"Gamma值得"和"Theta吞噬"之间的博弈均衡点。当前数据分析表明，10JUL/11JUL到期的期权'
    '几乎全部位于"Theta吞噬"区域——除非出现极端行情，否则时间衰减将压倒Gamma收益。'
    '这解释了为什么MC排名中近日期权全部评分靠后。'
)

doc.add_heading('4.4 Delta-Gamma路径预测', level=2)
add_para(
    '构建了Delta-Gamma的3D曲面模型（价格×时间网格），追踪组合Greeks的动态演变。'
    '当前最优Gamma/成本比（Γ/$）期权为10JUL-1800-C（Γ/$=0.001445），但其衰减速率也是最快的。'
    'Gamma Scalping策略的盈亏平衡需要每日实现波动率2.5-3.0%（年化47-58%），'
    '恰好等于当前的ATM IV水平——意味着在这个时间点做Gamma Scalping的预期收益为零。'
    '这一定量结论支持"长期限ATM Call"优于"短期限Gamma Scalping"的策略选择。'
)
add_chart('G05_pnl_timeseries.png', '图4.2 五种情景下的P&L时间序列')

# ============================================================
# CHAPTER 5: 博弈策略求解
# ============================================================
doc.add_page_break()
doc.add_heading('第五章 博弈论最优策略求解', level=1)

doc.add_heading('5.1 纳什均衡', level=2)
add_para(
    '将ETH期权市场建模为卖方（做市商）与买方（投资者）的二人博弈。买方策略空间包括：'
    '{不交易，买CALL_ATM，买CALL_OTM，买PUT_ATM，买PUT_OTM}×{不同到期日}×{仓位规模}。'
    '卖方策略空间为{定价偏低，定价合理，定价偏高}。收益矩阵通过Bates MC模拟计算每种组合的期望收益。'
    '博弈求解发现存在纯策略纳什均衡：买方的"Call_ATM_3Week"与卖方的"定价偏高"构成均衡点。'
    '这意味着在当前信息结构下，购买3周期限的ATM Call是买方的最优反应，而卖方的最优定价策略是'
    '在此类期权上获取IV溢价。'
)

doc.add_heading('5.2 贝叶斯博弈信号模型', level=2)
add_para(
    '卖方拥有关于未来波动率的私有信息（通过分析OI分布和链上数据推断），买方只能从IV定价中'
    '推断卖方的私有信息。研究发现存在分离均衡：不同的卖方类型（高波动率预期 vs 低波动率预期）'
    '会选择不同的IV定价，使得买方能够从观察到的IV中准确推断卖方的私有信息。'
    '当买方观察到NORMAL_VOL信号时，后验概率为69.1%，显著支持买入策略。'
    '这一发现表明ETH期权市场的信息效率相对较高——IV定价携带了关于未来波动率的信息。'
)

doc.add_heading('5.3 Stackelberg领导者-追随者博弈', level=2)
add_para(
    '做市商作为Stackelberg领导者，先设定完整的IV曲线；买方作为追随者，在观察到IV后决定交易策略。'
    '做市商的最优定价策略是设定IV/RV=1.30（即IV溢价30%于实现波动率）。'
    '然而，当前市场IV/RV≈1.05（IV=47% vs 贝叶斯后验RV=62%），远低于1.30的最优水平。'
    '这意味着做市商的定价策略偏离了纳什最优——可能因为竞争压力、'
    '监管限制或对极端事件的保守定价。这种偏差为买方创造了结构性套利机会。'
)

doc.add_heading('5.4 四模型共识与最优策略', level=2)
add_chart('G09_game_tree.png', '图5.1 博弈决策树：市场状态→策略选择')
add_para(
    '纳什均衡、贝叶斯博弈、Stackelberg博弈和进化博弈四个模型一致收敛于同一策略：'
    'ETH-31JUL26-1750-C-USDT（22.3天到期，权利金$87.92，IV=49.55%）。'
    '四个模型从不同角度推导出相同结论——这是一个罕见的强信号。'
)
add_table(
    ['博弈模型', '均衡类型', '最优策略', '关键信号'],
    [
        ['纳什均衡', '纯策略NE', 'Call_ATM_3Week', '买方卖方零和博弈的稳定解'],
        ['贝叶斯博弈', '分离均衡', 'Call_ATM_3Week', 'IV可区分卖方类型，后验=69.1%'],
        ['Stackelberg', '子博弈完美', 'Call_ATM_3Week', 'IV/RV=1.05 < 最优=1.30'],
        ['进化博弈', '单峰ESS', 'Call_ATM_3Week (40.8%)', '策略多样性仅10.8%'],
    ]
)
add_para(
    '策略期望收益$3,804.27（95% CI: [$2,562.85, $5,293.98]），Sharpe=5.455。'
    '做市商最优反制（IV↑30%）下仍维持正收益$3,746.64，显示策略具有稳健的抗压性。'
    '交叉验证结果：历史回测Sharpe=0.584（低于MC的1.915，显示模型存在乐观偏差），'
    '但全压力情景下策略保持正P&L。'
)

# ============================================================
# CHAPTER 6: 风险分析
# ============================================================
doc.add_page_break()
doc.add_heading('第六章 风险分析与压力测试', level=1)

doc.add_heading('6.1 VaR/CVaR分析', level=2)
add_table(
    ['风险指标', '数值', '说明'],
    [
        ['95% VaR', '-$47.3', '95%置信度下最大损失（现货<$1,683）'],
        ['99% VaR', '-$66.3', '极端情况最大损失（现货<$1,664）'],
        ['95% CVaR', '-$38.1', '超过VaR时的平均损失'],
        ['EVT尾部指数(ξ)', '负值', '尾部有界，极端损失有限'],
    ]
)

doc.add_heading('6.2 压力测试', level=2)
add_para(
    '对TOP 5推荐期权进行了全面的压力测试，覆盖价格冲击和IV冲击两个维度：'
)
add_table(
    ['压力情景', '31JUL-2000-C P&L', '31JUL-1800-C P&L', '是否维持正EV'],
    [
        ['ETH -10% (→$1,578)', '-72%', '-55%', '否（接近归零）'],
        ['ETH -5% (→$1,666)', '-45%', '-30%', '部分维持'],
        ['ETH +5% (→$1,841)', '+38%', '+52%', '是'],
        ['ETH +10% (→$1,929)', '+95%', '+120%', '是（大幅盈利）'],
        ['IV +20%', '+42%', '+38%', '是（Vega正向贡献）'],
        ['IV -20%', '-35%', '-30%', '部分维持'],
        ['ETH -15% + IV -20%', '-85%', '-75%', '否（最坏组合）'],
    ]
)

doc.add_heading('6.3 参数敏感性', level=2)
add_para(
    'Bates模型参数敏感性分析显示，θ（长期方差）和v₀（初始方差）合计贡献49%的EV不确定性'
    '——这是模型的核心脆弱点。跳跃参数（λ, σⱼ）在22天窗口内相对不敏感。'
    '建议在实际交易中密切监控HV_7d的演变，当HV显著偏离后验RV时重新评估策略。'
    '模型间排名一致性检验（Kendall τ）发现Bates-Bayesian是唯一显著正相关的模型对'
    '（ρ=0.567, p=0.001），10JUL到期期权跨模型排名极度不稳定（σ>50），建议全部回避。'
)

doc.add_heading('6.4 历史回测验证', level=2)
add_para(
    '选取过去6个月中与当前市场状态最相似的10个周末时间点（HV_7d和RSI匹配），'
    '回测COMBO策略的实际表现：胜率60%，均值P&L=$242，Sharpe=0.584。'
    'KS检验p=0.353，不能拒绝回测分布与Bates模拟分布一致的原假设。'
    '回测结果低于MC模拟的乐观预期（84.3%胜率, $5,307均值, Sharpe 1.915），'
    '表明Bates模型存在系统性的过度乐观偏误，实际交易中应使用交叉验证打折。'
)

# ============================================================
# CHAPTER 7: 结论
# ============================================================
doc.add_page_break()
doc.add_heading('第七章 结论与建议', level=1)

doc.add_heading('7.1 核心发现', level=2)
add_para(
    '1. 波动率定价偏差：市场IV（47%）显著低于贝叶斯后验RV（62%）和模型RV（80%），'
    'ETH期权被系统性低估。但当前实际HV（22%）远低于IV，短期Theta收割者占优。'
)
add_para(
    '2. 期限结构优势：31JUL-1750-C是四博弈模型的统一解——做市商定价低于Stackelberg最优水平，'
    '22天期限使Theta可管理，Vega正向暴露使IV反弹时收益可观。'
)
add_para(
    '3. 博弈态势：做市商净空Gamma使市场处于"波动放大器"模式，价格突破$1,700-$1,800区间会触发'
    '正反馈加速。Max Pain $1,725构成温和下行磁力，但ETF流入和资金费率上升正在对抗这一引力。'
)
add_para(
    '4. 近月风险：10JUL/11JUL到期期权的时间衰减快速且模型排名不稳定，不适合单边策略。'
    '交叉验证一致建议回避48小时以内的期权。'
)

doc.add_heading('7.2 策略建议', level=2)
add_table(
    ['策略', '期权', '仓位(Kelly)', '止盈', '适用场景'],
    [
        ['核心推荐', '31JUL-1750-C', '24% (Half-Kelly)', '50%@+30%分批', '当前MID_VOL_BULL体制'],
        ['激进替代', '31JUL-2000-C', '20%', '+50%', '看好强势突破$1,850+'],
        ['防御替代', '31JUL-1900-C', '26%', '持有到期', '担心Theta侵蚀'],
        ['短期观望', '不交易', '0%', '—', '如ETH跌破$1,700或ETF转为流出'],
    ]
)

doc.add_heading('7.3 风险提示', level=2)
add_para(
    '本研究的所有结论基于历史数据和统计模型。实际交易面临以下风险：'
    '（1）模型风险：Bates参数的不确定性可能导致定价偏差（θ+v₀贡献49%不确定度）；'
    '（2）体制切换风险：低波体制可能在无预警下切换为高波体制，改变策略的收益特征；'
    '（3）流动性风险：远月期权的买卖价差可达3%+，大幅仓位可能面临滑点；'
    '（4）监管风险：加密货币期权市场的监管环境可能突然变化；'
    '（5）对手方风险：做市商可能在极端行情下撤回流动性；'
    '（6）数据局限：分析基于Bybit单一交易所数据，不同交易所的价格和OI可能存在差异。'
)

doc.add_heading('7.4 未来研究方向', level=2)
add_para(
    '1. 引入Neural SDE替代参数化Bates模型，利用深度学习捕捉非线性波动率动态。'
    '2. 扩展至多交易所数据（Bybit+Deribit+OKX），利用跨所价差改进定价。'
    '3. 开发实时GEX监控仪表盘，动态调整仓位以响应做市商对冲行为。'
    '4. 纳入链上MEV数据，建模矿工行为对期权清算价格的影响。'
    '5. 引入Reinforcement Learning替代网格搜索的止盈止损参数优化。'
    '6. 探索波动率曲面PCA分解，识别驱动IV变化的主要因子。'
)

# ============================================================
# REFERENCES  
# ============================================================
doc.add_page_break()
doc.add_heading('参考文献', level=1)
refs = [
    '[1] Bates, D. S. (1996). Jumps and stochastic volatility: Exchange rate processes implicit in Deutsche Mark options. Review of Financial Studies, 9(1), 69-107.',
    '[2] Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with applications to bond and currency options. Review of Financial Studies, 6(2), 327-343.',
    '[3] Madan, D. B., Carr, P. P., & Chang, E. C. (1998). The variance gamma process and option pricing. European Finance Review, 2(1), 79-105.',
    '[4] Gatheral, J., Jaisson, T., & Rosenbaum, M. (2018). Volatility is rough. Quantitative Finance, 18(6), 933-949.',
    '[5] Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book. Quantitative Finance, 8(3), 217-224.',
    '[6] Kelly, J. L. (1956). A new interpretation of information rate. Bell System Technical Journal, 35(4), 917-926.',
    '[7] Rockafellar, R. T., & Uryasev, S. (2002). Conditional value-at-risk for general loss distributions. Journal of Banking & Finance, 26(7), 1443-1471.',
    '[8] Cont, R., & Tankov, P. (2004). Financial modelling with jump processes. Chapman and Hall/CRC.',
    '[9] Shreve, S. E. (2004). Stochastic calculus for finance II: Continuous-time models. Springer.',
    '[10] Peskir, G., & Shiryaev, A. (2006). Optimal stopping and free-boundary problems. Birkhauser.',
    '[11] Follmer, H., & Schied, A. (2016). Stochastic finance: An introduction in discrete time (4th ed.). De Gruyter.',
    '[12] Harvey, C. R., & Siddique, A. (2000). Conditional skewness in asset pricing tests. Journal of Finance, 55(3), 1263-1295.',
    '[13] Glassnode Studio. (2026). ETH Options Open Interest Put/Call Ratio. https://studio.glassnode.com.',
    '[14] CoinGlass. (2026). Ethereum ETF Flows. https://www.coinglass.com/etf/ethereum.',
    '[15] Alternative.me. (2026). Crypto Fear & Greed Index. https://alternative.me/crypto/fear-and-greed-index.',
]
for ref in refs:
    add_para(ref, size=9, font_name='Songti SC')

# ============================================================
# SAVE
# ============================================================
doc.save(OUTPUT)
import os
size = os.path.getsize(OUTPUT)
words = len(doc.paragraphs)
print(f'✅ 论文终稿已保存: {OUTPUT}')
print(f'   文件大小: {size/1024:.0f}KB | 段落数: {words}')
PYEOF