# Crypto Options Dashboard Design Research Report
> Compiled: 2026-07-08 | For: BTC/ETH Options Quant Dashboard

---

## 1. Professional Crypto Options Analytics Platforms

### 1.1 Deribit (deribit.com)
**URL:** https://www.deribit.com | https://insights.deribit.com/exchange-updates/introducing-new-user-interface

**Key Design Patterns:**
- **Dark theme** across all surfaces — deep navy/charcoal (#0a0e17 - #1a1f2e) with accent colors for buy/sell (green/red)
- **Top navigation bar** with instrument selector, account info, and market summary ticker
- **Options chain table** — each row = one strike, columns show bid/ask/IV/Greeks per expiry; calls on left, puts on right
- **Order ticket panel** — slides in from right, shows multi-leg builder, P&L diagram preview
- **Chart area** — TradingView-powered candlestick with options volume overlay, adjustable timeframes
- **Real-time streaming** via WebSocket for all prices, orderbook depth, last trades

**What to Copy:**
- Dense data table layout for options chain with color-coded bid/ask sizes
- Slide-in order/analysis panel (saves horizontal space)
- Instrument+expiry selector as persistent header bar
- WebSocket-based real-time price tickers in compact header bars

**Complexity:** Hard (full orderbook + trading UI)

---

### 1.2 SignalPlus (signalplus.com)
**URL:** https://www.signalplus.com | Review: https://finestel.com/blog/signalplus-review

**Key Design Patterns:**
- "Best-in-class dashboard" for crypto options — pricing, analytics, liquidity aggregation, multi-vendor connectivity
- Uses **TradingView charts** for all price displays — industry standard
- **Unified analytics workspace** combining options pricing + Greeks visualization + execution
- **Customizable dashboard** with saved layouts — drag-and-drop widget panels
- **Multi-exchange view** — shows aggregated liquidity across Deribit, OKX, etc.
- **Risk management dashboard** integrated with position monitoring

**What to Copy:**
- Drag-and-drop dashboard grid system (React Grid Layout or similar)
- TradingView integration for candlestick/price charts
- Saved layout presets per user
- Multi-source data aggregation in single view

**Complexity:** Medium-Hard

---

### 1.3 Amberdata AD Derivatives (amberdata.io/ad-derivatives)
**URL:** https://www.amberdata.io/ad-derivatives | https://www.amberdata.io/derivatives-info

**Design Patterns:**
- **Institutional-grade** crypto derivatives analytics
- **Volatility surface visualization** — 3D/2D views of IV across strikes and expiries
- **Trade flow monitoring** — track large trades, OI changes, dealer positioning
- **Realized volatility charts** with historical comparison
- **Customizable dashboards** — save favorite views and widgets
- **Risk monitoring dashboards** for portfolio-level exposure

**What to Copy:**
- Vol surface widget (3D Plotly or 2D heatmap)
- Open Interest change tracker (bar chart by strike/expiry)
- Trade flow table with size filtering
- "Save dashboard layout" feature

**Complexity:** Medium

---

### 1.4 ApexVol (apexvol.com)
**URL:** https://apexvol.com | https://apexvol.com/greeks-heatmap | https://apexvol.com/features

**Design Patterns:**
- **Greeks Heatmap** — 2D color grid: X-axis = strikes, Y-axis = expirations, cell color = Greek value (Delta, Gamma, Theta, Vega, Vanna, Charm, Rho)
- **3 visualization modes**: 2D heatmap, 3D surface (Plotly), multi-line chart
- **Volatility surface** — professional IV surface across strikes/expiries
- **Options flow tracker** — unusual activity detection
- **Strategy lab** — build and analyze multi-leg strategies
- **Dark theme** with neon accent colors for Greeks

**What to Copy (HIGH PRIORITY):**
- Greeks heatmap grid is PERFECT for showing your model outputs (Bates/Rough Heston/VG-SV)
- 3 visualization modes (2D heatmap + 3D surface + line chart) for model comparison
- Color scale: blue (low) → white (neutral) → red/orange (high)

**Complexity:** Medium (Plotly.js handles the heavy lifting)

---

### 1.5 Block Scholes (blockscholes.com)
**URL:** https://www.blockscholes.com | Data: https://www.blockscholes.com/data

**Design Patterns:**
- **Real-time analytics dashboard** — IV timeseries, volume breakdown & open interest
- Now available on **Bloomberg Terminal**
- **Interactive analytics** for spot, futures, and options markets
- **Historical data visualization** with custom charting
- **Cloud-native architecture** for real-time data streaming

**What to Copy:**
- Time-series comparison charts (IV vs HV, model vs market)
- Volume/OI breakdown by instrument type

**Complexity:** Medium

---

### 1.6 Greeks.live (greeks.live)
**URL:** https://www.greeks.live | https://www.greeks.live/deribit/options/BTC

**Design Patterns:**
- **Professional Option Traders' Tool Kit**
- RFQ Platform, Lending Tools, **SABR Backtest**
- Data Lab with PnL Analysis
- Auto DDH (Dynamic Delta Hedging) and Auto Delivery tools
- Options chain view by instrument (BTC/ETH)
- Mobile-first webapp + native iOS/Android

**What to Copy:**
- SABR model backtesting interface (parameter calibration view)
- PnL Analysis dashboard layout
- Mobile-responsive design for on-the-go monitoring

**Complexity:** Medium

---

### 1.7 Paradigm (paradigm.co)
**URL:** https://www.paradigm.co | https://www.paradigm.co/blog/paradigm-signalplus-a-game-changing-partnership-for-options-traders

**Design Patterns:**
- **Institutional block trading** — RFQ (Request for Quote) workflow
- **Chat-based negotiation** integrated into trading interface
- **Multi-leg spread builder** for complex options strategies
- **Integration with SignalPlus** for embedded analytics
- **120+ products** across exchanges

**What to Copy:**
- Multi-leg strategy builder UI (if you add strategy construction)
- RFQ-style quote comparison panel

**Complexity:** Hard (requires execution integration)

---

### 1.8 PandaBull (pandabull.io)
**URL:** https://pandabull.io | https://pandabull.io/crypto-options-flows

**Design Patterns:**
- **Crypto Options Flows Dashboard** — tracks net flows for ADA, AVAX, BTC, DOGE, ETH
- **Time-series tracking** of net flows to identify momentum shifts, volatility demand, market turning points
- **Futures + Options analytics** covering funding rates, open interest, liquidations
- **Comparison view** — always compare flows across instruments

**What to Copy:**
- Net flow time-series charts with directional coloring (green = net buying, red = net selling)
- Multi-instrument comparison in single view
- OI change indicators

**Complexity:** Easy

---

### 1.9 Quant Data (quantdata.us)
**URL:** https://quantdata.us

**Design Patterns:**
- **Exchange-licensed options order flow** dashboard
- Dark pool prints tracking
- **Dealer exposure visualization**
- **Live news feed** alongside market data
- **IV surface visualization** — shows shape and movement of implied volatility across strikes
- iOS/Android apps with real-time streaming

**What to Copy:**
- Options flow feed with filtering (by size, type, time)
- Dealer gamma exposure (GEX) widget
- Real-time news + flow combined view

**Complexity:** Medium

---

## 2. Quantitative / Prop Trading Dashboard Patterns

### 2.1 General Quant Dashboard Design
**Source:** Dribbble search + various articles

**Key Patterns:**
- **Z-pattern layout**: Top-left = most critical (price, PnL), scan across → bottom-right = details
- **Card-based widgets** — each metric in its own card with sparkline
- **KPI row at top** — 4-6 key metrics in a horizontal strip: PnL, Exposure, VaR, Sharpe, Win Rate
- **Conditional coloring** — green/red for positive/negative, yellow/amber for warning thresholds
- **Always-visible status bar** — connection status, last update timestamp, data latency

**What to Copy:**
- KPI strip at top with sparklines
- Color thresholds for risk metrics (VaR > limit → amber → red)
- Status bar with WebSocket connection health

**Complexity:** Easy

---

### 2.2 Deephaven Real-Time Trading Dashboard
**URL:** https://deephaven.io/blog/2025/11/13/real-time-trading-dashboard

**Design Patterns:**
- **Production-grade trading dashboard** in ~100 lines of Python
- Built with Deephaven's real-time query engine
- **Live P&L, risk monitoring, technical analysis**
- Table-based data display with real-time updates
- Python-driven UI generation

**What to Copy:**
- Minimal-code approach to real-time dashboards
- Table-based position monitoring with auto-updating cells

**Complexity:** Easy (Deephaven) / Medium (custom)

---

### 2.3 TradesViz Options Command Center
**URL:** https://www.tradesviz.com/blog/options-command-center

**Design Patterns:**
- **Portfolio-level options dashboard** — aggregate view across all option positions
- Greeks aggregation (portfolio-level Delta, Gamma, Theta)
- Expiration calendar with position overlay
- P&L breakdown by strategy type

**What to Copy:**
- Portfolio Greeks summary card
- Expiration timeline/calendar widget

**Complexity:** Easy-Medium

---

## 3. Bloomberg Terminal Style Dashboards

### 3.1 FinTerm (GitHub Open Source)
**URL:** https://github.com/topics/bloomberg-terminal

**Design Patterns:**
- **TUI (Terminal User Interface)** built with Python + Textual framework
- Real-time market data, charts, news, sentiment in terminal
- Bloomberg-style dense information display
- Keyboard-driven navigation

**What to Copy:**
- Dense data grid pattern (many metrics in small space)
- Keyboard shortcuts for power users

**Complexity:** Medium (Textual framework)

---

### 3.2 Bloomberg-Style Dark Theme
**URL:** https://adminlte.io/blog/dark-dashboard-templates

**Key Patterns:**
- **Color palette**: Background #0D1117 / #161B22, Panels #1C2333, Text #E6EDF3
- **Accent colors**: Buy/Long = #26A69A (teal-green), Sell/Short = #EF5350 (coral-red), Neutral = #42A5F5 (blue)
- **Typography**: Monospace for numbers (JetBrains Mono, Fira Code), sans-serif for labels
- **Grid density**: 12-column grid, minimal padding between cards
- **Information hierarchy**: Price > Greeks > Risk > Signals, left-to-right, top-to-bottom

**Implementation Complexity:** Easy (CSS/theme)

---

## 4. Advanced Dashboard Features

### 4.1 Options Flow Visualization
**Pattern:** Real-time scrolling feed of large trades, color-coded by type (call/put), size by font weight/color intensity.

**Key references:** Quant Data, PandaBull, ApexVol, Bullflow

**Implementation:**
- WebSocket stream → filter by size threshold → render as scrolling table
- Each row: time | instrument | type | strike | size | premium | IV
- Background color gradient based on trade size percentile

**Complexity:** Medium

---

### 4.2 Greeks Heatmap / Vol Surface
**Pattern:** 2D color grid (strikes × expirations) for each Greek, plus 3D surface view for IV.

**Key reference:** ApexVol Greeks Heatmap

**Implementation:**
- Plotly.js heatmap for 2D, Plotly 3D surface for vol surface
- Color scale: diverging (cool-warm) for Delta, sequential for Vega/Theta
- Interactive: hover shows exact value, click selects strike/expiry

**Complexity:** Medium

---

### 4.3 Real-Time Streaming (WebSocket)
**Pattern:** Persistent WebSocket connections with automatic reconnection, data buffered client-side.

**Key references:** All professional platforms use WebSocket for prices

**Implementation:**
- Deribit WebSocket API for live options data
- Client-side: useRef for WS instance, custom hook for connection management
- Connection status indicator (green/yellow/red dot)
- Buffering: collect ticks, batch-render at 100ms intervals

**Complexity:** Medium

---

### 4.4 Multi-Timeframe Synchronized Views
**Pattern:** Timeframe selector (1m, 5m, 15m, 1H, 4H, 1D) that syncs across all charts on page.

**Key reference:** TradingView, SignalPlus

**Implementation:**
- Shared timeframe state (React Context or Zustand)
- All chart components subscribe to same timeframe
- TradingView Lightweight Charts for candlestick, Plotly for derived metrics

**Complexity:** Easy-Medium

---

### 4.5 Alert / Notification System
**Pattern:** Rule-based alerts with visual + sound notifications.

**Implementation:**
- Alert rules: price threshold, vol spike, model disagreement, risk limit breach
- Toast notifications (top-right) + optional sound
- Alert history panel
- Browser Notification API for background alerts

**Complexity:** Easy

---

### 4.6 Position Sizing Calculator
**Pattern:** Integrated calculator using Kelly Criterion / CVaR-based sizing.

**Key references:** https://pooyagolchian.com/blog/portfolio-risk-var-cvar-kelly-criterion-2026

**Implementation:**
- Input: account size, risk %, stop distance, win rate (from backtest)
- Output: position size in contracts, max loss, expected return
- Visual risk gauge (speedometer-style or bar)
- Already have Kelly/CVaR — just needs calculator UI

**Complexity:** Easy

---

### 4.7 Correlation Matrix / Risk Decomposition
**Pattern:** Interactive heatmap matrix for factor correlations + bar chart for risk contribution.

**Implementation:**
- Plotly heatmap for correlation matrix (already have factor collision matrix)
- Horizontal bar chart for risk decomposition by factor/position
- Click on cell → drill down to time series of that pair

**Complexity:** Easy (already have data)

---

## 5. Specific Design Elements for Your Dashboard

### 5.1 Model Confidence / Factor Agreement
**How to show it:**
- **Consensus meter** — horizontal bar showing how many models agree (0/3 to 3/3)
- **Model vote grid** — 3×1 grid (Bates | Rough Heston | VG-SV) with colored chips: 🟢 Buy / 🟡 Neutral / 🔴 Sell
- **Confidence score** — weighted average of model probabilities, displayed as gauge or percentage
- **Disagreement highlight** — when models diverge significantly, flash the row yellow/amber

**Complexity:** Easy

---

### 5.2 Options Chain with Greeks Display
**How to show it:**
- **Split-table layout**: Calls on left, strike in middle, Puts on right (Deribit pattern)
- **Color-coded Greeks**: Gamma (intensity = nearer expiration), Theta (red for high decay), Vega (blue for high sensitivity)
- **Sparkline per strike**: small inline chart showing IV trend for that strike
- **Model price column**: show your model's fair value vs market price with % difference

**Complexity:** Medium

---

### 5.3 Chart Types for Real-Time Options Data
**Recommended stack:**
| Data Type | Chart Type | Library |
|---|---|---|
| ETH Spot Price | Candlestick | TradingView Lightweight Charts |
| IV Term Structure | Line chart (multi-expiry) | Plotly.js / Recharts |
| Vol Surface | 3D Surface / 2D Heatmap | Plotly.js |
| Option Flow | Scrolling table + bar chart | Custom + Recharts |
| Greeks (single) | 2D Heatmap | Plotly.js |
| Model Comparison | Overlaid line charts | Recharts / ECharts |
| Risk Metrics (VaR/CVaR) | Gauge + time-series | Custom SVG |
| HMM Regime | Colored background bands on price chart | TradingView overlay |
| Factor Collision | Heatmap matrix | Plotly.js |
| P&L | Waterfall / bar chart | Recharts |

**Key insight:** Use **TradingView Lightweight Charts** for any OHLC/candlestick data and **Plotly.js** for scientific/3D visualizations. Don't mix charting libraries unnecessarily — 2-3 max.

**Complexity:** Medium

---

### 5.4 Risk Concentration Display
**How to show it:**
- **Donut/treemap** — position size by strike/expiry, sized by delta exposure
- **Risk heatmap table** — rows = strikes, columns = risk metrics (Delta $, Gamma $, Theta/day), cells color-coded
- **Exposure curve** — line chart showing P&L at various spot prices (±10%, ±20%, ±30%)
- **Concentration warning** — if any single strike > X% of portfolio, highlight red

**Complexity:** Easy-Medium

---

## 6. Open Source Projects on GitHub

### 6.1 Top Projects

| Project | URL | Description | Relevance |
|---|---|---|---|
| **btc-options-flow** | https://github.com/laloquidity/btc-options-flow | Real-time BTC options flow dashboard from Deribit API, whale trade tracking | ⭐⭐⭐⭐⭐ Direct match |
| **OpenAlgo** | https://github.com/marketcalls/openalgo | Open source algo trading platform, 12 built-in analytical tools for options | ⭐⭐⭐⭐ Options analytics |
| **CryptoPulse (CoinPulse)** | https://github.com/adrianhajdin/coinpulse | Next.js 16 crypto dashboard with WebSockets + CoinGecko, real-time data | ⭐⭐⭐⭐ UI reference |
| **FinTerm** | https://github.com/topics/bloomberg-terminal | Python Textual TUI for financial analysis, Bloomberg-style | ⭐⭐⭐ TUI inspiration |
| **visualize_crypto_options** | https://github.com/BarendPotijk/visualize_crypto_options | Python script for visualizing Deribit options (BTC, ETH, SOL, USDC) | ⭐⭐⭐⭐ Deribit viz |
| **dgcar/crypto-options-pricing** | https://github.com/dgcar/crypto-options-pricing | Python options pricing with Deribit data, model comparison | ⭐⭐⭐⭐ Model comparison |
| **awesome-options-analytics** | https://github.com/FlashAlpha-lab/awesome-options-analytics | Curated list of options tools, libraries, data providers | ⭐⭐⭐⭐ Resource list |
| **India's Best Option Hub** | https://github.com/MrChartist/india-s-best-option-hub | Browser-based options & futures analytics terminal (NSE) | ⭐⭐⭐ UI patterns |
| **Crypto-Realtime-QuestDB** | https://github.com/marketcalls/Crypto-Realtime-QuestDB | Real-time crypto analytics with QuestDB + FastAPI + WebSocket | ⭐⭐⭐ Backend reference |
| **market-regime-detection** | https://github.com/Sakeeb91/market-regime-detection | HMM regime detection with ML for market states | ⭐⭐⭐ HMM reference |
| **RegimeForecast** | https://regimeforecast.com | Real-time HMM regime detection signals | ⭐⭐⭐⭐ HMM UI reference |
| **OpenBB** | https://github.com/OpenBB-finance/OpenBB | Open data platform — not options-specific but great dashboard patterns | ⭐⭐⭐ UI patterns |

---

## 7. Recommended Tech Stack for Your Dashboard

Based on research, here's the ideal stack:

```
Frontend Framework: React 18+ / Next.js (for SSR + API routes)
State Management:  Zustand (lightweight, perfect for real-time data)
UI Components:     shadcn/ui (Tailwind-based, dark theme built-in)
Charts:           
  - TradingView Lightweight Charts (candlestick/OHLC)
  - Plotly.js (3D vol surface, heatmaps, scientific charts)
  - Recharts (simple line/bar/area charts)
Layout:            react-grid-layout (draggable/resizable widgets)
Real-time:         Native WebSocket + custom useWebSocket hook
Theme:             Dark (#0D1117 base, #161B22 cards) with Tailwind CSS
Tables:            TanStack Table (virtualized for options chain)
Backend:           Python FastAPI (WebSocket server) + your existing models
Deployment:        Vercel (frontend) + self-hosted (backend)
```

---

## 8. Dashboard Layout Recommendation

Based on all research, here's an optimal layout for your dashboard:

```
┌──────────────────────────────────────────────────────────────┐
│  HEADER BAR: ETH Price │ 24h Change │ IV Index │ Status Dot │
├──────────┬──────────┬──────────┬──────────┬──────────────────┤
│  KPI     │  KPI     │  KPI     │  KPI     │  ALERTS PANEL    │
│  Spot    │  VaR     │  Kelly % │  Regime  │  (right sidebar) │
│  $3,200  │  -$4.2K  │  15%     │  🟢 Bull │                  │
├──────────┴──────────┴──────────┴──────────┤                  │
│  MAIN CHART: ETH Candlestick + HMM Regime  │                  │
│  Overlay (TradingView Charts)              │                  │
├──────────────────┬────────────────────────┤                  │
│ MODEL RANKINGS   │ FACTOR COLLISION       │                  │
│ Bates │ RH │ VG  │ Correlation Heatmap    │                  │
│ 🟢 🟡 🔴 consensus│ (Plotly)              │                  │
├──────────────────┴────────────────────────┤                  │
│  OPTIONS CHAIN: Greeks Heatmap Grid       │                  │
│  (strikes × expirations, color = Greek)   │                  │
├───────────────────────────────────────────┤                  │
│  RISK DECOMPOSITION │ POSITION SIZING    │                  │
│  (bar chart)        │ (Kelly calculator) │                  │
├───────────────────────────────────────────┴──────────────────┤
│  FOOTER: WebSocket Status │ Last Update │ Data Latency (ms)  │
└──────────────────────────────────────────────────────────────┘
```

---

## 9. Quick Wins (Easy, High Impact)

1. **Dark theme overhaul** — implement the Bloomberg-style dark palette immediately (Easy)
2. **KPI strip at top** — 4-6 key metrics with sparklines (Easy)
3. **Model consensus indicator** — green/yellow/red dot system (Easy)
4. **WebSocket status indicator** — connection health dot (Easy)
5. **Alert toast system** — rule-based notifications (Easy)
6. **Position size calculator widget** — Kelly/CVaR input form (Easy)
7. **Correlation heatmap upgrade** — make it interactive (Easy)

## 10. Medium Effort, High Value

8. **Greeks heatmap grid** — Plotly.js 2D heatmap for option Greeks (Medium)
9. **Vol surface 3D view** — Plotly 3D surface for IV (Medium)
10. **Options chain table** — virtualized, color-coded with model vs market prices (Medium)
11. **Drag-and-drop layout** — react-grid-layout for customizable dashboard (Medium)
12. **HMM regime bands** — overlay on price chart (Medium)
13. **Risk decomposition chart** — bar chart of risk by factor (Medium)

## 11. Long-Term (Hard)

14. **Full Deribit WebSocket integration** — real-time options chain streaming (Hard)
15. **TradingView chart integration** — professional candlestick charts (Hard)
16. **Multi-timeframe sync** — coordinated views across all charts (Hard)
17. **Options flow terminal** — real-time large trade feed (Hard)
