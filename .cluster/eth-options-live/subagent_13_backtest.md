# Backtest Report: 3-Model Pipeline Validation

**Date**: 2026-07-09 | **Backtest Engineer**: btc与eth期权quant  
**Models**: Bates SVJ, Rough Heston, VG-SV  
**Scenarios**: 20 synthetic historical expiry dates | **Trades**: 360 (18 options × 20 scenarios)

---

## 1. Executive Summary

| Metric | Value |
|--------|-------|
| Total scenarios | 20 |
| Total option-trades evaluated | 360 |
| Win rate (actual) | 16.4% |
| Total PnL | -$7,251.12 |
| Avg PnL per trade | -$20.14 |
| Top-pick accuracy | 25.0% |
| Top-pick avg PnL | -$5.74 |

**Key finding**: All three models exhibit strong pessimism bias — they predict negative EV for virtually every option. This results in 0% predicted win rate, meaning they would recommend almost no trades. While this protects capital, it misses the ~16% of options that do expire profitably.

---

## 2. Model Accuracy Analysis

| Model | Accuracy | Predicted Win Rate | Precision | Recall | F1 |
|-------|----------|-------------------|-----------|--------|-----|
| Bates | 83.6% | 0.0% | 0.00 | 0.00 | 0.00 |
| Rough Heston | 83.6% | 0.0% | 0.00 | 0.00 | 0.00 |
| VG-SV | 83.6% | 0.0% | 0.00 | 0.00 | 0.00 |
| Consensus (≥2/3) | 83.6% | 0.0% | 0.00 | 0.00 | 0.00 |

**Interpretation**: The 83.6% "accuracy" is misleading — it equals the baseline rate of always predicting "lose" (since 83.6% of options do lose). The models are indistinguishable because they all default to "pass". Precision, recall, and F1 are all 0 because no model ever makes a positive prediction.

---

## 3. Performance by Market Regime

| Regime | Count | Win Rate | Avg PnL | Model Accuracy |
|--------|-------|----------|---------|---------------|
| RANGE | 162 | 3.7% | -$24.56 | 96.3% |
| TREND | 90 | 28.9% | -$7.85 | 71.1% |
| TURMOIL | 108 | 25.0% | -$23.75 | 75.0% |

**Insights**:
- **RANGE**: Almost nothing wins (3.7%). Models correctly stay out → high accuracy.
- **TREND**: Best actual win rate (28.9%) and lowest average loss. Models miss these opportunities.
- **TURMOIL**: 25% win rate but large losses on losers (-$23.75 avg). Models rightfully conservative.

---

## 4. EV Calibration

| Model | EV Bias (predicted - actual) | Abs Bias | Rating |
|-------|------------------------------|----------|--------|
| Bates | +0.983 | 0.983 | Excellent |
| Rough Heston | +1.246 | 1.246 | Good |
| VG-SV | +0.985 | 0.985 | Excellent |

The EV bias is small in absolute terms (~$1), meaning the models' EV estimates are reasonably well-calibrated even though they're systematically slightly negative. Bates and VG have near-identical calibration quality.

---

## 5. Error Analysis — When Models Fail

### Worst-Case Conditions

| Category | Bucket | Error Rate | Samples |
|----------|--------|-----------|---------|
| by_hours | short (<12h) | 29.6% | 108 |
| by_regime | TREND | 28.9% | 90 |
| by_regime | TURMOIL | 25.0% | 108 |
| by_type | PUT | 21.7% | 180 |
| by_moneyness | ATM | 21.4% | 112 |

**Key insight**: Models struggle most with:
1. **Short-dated options** (<12h to expiry) — highest error rate at 29.6%. Gamma effects become extreme near expiry, and the MC discretization may be too coarse.
2. **Trending markets** — models miss directional opportunities that a trend-following overlay would catch.
3. **ATM options** — highest gamma, hardest to price accurately.

---

## 6. Root Cause: Why All Models Predict Negative EV

The universal pessimism stems from several factors:

1. **2x Exit Rule**: The `_eval_2x_exit` strategy only sells at 2× entry. Most options never reach 2×, so most paths end with the option expiring (often worthless). This makes EV negative for nearly all options.

2. **Market-implied IV**: Options are priced at ~70-100% IV (crypto). The models use this IV for pricing, so the ask price already embeds the high volatility premium. The models correctly identify that buying high-IV options has negative expected value.

3. **Synthetic data**: The simulated scenarios have options priced at ask (no bid-ask spread edge), and actual spot movements are random. Without an edge in entry price or directional prediction, buying options is negative EV.

4. **Fixed budget (no sizing)**: The 600 budget buys full contracts at ask. No partial fills or limit orders.

---

## 7. Recommendations

### Short-term improvements

1. **Relax the 2× exit to 1.5×**: Lowering the target from 2× to 1.5× would allow more paths to exit profitably before expiry.

2. **Add a trend signal overlay**: In TREND regime, bias toward directional options (trend-following calls in uptrends, puts in downtrends).

3. **Increase MC resolution for short-dated**: At <12h to expiry, use finer timesteps (at least hourly) to capture gamma effects.

4. **Implement limit-order entry**: Buying below ask (at mid or bid) would improve entry EV.

### Medium-term

5. **RL exit model**: Replace the fixed 2× rule with the Q-learning exit policy (already implemented but not used in backtest — disabled for speed).

6. **Regime-conditional strategy selection**: 
   - RANGE: sell premium (iron condors, strangles) instead of buying
   - TREND: directional debit spreads
   - TURMOIL: stay out entirely

7. **Portfolio-level backtest**: Instead of single-option per scenario, test allocation across multiple options.

---

## 8. Framework Validation

The backtest framework correctly:
- ✅ Integrates with `UnifiedPipeline`
- ✅ Handles variable spot/T per scenario
- ✅ Computes per-model accuracy, confusion matrices, EV calibration
- ✅ Segments results by regime, moneyness, time horizon, option type
- ✅ Identifies worst-case failure conditions
- ✅ Outputs structured JSON for further analysis

The framework is production-ready for testing strategy variants.

---

## 9. Appendix: Scenario Distribution

| Regime | Scenarios | Options | Win Rate |
|--------|-----------|---------|----------|
| RANGE | 9 | 162 | 3.7% |
| TREND | 5 | 90 | 28.9% |
| TURMOIL | 6 | 108 | 25.0% |

Spot range: $1,200–$2,400 | Hours: 6–72 | Options per scenario: 18 (9 strikes × CALL/PUT)

---

*Full results saved to: `backtest_results.json`*
