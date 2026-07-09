# Subagent 11: Bugfix Report — BayesianUpdater + RL Exit

**Date:** 2026-07-09  
**Status:** ✅ Both bugs fixed and verified

---

## Bug 1: BayesianUpdater Time Scaling Error

**File:** `models/bayesian_updater.py`  
**Severity:** High — caused V0 parameter to spike 230%+ on single update

### Root Cause

`update_from_trade()` hardcoded annualization as `rv * 365.25 * 24`, assuming exactly hourly observations (8766 obs/year). Real trading paths are much finer — e.g., 1-minute data has 525,960 obs/year. This caused **60x underestimation** of annualized variance for 1-min data:

```
Old (buggy): rv_annual = rv * 8766        ← wrong for minute data
Fixed:       rv_annual = rv * 525,960     ← correct for minute data
```

The same bug affected jump intensity calculation: `len(log_returns) / (365.25 * 24)`.

### Fix Applied

Added `dt_minutes: float = 60.0` parameter to `update_from_trade()` and `update_from_batch()`:

```python
n_per_year = 365.25 * 24 * 60 / dt_minutes
rv_annual = rv * n_per_year
jump_intensity = n_jumps / (len(log_returns) / n_per_year)
```

Default stays 60 (hourly) for backward compatibility. Callers with finer paths pass appropriate `dt_minutes`.

### Verification

| Metric | Old Code | Fixed Code |
|--------|----------|------------|
| n_per_year for 1-min data | 8,766 (wrong) | 525,960 (correct) |
| Ratio | — | 60.0x |
| V0 delta ratio | — | 60.00x (matches) |

---

## Bug 2: RL Exit Training Missing IV/Sigma Parameter

**File:** `models/rl_exit.py`  
**Severity:** Medium — RL agent trained on option prices from mismatched volatility

### Root Cause

`QLearningExit` had no way to specify the implied volatility used for BS option pricing. Training data was generated externally with potentially different σ than the live market, causing the PnL state space to be misaligned. The RL agent learned exit rules on "wrong" price dynamics.

### Fix Applied (3 changes)

1. **`__init__` now accepts `sigma: float = 0.5`** — stored as `self.sigma`, used for consistent training data generation.

2. **New static method `generate_training_data()`** — generates spot paths + BS option prices using a single `sigma` parameter, ensuring:
   - Spot paths follow GBM with σ
   - Option prices computed by Black-Scholes with same σ
   - Complete consistency between path dynamics and pricing

3. **`save()`/`load()` preserve `sigma`** — serialized in pickle, backward-compatible (defaults to 0.5 for old files).

### Verification

| Test | Result |
|------|--------|
| Sigma stored in constructor | ✅ |
| BS pricing accuracy (σ=0.35, ATM, 7d) | ✅ Exact to 2 dp |
| σ=0.20 vs σ=0.50 price ratio | ✅ 2.50x (higher IV → higher prices) |
| Training with sigma-aligned data | ✅ Completes, reward=0.07 |
| Save/load preserves sigma | ✅ |
| Backward compat (old files) | ✅ Defaults to 0.5 |
