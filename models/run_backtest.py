#!/usr/bin/env python3
"""Run backtest with reduced MC paths for speed."""
import sys, os, warnings, time
warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/darrenfan/Desktop/期权')

from collections import defaultdict
from models.backtest_framework import BacktestEngine, generate_historical_scenarios, TradeResult
from models.unified_pipeline import UnifiedPipeline

print("=" * 70)
print("  OPTIONS BACKTEST — 3-Model Pipeline Validation")
print("=" * 70)

# Generate scenarios
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
print(f"\nGenerating {n} scenarios...")
scenarios = generate_historical_scenarios(n)
regime_counts = defaultdict(int)
for sc in scenarios:
    regime_counts[sc['regime']] += 1
print(f"Scenarios: {dict(regime_counts)}")

# Initialize engine
engine = BacktestEngine(budget=600.0)

# Run with reduced MC paths directly
t0 = time.time()
results_list = []
total = len(scenarios)

for idx, scenario in enumerate(scenarios):
    elapsed = time.time() - t0
    eta = (elapsed / max(idx, 1)) * (total - idx) if idx > 0 else 0
    print(f"[{idx+1}/{total}] {scenario['date']} spot={scenario['spot']} "
          f"regime={scenario['regime']} h={scenario['hours']} "
          f"(elapsed {elapsed:.0f}s, ETA {eta:.0f}s)...", flush=True)
    
    try:
        pipeline = UnifiedPipeline(
            spot=scenario['spot'],
            hours_to_expiry=scenario['hours'],
            budget=engine.budget,
            seed=42 + idx
        )
    except Exception as e:
        print(f"  SKIP: pipeline init failed: {e}")
        continue
    
    try:
        analysis = pipeline.analyze(
            scenario['options'],
            n_bates=500,     # reduced for speed
            n_rough=250,
            n_vg=250,
            use_rl=False,
            use_signature=False,
        )
    except Exception as e:
        print(f"  SKIP: pipeline analyze failed: {e}")
        continue
    
    actual_spot = scenario['actual_spot_at_expiry']
    
    for opt_result in analysis['results']:
        opt_type = opt_result['type']
        strike = opt_result['strike']
        ask = opt_result['ask']
        
        actual_payoff = max(strike - actual_spot, 0) if opt_type == 'PUT' else max(actual_spot - strike, 0)
        actual_pnl = actual_payoff - ask
        actual_win = actual_payoff > ask
        
        bates_pred = opt_result['bates_ev'] > 0
        rough_pred = opt_result['rough_ev'] > 0
        vg_pred = opt_result['vg_ev'] > 0
        consensus_pred = (int(bates_pred) + int(rough_pred) + int(vg_pred)) >= 2
        
        results_list.append(TradeResult(
            date=scenario['date'], regime=scenario['regime'],
            spot=scenario['spot'], hours=scenario['hours'],
            option_name=opt_result['name'], opt_type=opt_type,
            strike=strike, ask=ask, actual_spot_expiry=actual_spot,
            bates_pred_win=bates_pred, rough_pred_win=rough_pred,
            vg_pred_win=vg_pred,
            bates_ev=opt_result['bates_ev'], rough_ev=opt_result['rough_ev'],
            vg_ev=opt_result['vg_ev'], avg_ev=opt_result['avg_ev'],
            actual_payoff=actual_payoff, actual_pnl=actual_pnl, actual_win=actual_win,
            bates_correct=bates_pred == actual_win,
            rough_correct=rough_pred == actual_win,
            vg_correct=vg_pred == actual_win,
            consensus_correct=consensus_pred == actual_win,
        ))

engine.results = results_list
results = engine._build_report()
total_time = time.time() - t0

# Print report
engine.print_report(results)

# Model comparison
print("\n--- Model Comparison ---")
comp = engine.compare_models(results)
for k, v in comp.items():
    if k == 'model_ranking':
        print(f"  Ranking: {v}")
    elif k == 'overall_best_model':
        print(f"  Best model: {v}")
    elif k == 'ev_calibration':
        print(f"  EV Calibration:")
        for m, c in v.items():
            print(f"    {m}: bias={c['bias']} abs={c['abs_bias']} rating={c['rating']}")

# Error analysis
print("\n--- Error Analysis ---")
err = engine.analyze_errors(results)
worst = err.get('worst_conditions', [])
for wc in worst[:5]:
    print(f"  {wc['category']}/{wc['bucket']}: {wc['error_rate']:.1%} ({wc['count']} samples)")

# Save
os.makedirs('/Users/darrenfan/Desktop/期权/.cluster/eth-options-live', exist_ok=True)
engine.to_json(results, '/Users/darrenfan/Desktop/期权/.cluster/eth-options-live/backtest_results.json')

print(f"\nTotal time: {total_time:.0f}s")
print("Done.")
