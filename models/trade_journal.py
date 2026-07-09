"""
Trade Journal System
====================
Records trades, computes statistics, and exports data for Bayesian learning
and dashboard visualization.

Usage:
    journal = TradeJournal()
    record = TradeRecord(...)
    journal.add_trade(record)
    stats = journal.get_statistics()
"""

import json
import os
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Union


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class TradeRecord:
    """Single trade record with full lifecycle data."""
    trade_id: str                     # "TRD-20260708-001"
    opened_at: str                    # ISO timestamp
    closed_at: Optional[str] = None   # ISO timestamp (None if OPEN)
    status: str = "OPEN"              # OPEN / CLOSED / EXPIRED

    # Market context at open
    spot_at_open: float = 0.0
    spot_at_close: float = 0.0
    hours_to_expiry: float = 0.0
    regime: str = ""                  # RANGE / TREND / TURMOIL

    # Positions
    positions: List[Dict[str, Any]] = field(default_factory=list)
    # Each: {contract, type, strike, qty, entry_price, exit_price, cost, pnl, pnl_pct}

    # Summary
    total_cost: float = 0.0
    total_pnl: float = 0.0
    total_pnl_pct: float = 0.0
    max_drawdown_pct: float = 0.0

    # Model predictions at entry
    models: Dict[str, Any] = field(default_factory=dict)
    # e.g. {bates_wr, rough_wr, vg_wr, regime_switching_wr, avg_ev_per_contract}

    # Post-mortem
    post_mortem: Dict[str, Any] = field(default_factory=dict)
    # e.g. {prediction_correct, lessons: [...], rating}

    # Risk checks at entry
    risk_checks: Dict[str, Any] = field(default_factory=dict)
    # e.g. {position_balance_ok, max_single_leg_pct, theta_warning, iv_extreme}

    notes: str = ""

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """Full dict for JSON serialization."""
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TradeRecord":
        """Reconstruct from dict."""
        return cls(**d)

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------
    @property
    def is_winner(self) -> bool:
        return self.total_pnl > 0

    @property
    def duration_hours(self) -> Optional[float]:
        if self.opened_at and self.closed_at:
            try:
                t0 = datetime.fromisoformat(self.opened_at)
                t1 = datetime.fromisoformat(self.closed_at)
                return (t1 - t0).total_seconds() / 3600.0
            except (ValueError, TypeError):
                return None
        return None

    @property
    def avg_contract_pnl_pct(self) -> float:
        """Weighted average PnL% across all positions."""
        if not self.positions:
            return 0.0
        w = sum(abs(p.get('cost', 0)) for p in self.positions)
        if w == 0:
            return 0.0
        return sum(p.get('pnl_pct', 0) * abs(p.get('cost', 0)) for p in self.positions) / w

    def profit_factor_contribution(self) -> float:
        """Gross profit (positive) or loss (negative) for profit factor."""
        return max(0, self.total_pnl)

    def loss_factor_contribution(self) -> float:
        """Absolute loss value for profit factor denominator."""
        return abs(min(0, self.total_pnl))

    def __repr__(self) -> str:
        return (f"TradeRecord({self.trade_id}, {self.status}, "
                f"pnl={self.total_pnl:.2f}, regime={self.regime})")


# ---------------------------------------------------------------------------
# Trade Journal
# ---------------------------------------------------------------------------

class TradeJournal:
    """
    Persistent journal for trade records.

    Stores data as JSON array in a file; supports add, update, query,
    statistics, learning-data export, and dashboard export.
    """

    def __init__(self, journal_path: str = "data/trade_journal.json"):
        self.journal_path = journal_path
        self._trades: Dict[str, TradeRecord] = {}
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if os.path.exists(self.journal_path):
            with open(self.journal_path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            if isinstance(raw, list):
                for d in raw:
                    rec = TradeRecord.from_dict(d)
                    self._trades[rec.trade_id] = rec
            elif isinstance(raw, dict):
                # Old format: map of trade_id -> record
                for tid, d in raw.items():
                    rec = TradeRecord.from_dict(d)
                    self._trades[rec.trade_id] = rec

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.journal_path), exist_ok=True)
        data = [rec.to_dict() for rec in self._trades.values()]
        with open(self.journal_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------
    def add_trade(self, record: TradeRecord) -> str:
        """Record a new trade. Overwrites if trade_id exists. Returns trade_id."""
        self._trades[record.trade_id] = record
        self._save()
        return record.trade_id

    def close_trade(self, trade_id: str, spot_at_close: float,
                    exit_prices: Dict[str, float]) -> Optional[TradeRecord]:
        """
        Close an open trade.

        exit_prices maps contract name -> exit_price.
        Updates P&L for each position and total summary.
        """
        rec = self._trades.get(trade_id)
        if rec is None:
            return None
        if rec.status != "OPEN":
            raise ValueError(f"Trade {trade_id} is not OPEN (status={rec.status})")

        rec.closed_at = datetime.now().astimezone().isoformat()
        rec.spot_at_close = spot_at_close
        rec.status = "CLOSED"

        total_pnl = 0.0
        total_cost = 0.0
        for pos in rec.positions:
            contract = pos['contract']
            exit_price = exit_prices.get(contract, 0.0)
            pos['exit_price'] = exit_price

            qty = pos['qty']
            entry = pos['entry_price']
            cost = qty * entry
            pos['cost'] = round(cost, 4)

            pnl = qty * (exit_price - entry)
            pos['pnl'] = round(pnl, 4)

            pos['pnl_pct'] = round((pnl / cost * 100) if cost > 0 else 0.0, 2)

            total_cost += cost
            total_pnl += pnl

        rec.total_cost = round(total_cost, 4)
        rec.total_pnl = round(total_pnl, 4)
        rec.total_pnl_pct = round((total_pnl / total_cost * 100) if total_cost > 0 else 0.0, 2)

        self._save()
        return rec

    def get_trade(self, trade_id: str) -> Optional[TradeRecord]:
        return self._trades.get(trade_id)

    def get_open_positions(self) -> List[TradeRecord]:
        return [r for r in self._trades.values() if r.status == "OPEN"]

    def get_history(self, limit: int = 50) -> List[TradeRecord]:
        """Return recent trades sorted by opened_at descending."""
        sorted_recs = sorted(
            self._trades.values(),
            key=lambda r: r.opened_at or "",
            reverse=True
        )
        return sorted_recs[:limit]

    def get_all(self) -> List[TradeRecord]:
        return list(self._trades.values())

    def count(self) -> int:
        return len(self._trades)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def get_statistics(self) -> dict:
        """
        Compute comprehensive statistics:
        - Win rate, total P&L, avg P&L
        - By contract type (CALL vs PUT)
        - By regime
        - P&L time series
        - Max drawdown, Sharpe ratio
        """
        closed = [r for r in self._trades.values() if r.status in ("CLOSED", "EXPIRED")]
        all_recs = sorted(self._trades.values(), key=lambda r: r.opened_at or "")

        n_total = len(self._trades)
        n_closed = len(closed)
        n_open = n_total - n_closed

        # Basic
        winners = [r for r in closed if r.total_pnl > 0]
        losers = [r for r in closed if r.total_pnl < 0]
        n_winners = len(winners)
        n_losers = len(losers)
        win_rate = (n_winners / n_closed) if n_closed > 0 else 0.0

        total_pnl_closed = sum(r.total_pnl for r in closed)
        avg_pnl = (total_pnl_closed / n_closed) if n_closed > 0 else 0.0
        avg_pnl_pct = (sum(r.total_pnl_pct for r in closed) / n_closed) if n_closed > 0 else 0.0

        avg_wins = (sum(r.total_pnl for r in winners) / n_winners) if n_winners > 0 else 0.0
        avg_losses = (sum(r.total_pnl for r in losers) / n_losers) if n_losers > 0 else 0.0

        gross_profit = sum(r.profit_factor_contribution() for r in closed)
        gross_loss = sum(r.loss_factor_contribution() for r in closed)
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')

        # By contract type
        call_total, put_total = 0.0, 0.0
        call_count, put_count = 0, 0
        for r in closed:
            for p in r.positions:
                if p['type'] == 'CALL':
                    call_total += p.get('pnl', 0.0)
                    call_count += 1
                else:
                    put_total += p.get('pnl', 0.0)
                    put_count += 1

        # By regime
        by_regime = {}
        for r in closed:
            reg = r.regime or "UNKNOWN"
            if reg not in by_regime:
                by_regime[reg] = {'count': 0, 'total_pnl': 0.0, 'wins': 0}
            by_regime[reg]['count'] += 1
            by_regime[reg]['total_pnl'] += r.total_pnl
            if r.total_pnl > 0:
                by_regime[reg]['wins'] += 1

        for reg, v in by_regime.items():
            v['avg_pnl'] = v['total_pnl'] / v['count'] if v['count'] > 0 else 0.0
            v['win_rate'] = v['wins'] / v['count'] if v['count'] > 0 else 0.0

        # P&L time series
        pnl_ts = [{"date": (r.closed_at or r.opened_at)[:10],
                   "trade_id": r.trade_id, "pnl": r.total_pnl,
                   "cumulative_pnl": 0.0} for r in closed]
        cumulative = 0.0
        for entry in pnl_ts:
            cumulative += entry["pnl"]
            entry["cumulative_pnl"] = round(cumulative, 4)
        equity_curve = [e["cumulative_pnl"] for e in pnl_ts]

        # Max drawdown from equity curve
        max_dd = self._compute_max_drawdown(equity_curve)

        # Sharpe ratio (annualized)
        sharpe = self._compute_sharpe(equity_curve) if len(equity_curve) >= 2 else 0.0

        # Model prediction accuracy
        correct_preds = sum(1 for r in closed
                           if r.post_mortem.get('prediction_correct', False))
        pred_accuracy = correct_preds / n_closed if n_closed > 0 else 0.0

        # Avg post-mortem rating
        ratings = [r.post_mortem.get('rating', 0) for r in closed
                   if r.post_mortem.get('rating') is not None]
        avg_rating = np.mean(ratings) if ratings else 0.0

        return {
            "overview": {
                "total_trades": n_total,
                "open_positions": n_open,
                "closed_trades": n_closed,
                "winners": n_winners,
                "losers": n_losers,
                "win_rate": round(win_rate, 4),
                "total_pnl": round(total_pnl_closed, 4),
                "avg_pnl": round(avg_pnl, 4),
                "avg_pnl_pct": round(avg_pnl_pct, 2),
                "avg_win": round(avg_wins, 4),
                "avg_loss": round(avg_losses, 4),
                "profit_factor": round(profit_factor, 4),
                "max_drawdown": round(max_dd, 4),
                "sharpe_ratio": round(sharpe, 4),
                "prediction_accuracy": round(pred_accuracy, 4),
                "avg_post_mortem_rating": round(avg_rating, 2),
            },
            "by_contract_type": {
                "CALL": {"count": call_count, "total_pnl": round(call_total, 4)},
                "PUT": {"count": put_count, "total_pnl": round(put_total, 4)},
            },
            "by_regime": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                              for kk, vv in v.items()}
                          for k, v in by_regime.items()},
            "equity_curve": pnl_ts[-30:],  # last 30 points
        }

    @staticmethod
    def _compute_max_drawdown(equity: List[float]) -> float:
        if not equity:
            return 0.0
        peak = equity[0]
        max_dd = 0.0
        for val in equity:
            peak = max(peak, val)
            dd = (val - peak) if peak != 0 else 0.0
            max_dd = min(max_dd, dd)
        return max_dd

    @staticmethod
    def _compute_sharpe(equity: List[float], risk_free: float = 0.0) -> float:
        if len(equity) < 2:
            return 0.0
        diffs = np.diff(equity)
        mean_ret = np.mean(diffs)
        std_ret = np.std(diffs, ddof=1)
        if std_ret == 0:
            return 0.0
        # Simple per-trade Sharpe (not annualized without trade frequency)
        return (mean_ret - risk_free) / std_ret

    # ------------------------------------------------------------------
    # Learning Data for Bayesian Updater
    # ------------------------------------------------------------------
    def get_learning_data(self) -> dict:
        """
        Extract structured data for the Bayesian model updater.

        Returns:
            dict with:
              - trades: list of {regime, model_wrs, was_winner, was_correct_prediction,
                          avg_ev, rating, lessons, risk_violations}
              - summary: aggregated calibration data
        """
        closed = [r for r in self._trades.values() if r.status in ("CLOSED", "EXPIRED")]

        trade_data = []
        for r in closed:
            entry = {
                "trade_id": r.trade_id,
                "regime": r.regime,
                "model_win_rates": r.models,
                "was_winner": r.total_pnl > 0,
                "total_pnl": r.total_pnl,
                "total_pnl_pct": r.total_pnl_pct,
                "prediction_correct": r.post_mortem.get('prediction_correct'),
                "rating": r.post_mortem.get('rating'),
                "lessons": r.post_mortem.get('lessons', []),
                "risk_violations": [
                    k for k, v in r.risk_checks.items()
                    if isinstance(v, bool) and not v
                ],
                "notes": r.notes,
            }
            trade_data.append(entry)

        # Aggregate calibration: per-model observed vs predicted win rate
        calibration = {}
        for model_name in ["bates_wr", "rough_wr", "vg_wr", "regime_switching_wr"]:
            predicted = []
            observed = []
            for r in closed:
                wr = r.models.get(model_name)
                if wr is not None:
                    predicted.append(wr)
                    observed.append(1.0 if r.total_pnl > 0 else 0.0)
            if predicted:
                calibration[model_name] = {
                    "n_samples": len(predicted),
                    "mean_predicted_wr": round(np.mean(predicted), 4),
                    "mean_observed_wr": round(np.mean(observed), 4),
                    "calibration_error": round(np.mean(observed) - np.mean(predicted), 4),
                }

        return {
            "n_trades": len(closed),
            "trades": trade_data,
            "calibration": calibration,
        }

    # ------------------------------------------------------------------
    # Dashboard Export
    # ------------------------------------------------------------------
    def export_for_dashboard(self) -> dict:
        """
        Export data formatted for a frontend dashboard.

        Includes:
          - Trade list with key fields
          - P&L chart data
          - Regime distribution
          - Risk violation summary
          - Performance metrics
        """
        stats = self.get_statistics()
        closed = [r for r in self._trades.values() if r.status in ("CLOSED", "EXPIRED")]

        # Simplified trade list
        trade_list = []
        for r in sorted(closed, key=lambda x: x.opened_at or "", reverse=True):
            trade_list.append({
                "id": r.trade_id,
                "opened": r.opened_at,
                "closed": r.closed_at,
                "regime": r.regime,
                "pnl": r.total_pnl,
                "pnl_pct": r.total_pnl_pct,
                "status": r.status,
                "rating": r.post_mortem.get('rating'),
                "n_positions": len(r.positions),
                "notes": r.notes[:100] if r.notes else "",
            })

        # P&L over time
        pnl_chart = []
        cum = 0.0
        for r in sorted(closed, key=lambda x: x.closed_at or x.opened_at or ""):
            cum += r.total_pnl
            pnl_chart.append({
                "date": (r.closed_at or r.opened_at)[:10],
                "trade_pnl": round(r.total_pnl, 4),
                "cumulative_pnl": round(cum, 4),
            })

        # Regime pie
        regime_counts = {}
        for r in closed:
            reg = r.regime or "UNKNOWN"
            regime_counts[reg] = regime_counts.get(reg, 0) + 1
        regime_pie = [{"regime": k, "count": v} for k, v in regime_counts.items()]

        # Risk violation summary
        risk_summary = {}
        for r in closed:
            for k, v in r.risk_checks.items():
                if k not in risk_summary:
                    risk_summary[k] = {"total": 0, "failed": 0}
                if isinstance(v, bool):
                    risk_summary[k]["total"] += 1
                    if not v:
                        risk_summary[k]["failed"] += 1
                elif isinstance(v, (int, float)):
                    risk_summary[k]["total"] += 1
                    risk_summary[k]["failed"] += 1 if v > 0 else 0

        # Lesson frequency
        lesson_freq = {}
        for r in closed:
            for lesson in r.post_mortem.get('lessons', []):
                lesson_freq[lesson] = lesson_freq.get(lesson, 0) + 1

        return {
            "last_updated": datetime.now().astimezone().isoformat(),
            "overview": stats["overview"],
            "trades": trade_list,
            "pnl_chart": pnl_chart,
            "regime_distribution": regime_pie,
            "risk_violations": risk_summary,
            "lesson_frequency": lesson_freq,
            "by_contract_type": stats["by_contract_type"],
            "by_regime": stats["by_regime"],
        }


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

def generate_trade_id(prefix: str = "TRD") -> str:
    """Generate a unique trade ID with timestamp."""
    now = datetime.now()
    date_str = now.strftime("%Y%m%d")
    # Simple counter from existing journal
    journal = TradeJournal()
    count = journal.count() + 1
    return f"{prefix}-{date_str}-{count:03d}"


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Initialize
    journal = TradeJournal()

    # Create the first trade record
    record = TradeRecord(
        trade_id="TRD-20260708-001",
        opened_at="2026-07-08T23:27:00+08:00",
        closed_at="2026-07-09T16:00:00+08:00",
        status="CLOSED",
        spot_at_open=1706.0,
        spot_at_close=1741.0,  # ETH反弹了
        hours_to_expiry=10.5,
        regime="TURMOIL",
        positions=[
            {'contract': 'ETH-260709-1700-P', 'type': 'PUT', 'strike': 1700,
             'qty': 0.20, 'entry_price': 9.80, 'exit_price': 0.0,
             'cost': 1.96, 'pnl': -1.96, 'pnl_pct': -100.0},
            {'contract': 'ETH-260709-1750-C', 'type': 'CALL', 'strike': 1750,
             'qty': 0.69, 'entry_price': 9.80, 'exit_price': 0.0,
             'cost': 6.76, 'pnl': -6.76, 'pnl_pct': -100.0},
            {'contract': 'ETH-260709-1775-C', 'type': 'CALL', 'strike': 1775,
             'qty': 0.70, 'entry_price': 2.00, 'exit_price': 0.0,
             'cost': 1.40, 'pnl': -1.40, 'pnl_pct': -100.0},
        ],
        total_cost=10.12,
        total_pnl=-10.12,
        total_pnl_pct=-100.0,
        max_drawdown_pct=-100.0,
        models={'bates_wr': 0.322, 'rough_wr': 0.339, 'vg_wr': 0.316,
                'regime_switching_wr': 0.061, 'avg_ev_per_contract': -1.77},
        post_mortem={'prediction_correct': True,
                     'rating': 1.8,
                     'lessons': ['仓位结构失衡(单腿67%)', 'BE价格太远(需+3.1%)',
                                '未执行减仓建议', '模型预警被忽略']},
        risk_checks={'position_balance_ok': False, 'max_single_leg_pct': 66.8,
                     'theta_warning': True, 'iv_extreme': True},
        notes="第一次实战：超卖反弹逻辑正确但仓位结构错误。模型说别买(6.1%)，还是买了。下次听模型的。"
    )

    journal.add_trade(record)

    # Verify
    print("=" * 60)
    print("TRADE JOURNAL SYSTEM - VERIFICATION")
    print("=" * 60)

    print("\n--- Trade Record ---")
    r = journal.get_trade("TRD-20260708-001")
    print(f"  ID: {r.trade_id}")
    print(f"  Status: {r.status}")
    print(f"  Duration: {r.duration_hours:.1f}h")
    print(f"  Is Winner: {r.is_winner}")
    print(f"  Positions: {len(r.positions)}")

    print("\n--- Open Positions ---")
    print(f"  Count: {len(journal.get_open_positions())}")

    print("\n--- History ---")
    hist = journal.get_history()
    print(f"  Total trades: {len(hist)}")

    print("\n--- Statistics ---")
    stats = journal.get_statistics()
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    print("\n--- Learning Data ---")
    learning = journal.get_learning_data()
    print(json.dumps(learning, ensure_ascii=False, indent=2))

    print("\n--- Dashboard Export ---")
    dashboard = journal.export_for_dashboard()
    print(json.dumps(dashboard, ensure_ascii=False, indent=2))

    print("\n" + "=" * 60)
    print("VERIFICATION COMPLETE")
    print("=" * 60)
