"""
数据目录查看工具。

Usage:
    python utils/data_status.py              # 概览
    python utils/data_status.py --latest      # 最新一批数据摘要
"""

from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def overview():
    """显示数据目录结构。"""
    if not DATA_DIR.exists():
        print("data/raw/ 尚无数据")
        return

    dates = sorted(d for d in DATA_DIR.iterdir() if d.is_dir())
    if not dates:
        print("data/raw/ 无日期分区")
        return

    total_files = 0
    total_size = 0
    for d in dates:
        files = sorted(d.glob("*.parquet"))
        size = sum(f.stat().st_size for f in files)
        total_files += len(files)
        total_size += size

        # 分类统计
        types = {}
        for f in files:
            parts = f.stem.split("_")
            cat = parts[0] if parts[0] != "binance" else f"{parts[0]}_{parts[1]}" if len(parts) > 1 else "other"
            types[cat] = types.get(cat, 0) + 1

        type_str = ", ".join(f"{k}({v})" for k, v in sorted(types.items()))
        print(f"  {d.name}  {len(files)}文件 {size/1024:.0f}KB  [{type_str}]")

    print(f"\n总计: {len(dates)} 天, {total_files} 文件, {total_size/1024/1024:.1f} MB")


def latest():
    """显示最新一批数据的摘要。"""
    dates = sorted(d for d in DATA_DIR.iterdir() if d.is_dir())
    if not dates:
        print("无数据")
        return

    latest_dir = dates[-1]
    files = sorted(latest_dir.glob("*.parquet"))
    if not files:
        print(f"{latest_dir.name}: 无文件")
        return

    for f in files:
        df = pd.read_parquet(f)
        name = f.name
        print(f"\n{'='*60}")
        print(f"  {name}  ({len(df)} 行)")
        print(f"{'='*60}")

        # --- 期权数据 ---
        if "option_type" in df.columns:
            for cc in df.get("currency", pd.Series(["?"])).unique():
                sub = df[df.get("currency") == cc] if "currency" in df.columns else df
                calls = sub[sub["option_type"] == "CALL"]
                puts = sub[sub["option_type"] == "PUT"]
                expiries = pd.to_datetime(sub["expiry"]).dropna().unique()
                exp_str = ", ".join(sorted(pd.Timestamp(e).strftime("%Y-%m-%d") for e in expiries[:8]))
                print(f"  {cc}: Call={len(calls)} Put={len(puts)}  到期: {exp_str}" +
                      (f"... (+{len(expiries)-8}个)" if len(expiries) > 8 else ""))
                if "mark_iv" in sub.columns:
                    iv = sub["mark_iv"].dropna()
                    if len(iv) > 0:
                        print(f"  IV范围: {iv.min():.1%} ~ {iv.max():.1%}  (中位 {iv.median():.1%})")

        # --- K线数据 ---
        elif "open" in df.columns and "close" in df.columns:
            sym = df["symbol"].iloc[0] if "symbol" in df.columns else "?"
            tf = df["timeframe"].iloc[0] if "timeframe" in df.columns else "?"
            t0 = df["timestamp"].iloc[0] if "timestamp" in df.columns else "?"
            t1 = df["timestamp"].iloc[-1] if "timestamp" in df.columns else "?"
            high = df["high"].max()
            low = df["low"].min()
            last = df["close"].iloc[-1]
            ret = df["close"].pct_change().dropna()
            rv = ret.std() * (365 * 24) ** 0.5
            print(f"  {sym}  {tf}  |  {t0} → {t1}")
            print(f"  最新: {last:.2f}  |  High: {high:.2f}  Low: {low:.2f}  |  RV(annual): {rv:.1%}")

        # --- 资金费率 ---
        elif "fundingRate" in df.columns:
            sym = df["symbol"].iloc[0] if "symbol" in df.columns else "?"
            fr = df["fundingRate"].astype(float)
            t0 = df["timestamp"].iloc[0] if "timestamp" in df.columns else "?"
            t1 = df["timestamp"].iloc[-1] if "timestamp" in df.columns else "?"
            print(f"  {sym}  |  {t0} → {t1}")
            print(f"  均值: {fr.mean()*100:.4f}%  中位: {fr.median()*100:.4f}%")
            print(f"  范围: [{fr.min()*100:.4f}% , {fr.max()*100:.4f}%]")
            pos_pct = (fr > 0).sum() / len(fr) * 100
            print(f"  正值占比: {pos_pct:.0f}%")

        # --- 快照 ---
        elif "last" in df.columns:
            for _, row in df.iterrows():
                print(f"  {row.get('symbol','?')}: {row.get('last','?')}  (24h: {row.get('change_pct',0):+.2f}%)")

        else:
            print(f"  列: {list(df.columns)[:10]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--latest", action="store_true", help="最新数据摘要")
    args = parser.parse_args()

    if args.latest:
        latest()
    else:
        overview()
