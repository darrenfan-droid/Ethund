"""
Binance 数据管线。

拉取 BTC/ETH 现货、永续合约数据：
- OHLCV K线（现货 + 永续）
- 资金费率历史
- 当前行情快照

均存为 Parquet 按日分区。

Usage:
    python utils/binance_fetcher.py                    # 拉取当前行情快照
    python utils/binance_fetcher.py --ohlcv 1h 30      # 拉取最近30天的1小时K线
    python utils/binance_fetcher.py --funding 90        # 拉取最近90天的资金费率
"""

from __future__ import annotations

import time
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional, List

import ccxt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

SYMBOLS = {
    "BTC": "BTC/USDT",
    "ETH": "ETH/USDT",
}

PERP_SYMBOLS = {
    "BTC": "BTC/USDT:USDT",
    "ETH": "ETH/USDT:USDT",
}


class BinanceFetcher:
    """Binance 数据拉取器。"""

    def __init__(self, data_dir: Path | None = None):
        self.data_dir = data_dir or DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.exchange = ccxt.binance({"enableRateLimit": True})

    # ================================================================
    # 行情快照
    # ================================================================

    def fetch_snapshot(self) -> pd.DataFrame:
        """拉取 BTC/ETH 现货和永续的当前行情。"""
        rows = []
        for name, sym in {**SYMBOLS, **PERP_SYMBOLS}.items():
            try:
                t = self.exchange.fetch_ticker(sym)
                rows.append({
                    "symbol": sym,
                    "asset": name.split("/")[0],
                    "type": "perp" if ":USDT" in sym else "spot",
                    "last": float(t.get("last") or 0),
                    "bid": float(t.get("bid") or 0),
                    "ask": float(t.get("ask") or 0),
                    "high_24h": float(t.get("high") or 0),
                    "low_24h": float(t.get("low") or 0),
                    "volume_24h": float(t.get("baseVolume") or 0),
                    "change_pct": float(t.get("percentage") or 0),
                    "fetch_time": datetime.now(timezone.utc),
                })
                log.info(f"  {sym}: {t.get('last', 'N/A')}")
            except Exception as e:
                log.warning(f"  {sym} 拉取失败: {e}")
        return pd.DataFrame(rows)

    # ================================================================
    # OHLCV K线
    # ================================================================

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1h",
        days_back: int = 30,
        since_ms: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        拉取历史K线。

        Args:
            symbol: 'BTC/USDT' 或 'BTC/USDT:USDT'
            timeframe: 1m/5m/15m/1h/4h/1d
            days_back: 往回拉多少天（如果没传 since_ms）
        """
        if since_ms is None:
            since_ms = int((datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp() * 1000)

        log.info(f"拉取 {symbol} {timeframe} K线, 约{days_back}天...")
        all_candles = []
        current_since = since_ms
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

        while current_since < now_ms:
            try:
                candles = self.exchange.fetch_ohlcv(
                    symbol, timeframe, since=current_since, limit=1000
                )
            except Exception as e:
                log.error(f"  请求失败: {e}, 等待重试...")
                time.sleep(2)
                continue

            if not candles:
                break

            all_candles.extend(candles)
            current_since = candles[-1][0] + 1
            log.info(f"  ... 已拉 {len(all_candles)} 条 ({pd.to_datetime(candles[-1][0], unit='ms')})")
            time.sleep(0.1)  # rate limit

        if not all_candles:
            log.warning(f"  无数据")
            return pd.DataFrame()

        df = pd.DataFrame(all_candles, columns=[
            "timestamp", "open", "high", "low", "close", "volume"
        ])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df["symbol"] = symbol
        df["timeframe"] = timeframe
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

        log.info(f"  完成: {len(df)} 条 ({df['timestamp'].iloc[0]} ~ {df['timestamp'].iloc[-1]})")
        return df

    # ================================================================
    # 资金费率
    # ================================================================

    def fetch_funding_rate_history(
        self,
        symbol: str,
        days_back: int = 30,
    ) -> pd.DataFrame:
        """
        拉取永续合约资金费率历史。

        Args:
            symbol: 'BTC/USDT:USDT'
            days_back: 往回天数
        """
        since_ms = int((datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp() * 1000)
        log.info(f"拉取 {symbol} 资金费率历史, {days_back}天...")

        try:
            rates = self.exchange.fetch_funding_rate_history(
                symbol, since=since_ms, limit=1000
            )
        except Exception as e:
            log.error(f"  失败: {e}")
            return pd.DataFrame()

        if not rates:
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        if "datetime" in df.columns:
            df["datetime"] = pd.to_datetime(df["datetime"])
        df["symbol"] = symbol
        df = df.sort_values("timestamp") if "timestamp" in df.columns else df

        log.info(f"  完成: {len(df)} 条")
        return df

    # ================================================================
    # 保存
    # ================================================================

    def save_parquet(self, df: pd.DataFrame, prefix: str) -> Path:
        """存 Parquet，按日期分区。"""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        partition_dir = self.data_dir / today
        partition_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        fname = f"binance_{prefix}_{ts}.parquet"
        path = partition_dir / fname

        table = pa.Table.from_pandas(df)
        pq.write_table(table, path, compression="zstd")
        log.info(f"已保存: {path}  ({path.stat().st_size / 1024:.1f} KB)")
        return path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Binance 数据拉取")
    parser.add_argument("--snapshot", action="store_true", default=True, help="当前行情快照")
    parser.add_argument("--ohlcv", nargs=2, metavar=("TIMEFRAME", "DAYS"),
                        help="拉取历史K线, 例如: --ohlcv 1h 30")
    parser.add_argument("--funding", type=int, metavar="DAYS",
                        help="拉取资金费率历史, 例如: --funding 90")
    args = parser.parse_args()

    fetcher = BinanceFetcher()

    # 行情快照
    snapshot = fetcher.fetch_snapshot()
    if len(snapshot) > 0:
        fetcher.save_parquet(snapshot, "snapshot")
        print(snapshot[["symbol", "last", "change_pct", "volume_24h"]].to_string(index=False))

    # K线
    if args.ohlcv:
        tf, days = args.ohlcv[0], int(args.ohlcv[1])
        for name, sym in {**SYMBOLS, **PERP_SYMBOLS}.items():
            df = fetcher.fetch_ohlcv(sym, tf, days)
            if len(df) > 0:
                fetcher.save_parquet(df, f"ohlcv_{name}_{tf}")

    # 资金费率
    if args.funding:
        for name, sym in PERP_SYMBOLS.items():
            df = fetcher.fetch_funding_rate_history(sym, args.funding)
            if len(df) > 0:
                fetcher.save_parquet(df, f"funding_{name}")
                # 打印摘要
                if "fundingRate" in df.columns:
                    fr = df["fundingRate"].astype(float)
                    print(f"\n{name} 资金费率 ({len(df)}条):")
                    print(f"  均值: {fr.mean()*100:.4f}%")
                    print(f"  中位数: {fr.median()*100:.4f}%")
                    print(f"  最大: {fr.max()*100:.4f}%")
                    print(f"  最小: {fr.min()*100:.4f}%")
                    print(f"  最新: {fr.iloc[-1]*100:.4f}%")
