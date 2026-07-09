"""
Deribit 期权数据管线。

通过 ccxt 获取 Deribit 的 BTC/ETH 全期权链数据，
含 Greeks、IV、OI 等，存为 Parquet 按日分区。

Usage:
    python utils/deribit_fetcher.py              # 拉取当前快照
    python utils/deribit_fetcher.py --symbols BTC,ETH  # 指定币种
"""

from __future__ import annotations

import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import ccxt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ---- Config ----
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
BATCH_SIZE = 50   # 每批请求的 symbol 数
RATE_LIMIT = 0.2  # 批次间延迟(秒)，Deribit public endpoint 比较宽容


class DeribitFetcher:
    """Deribit 期权数据拉取器（仅公开数据，无需 API Key）。"""

    def __init__(self, data_dir: Path | None = None):
        self.data_dir = data_dir or DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.exchange = ccxt.deribit({"enableRateLimit": True})

    def fetch_option_chain(self, currency: str = "BTC") -> pd.DataFrame:
        """
        拉取指定币种的全期权链。

        Returns:
            DataFrame, columns:
            symbol, currency, expiry, strike, option_type,
            bid, ask, last, mark,
            bid_iv, ask_iv, mark_iv,
            delta, gamma, theta, vega,
            open_interest, volume, underlying_price
        """
        log.info(f"加载 {currency} 市场列表...")
        self.exchange.load_markets()

        option_symbols = [
            s for s, m in self.exchange.markets.items()
            if m.get("option") and currency in s
        ]
        log.info(f"找到 {len(option_symbols)} 个 {currency} 期权合约")

        rows = []
        total = len(option_symbols)

        for i in range(0, total, BATCH_SIZE):
            batch = option_symbols[i : i + BATCH_SIZE]
            log.info(f"拉取 ticker {i+1}-{min(i+BATCH_SIZE, total)} / {total}...")

            tickers = self.exchange.fetch_tickers(batch)

            for sym in batch:
                t = tickers.get(sym, {})
                if not t:
                    continue

                info = t.get("info", {})
                greeks = info.get("greeks", {}) if isinstance(info, dict) else {}

                m = self.exchange.markets.get(sym, {})
                exp_ts = m.get("expiry")
                expiry_dt = (
                    datetime.fromtimestamp(exp_ts / 1000, tz=timezone.utc)
                    if exp_ts else None
                )

                rows.append({
                    "symbol": sym,
                    "currency": currency,
                    "expiry": expiry_dt,
                    "strike": m.get("strike"),
                    "option_type": m.get("optionType", "").upper(),   # call / put

                    "bid": float_safe(t.get("bid")),
                    "ask": float_safe(t.get("ask")),
                    "last": float_safe(t.get("last")),
                    "mark": float_safe(info.get("mark_price")) if isinstance(info, dict) else None,

                    "bid_iv": float_safe(info.get("bid_iv")) if isinstance(info, dict) else None,
                    "ask_iv": float_safe(info.get("ask_iv")) if isinstance(info, dict) else None,
                    "mark_iv": float_safe(info.get("mark_iv")) if isinstance(info, dict) else None,

                    "delta": float_safe(greeks.get("delta")),
                    "gamma": float_safe(greeks.get("gamma")),
                    "theta": float_safe(greeks.get("theta")),
                    "vega": float_safe(greeks.get("vega")),

                    "open_interest": float_safe(info.get("open_interest")) if isinstance(info, dict) else None,
                    "volume": float_safe(t.get("baseVolume")),
                    "underlying_price": float_safe(greeks.get("underlying_price")),
                    "fetch_time": datetime.now(timezone.utc),
                })

            if i + BATCH_SIZE < total:
                time.sleep(RATE_LIMIT)

        df = pd.DataFrame(rows)
        log.info(f"完成: {len(df)} 条记录")
        return df

    def save(self, df: pd.DataFrame, currency: str) -> Path:
        """存为 Parquet，按日期分区。"""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        partition_dir = self.data_dir / today
        partition_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        fname = f"{currency}_options_{ts}.parquet"
        path = partition_dir / fname

        # 转换时区敏感的列
        df_write = df.copy()
        for col in ["expiry", "fetch_time"]:
            if col in df_write.columns:
                df_write[col] = df_write[col].astype(str)

        table = pa.Table.from_pandas(df_write)
        pq.write_table(table, path, compression="zstd")
        log.info(f"已保存: {path}  ({path.stat().st_size / 1024:.1f} KB)")
        return path

    def fetch_and_save(self, currency: str = "BTC") -> Path:
        """一步：拉取+保存。"""
        df = self.fetch_option_chain(currency)
        return self.save(df, currency)


def float_safe(v) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Deribit 期权链数据拉取")
    parser.add_argument("--symbols", default="BTC,ETH", help="币种，逗号分隔 (default: BTC,ETH)")
    args = parser.parse_args()

    fetcher = DeribitFetcher()
    for sym in args.symbols.split(","):
        sym = sym.strip().upper()
        try:
            fetcher.fetch_and_save(sym)
        except Exception as e:
            log.error(f"{sym} 拉取失败: {e}")
