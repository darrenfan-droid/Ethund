"""
多所期权数据管线。

主力: Bybit — 500 BTC/488 ETH期权, 提供完整 IV + Greeks + OI
备选: Gate  — 618 BTC/578 ETH期权, 同样提供 IV + Greeks

Usage:
    python utils/options_fetcher.py                          # 拉取 Bybit BTC+ETH
    python utils/options_fetcher.py --exchange gate           # 拉取 Gate
    python utils/options_fetcher.py --exchange all --symbols BTC  # 全所BTC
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

# ---- 各交易所的字段映射 ----
# 目标统一格式 → 源字段路径
FIELD_MAP = {
    "bybit": {
        "bid_iv":     lambda info: float_safe(info.get("bid1Iv")),
        "ask_iv":     lambda info: float_safe(info.get("ask1Iv")),
        "mark_iv":    lambda info: float_safe(info.get("markIv")),
        "mark_price": lambda info: float_safe(info.get("markPrice")),
        "delta":      lambda info: float_safe(info.get("delta")),
        "gamma":      lambda info: float_safe(info.get("gamma")),
        "theta":      lambda info: float_safe(info.get("theta")),
        "vega":       lambda info: float_safe(info.get("vega")),
        "open_interest": lambda info: float_safe(info.get("openInterest")),
        "volume_24h": lambda info: float_safe(info.get("volume24h")),
    },
    "gate": {
        "bid_iv":     lambda info: float_safe(info.get("bid_iv")),
        "ask_iv":     lambda info: float_safe(info.get("ask_iv")),
        "mark_iv":    lambda info: float_safe(info.get("mark_iv")),
        "mark_price": lambda info: float_safe(info.get("mark_price")),
        "delta":      lambda info: float_safe(info.get("delta")),
        "gamma":      lambda info: float_safe(info.get("gamma")),
        "theta":      lambda info: float_safe(info.get("theta")),
        "vega":       lambda info: float_safe(info.get("vega")),
        "open_interest": lambda info: float_safe(info.get("open_interest")),
        "volume_24h": lambda info: float_safe(info.get("volume_24h")),
    },
}


def float_safe(v) -> Optional[float]:
    if v is None or v == "" or v == "0" or v == 0:
        return None
    try:
        f = float(v)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


class OptionsFetcher:
    """多所期权数据拉取器。"""

    def __init__(self, exchange_id: str = "bybit", data_dir: Path | None = None):
        self.exchange_id = exchange_id
        self.data_dir = data_dir or DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.field_map = FIELD_MAP.get(exchange_id, {})

        ex_class = getattr(ccxt, exchange_id)
        self.exchange = ex_class({"enableRateLimit": True})

    def fetch_option_chain(self, currency: str = "BTC") -> pd.DataFrame:
        """
        拉取全期权链（统一格式）。

        Returns:
            DataFrame: symbol, currency, expiry, strike, option_type,
                       bid, ask, last, mark_price,
                       bid_iv, ask_iv, mark_iv,
                       delta, gamma, theta, vega,
                       open_interest, volume_24h,
                       exchange, fetch_time
        """
        log.info(f"[{self.exchange_id}] 加载 {currency} 市场...")
        self.exchange.load_markets()

        # 筛选期权
        option_symbols = [
            s for s, m in self.exchange.markets.items()
            if m.get("option") and currency in s
        ]
        log.info(f"[{self.exchange_id}] 找到 {len(option_symbols)} 个 {currency} 期权")

        # 按到期日+类型过滤掉过期合约
        now_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
        valid_symbols = [
            s for s in option_symbols
            if self.exchange.markets[s].get("expiry", 0) and self.exchange.markets[s]["expiry"] > now_ts
        ]
        log.info(f"[{self.exchange_id}] 有效合约: {len(valid_symbols)} (过滤掉 {len(option_symbols)-len(valid_symbols)} 个过期)")

        rows = []
        batch = 50
        total = len(valid_symbols)

        for i in range(0, total, batch):
            syms = valid_symbols[i : i + batch]
            if i % 200 == 0:
                log.info(f"  拉取 {i+1}-{min(i+batch, total)} / {total}...")

            try:
                tickers = self.exchange.fetch_tickers(syms)
            except Exception as e:
                log.warning(f"  batch 失败: {e}")
                time.sleep(1)
                continue

            for sym in syms:
                t = tickers.get(sym, {})
                m = self.exchange.markets.get(sym, {})
                info = t.get("info", {}) if isinstance(t.get("info"), dict) else {}

                exp_ts = m.get("expiry")
                expiry_dt = (
                    datetime.fromtimestamp(exp_ts / 1000, tz=timezone.utc) if exp_ts else None
                )

                # 提取统一字段
                row = {
                    "symbol": sym,
                    "currency": currency,
                    "exchange": self.exchange_id,
                    "expiry": expiry_dt,
                    "strike": m.get("strike"),
                    "option_type": str(m.get("optionType", "")).upper(),
                    "bid": float_safe(t.get("bid")),
                    "ask": float_safe(t.get("ask")),
                    "last": float_safe(t.get("last")),
                    "fetch_time": datetime.now(timezone.utc),
                }

                # 交易所特有字段
                for target_field, extractor in self.field_map.items():
                    row[target_field] = extractor(info)

                # 跳过完全没报价的
                has_price = row["bid"] or row["ask"] or row["last"] or row["mark_price"]
                if not has_price:
                    continue

                rows.append(row)

            time.sleep(0.15)

        df = pd.DataFrame(rows)
        log.info(f"[{self.exchange_id}] 完成: {len(df)} 条有效记录")

        # 统计
        if len(df) > 0:
            recent = df[df["expiry"] <= datetime.now(timezone.utc) + pd.Timedelta(days=30)]
            far = df[df["expiry"] > datetime.now(timezone.utc) + pd.Timedelta(days=30)]
            atm = df[(df["mark_iv"].notna()) & (df["mark_iv"] > 0)]
            log.info(f"  近月(≤30d): {len(recent)}  远月: {len(far)}  有IV: {len(atm)}")

        return df

    def save(self, df: pd.DataFrame, currency: str) -> Path:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        partition = self.data_dir / today
        partition.mkdir(parents=True, exist_ok=True)

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        fname = f"{self.exchange_id}_{currency}_options_{ts}.parquet"
        path = partition / fname

        df_write = df.copy()
        for col in ["expiry", "fetch_time"]:
            if col in df_write.columns:
                df_write[col] = df_write[col].astype(str)

        table = pa.Table.from_pandas(df_write)
        pq.write_table(table, path, compression="zstd")
        log.info(f"已保存: {path}  ({path.stat().st_size / 1024:.1f} KB)")
        return path

    def fetch_and_save(self, currency: str = "BTC") -> Path:
        df = self.fetch_option_chain(currency)
        if len(df) == 0:
            raise RuntimeError(f"{currency} 无数据")
        return self.save(df, currency)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="多所期权数据拉取")
    parser.add_argument("--exchange", default="bybit", choices=["bybit", "gate", "all"],
                        help="交易所 (default: bybit)")
    parser.add_argument("--symbols", default="BTC,ETH", help="币种，逗号分隔")
    args = parser.parse_args()

    exchanges = ["bybit", "gate"] if args.exchange == "all" else [args.exchange]

    for ex_id in exchanges:
        fetcher = OptionsFetcher(exchange_id=ex_id)
        for sym in args.symbols.split(","):
            sym = sym.strip().upper()
            try:
                fetcher.fetch_and_save(sym)
            except Exception as e:
                log.error(f"[{ex_id}] {sym} 失败: {e}")
