"""
定时采集调度器。

Usage:
    python utils/collector.py --interval 300   # 每5分钟一次
    python utils/collector.py --once            # 只跑一次
"""

from __future__ import annotations

import time
import logging
import argparse
from datetime import datetime, timezone

from deribit_fetcher import DeribitFetcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("collector")

SYMBOLS = ["BTC", "ETH"]


def run_once(fetcher: DeribitFetcher):
    for sym in SYMBOLS:
        try:
            fetcher.fetch_and_save(sym)
        except Exception as e:
            log.error(f"{sym} 失败: {e}")


def run_loop(fetcher: DeribitFetcher, interval: int):
    log.info(f"定时采集启动，间隔 {interval} 秒，币种: {SYMBOLS}")
    while True:
        start = time.time()
        run_once(fetcher)
        elapsed = time.time() - start
        sleep_for = max(0, interval - elapsed)
        log.info(f"本轮耗时 {elapsed:.1f}s, 等待 {sleep_for:.0f}s")
        time.sleep(sleep_for)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=0, help="采集间隔(秒), 0=只跑一次")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    fetcher = DeribitFetcher()

    if args.once or args.interval == 0:
        run_once(fetcher)
    else:
        run_loop(fetcher, args.interval)
