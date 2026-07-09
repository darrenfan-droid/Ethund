#!/usr/bin/env python3
"""
自动采集 Bybit ETH 期权链 + Binance ETH 现货数据。

定时采集管线：
  1. 从 Bybit 拉取当前所有 ETH 期权（复用 options_fetcher.py）
  2. 从 Binance 拉取 ETH 现货价格（复用 binance_fetcher.py）
  3. 保存快照：data/options_snapshots/eth_options_{YYYYMMDD_HHMM}.json
  4. 覆盖更新：data/latest_options.json
  5. 记录日志：data/collect_log.txt

Usage:
    ./venv/bin/python3 utils/auto_collect.py              # 采集当前快照
    ./venv/bin/python3 utils/auto_collect.py --mock       # 生成模拟数据（网络不可用时）
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any

# ---- 路径设置 ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "options_snapshots"
LATEST_FILE = PROJECT_ROOT / "data" / "latest_options.json"
LOG_FILE = PROJECT_ROOT / "data" / "collect_log.txt"

# ---- 日志配置 ----
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"

# 文件日志
file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
file_handler.setLevel(logging.DEBUG)

# 控制台日志
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter(LOG_FORMAT))
console_handler.setLevel(logging.INFO)

log = logging.getLogger("auto_collect")
log.setLevel(logging.DEBUG)
log.handlers.clear()
log.addHandler(file_handler)
log.addHandler(console_handler)

# ---- 常量 ----
MIN_OPTION_COUNT = 10  # 异常阈值
RETRY_COUNT = 1
RETRY_DELAY = 5  # 秒


def ensure_dirs():
    """确保数据目录存在。"""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FILE.parent.mkdir(parents=True, exist_ok=True)


def fetch_eth_options() -> Optional[Dict[str, Any]]:
    """
    拉取 ETH 期权链。

    复用 utils/options_fetcher.py 的 OptionsFetcher。
    """
    # 把 utils 加入 path（避免导入问题）
    utils_dir = str(PROJECT_ROOT / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)

    from options_fetcher import OptionsFetcher

    fetcher = OptionsFetcher(exchange_id="bybit")
    df = fetcher.fetch_option_chain(currency="ETH")

    if len(df) == 0:
        return None

    # 转 dict
    options_list = df.to_dict(orient="records")

    # 处理时间类型
    for opt in options_list:
        for k, v in opt.items():
            if isinstance(v, (datetime,)):
                opt[k] = v.isoformat()
            elif isinstance(v, float) and (v != v):  # NaN
                opt[k] = None

    # 解析合约信息
    expiries = set()
    strikes = set()
    total_oi = 0.0
    call_count, put_count = 0, 0

    for opt in options_list:
        if opt.get("expiry"):
            expiries.add(opt["expiry"][:10])  # 日期部分
        if opt.get("strike") is not None:
            strikes.add(float(opt["strike"]))
        if opt.get("open_interest"):
            total_oi += float(opt["open_interest"])
        if opt.get("option_type") == "CALL":
            call_count += 1
        elif opt.get("option_type") == "PUT":
            put_count += 1

    result = {
        "collection_time": datetime.now(timezone.utc).isoformat(),
        "exchange": "bybit",
        "currency": "ETH",
        "option_count": len(options_list),
        "call_count": call_count,
        "put_count": put_count,
        "unique_expiries": len(expiries),
        "unique_strikes": len(strikes),
        "total_open_interest": round(total_oi, 2),
        "status": "ok",
        "options": options_list,
    }

    # 异常检测
    if len(options_list) < MIN_OPTION_COUNT:
        result["status"] = "anomaly"
        result["anomaly_reason"] = f"期权数量 {len(options_list)} < 阈值 {MIN_OPTION_COUNT}"

    return result


def fetch_eth_spot() -> Optional[Dict[str, Any]]:
    """拉取 ETH 现货价格。"""
    utils_dir = str(PROJECT_ROOT / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)

    from binance_fetcher import BinanceFetcher

    fetcher = BinanceFetcher()
    df = fetcher.fetch_snapshot()

    if len(df) == 0:
        return None

    spot = df[df["symbol"] == "ETH/USDT"]
    if len(spot) == 0:
        return None

    row = spot.iloc[0].to_dict()
    for k, v in row.items():
        if isinstance(v, (datetime,)):
            row[k] = v.isoformat()
        elif isinstance(v, float) and (v != v):
            row[k] = None

    return {
        "fetch_time": datetime.now(timezone.utc).isoformat(),
        "exchange": "binance",
        **row,
    }


def fetch_with_retry(fetch_fn, name: str) -> Optional[Dict[str, Any]]:
    """带重试的拉取。"""
    for attempt in range(RETRY_COUNT + 1):
        try:
            log.info(f"[{name}] 拉取中 (attempt {attempt + 1}/{RETRY_COUNT + 1})...")
            data = fetch_fn()
            if data is None:
                log.warning(f"[{name}] 返回空数据")
                if attempt < RETRY_COUNT:
                    log.info(f"[{name}] {RETRY_DELAY}s 后重试...")
                    time.sleep(RETRY_DELAY)
                continue
            log.info(f"[{name}] 成功")
            return data
        except Exception as e:
            log.error(f"[{name}] 拉取失败 (attempt {attempt + 1}): {e}")
            if attempt < RETRY_COUNT:
                log.info(f"[{name}] {RETRY_DELAY}s 后重试...")
                time.sleep(RETRY_DELAY)

    return None


def generate_mock_data() -> Dict[str, Any]:
    """生成模拟数据（网络不可用时的占位）。"""
    log.warning("生成模拟数据作为占位")
    now = datetime.now(timezone.utc)
    mock_options = []
    base_price = 2200.0
    expiries = [
        (now.replace(hour=8, minute=0, second=0, microsecond=0)).isoformat(),  # 当天
        (now.replace(hour=8, minute=0, second=0, microsecond=0) + __import__("datetime").timedelta(days=1)).isoformat(),
    ]

    for exp in expiries:
        for pct in [0.85, 0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10, 1.15]:
            strike = round(base_price * pct, 1)
            mock_options.append({
                "symbol": f"ETH-{exp[:10]}-{strike}-C",
                "currency": "ETH",
                "exchange": "bybit",
                "expiry": exp,
                "strike": strike,
                "option_type": "CALL",
                "bid": round(strike * 0.02, 4),
                "ask": round(strike * 0.025, 4),
                "last": round(strike * 0.022, 4),
                "mark_price": round(strike * 0.023, 4),
                "bid_iv": round(0.50 + pct * 0.3, 4),
                "ask_iv": round(0.55 + pct * 0.3, 4),
                "mark_iv": round(0.52 + pct * 0.3, 4),
                "delta": round(max(0, 1 - abs(1 - pct) * 10), 4),
                "gamma": round(0.01, 6),
                "theta": round(-0.5, 4),
                "vega": round(2.0, 4),
                "open_interest": 100.0,
                "volume_24h": 50.0,
                "fetch_time": now.isoformat(),
            })
            mock_options.append({
                "symbol": f"ETH-{exp[:10]}-{strike}-P",
                "currency": "ETH",
                "exchange": "bybit",
                "expiry": exp,
                "strike": strike,
                "option_type": "PUT",
                "bid": round(strike * 0.02, 4),
                "ask": round(strike * 0.025, 4),
                "last": round(strike * 0.022, 4),
                "mark_price": round(strike * 0.023, 4),
                "bid_iv": round(0.50 + pct * 0.3, 4),
                "ask_iv": round(0.55 + pct * 0.3, 4),
                "mark_iv": round(0.52 + pct * 0.3, 4),
                "delta": round(max(-1, -(1 - abs(1 - pct) * 10)), 4),
                "gamma": round(0.01, 6),
                "theta": round(-0.5, 4),
                "vega": round(2.0, 4),
                "open_interest": 100.0,
                "volume_24h": 50.0,
                "fetch_time": now.isoformat(),
            })

    return {
        "collection_time": now.isoformat(),
        "exchange": "bybit",
        "currency": "ETH",
        "option_count": len(mock_options),
        "call_count": len(mock_options) // 2,
        "put_count": len(mock_options) // 2,
        "unique_expiries": 2 * 2 * 9,  # 简化
        "unique_strikes": 9,
        "total_open_interest": round(len(mock_options) * 100.0, 2),
        "status": "mock",
        "mock_reason": "API 不可达，使用模拟数据占位",
        "options": mock_options,
    }


def save_snapshot(data: Dict[str, Any]) -> Path:
    """保存快照 JSON。"""
    now = datetime.now(timezone.utc)
    fname = f"eth_options_{now.strftime('%Y%m%d_%H%M')}.json"
    path = SNAPSHOT_DIR / fname

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    log.info(f"快照已保存: {path} ({path.stat().st_size / 1024:.1f} KB)")
    return path


def save_latest(data: Dict[str, Any]):
    """覆盖更新 latest_options.json。"""
    with open(LATEST_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    log.info(f"latest 已更新: {LATEST_FILE}")


def run(mock: bool = False):
    """执行一次完整采集。"""
    start_time = time.time()
    log.info("=" * 60)
    log.info("🚀 自动采集开始")
    log.info("=" * 60)

    ensure_dirs()

    # 1. 拉取 ETH 现货
    spot_data = None
    if not mock:
        spot_data = fetch_with_retry(fetch_eth_spot, "ETH Spot")
    if spot_data is None:
        spot_data = {
            "fetch_time": datetime.now(timezone.utc).isoformat(),
            "exchange": "binance",
            "status": "mock" if mock else "failed",
            "last": 0.0,
        }

    # 2. 拉取 ETH 期权
    options_data = None
    if not mock:
        options_data = fetch_with_retry(fetch_eth_options, "ETH Options")
    if options_data is None:
        options_data = generate_mock_data()

    # 3. 合并
    result = {
        "collection_time": datetime.now(timezone.utc).isoformat(),
        "spot": spot_data,
        "options": options_data,
    }

    # 顶部状态整合
    status = "ok"
    if options_data.get("status") in ("mock", "anomaly"):
        status = options_data["status"]
    elif spot_data.get("status") in ("mock", "failed"):
        status = "degraded"
    result["status"] = status

    # 4. 保存
    snapshot_path = save_snapshot(result)
    save_latest(result)

    elapsed = time.time() - start_time
    log.info(f"✅ 采集完成 ({elapsed:.1f}s) | 状态: {status} | 期权数: {options_data.get('option_count', 0)}")
    log.info("=" * 60)

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETH 期权自动采集")
    parser.add_argument("--mock", action="store_true", help="使用模拟数据（API 不可用时）")
    args = parser.parse_args()

    try:
        run(mock=args.mock)
    except Exception as e:
        log.exception(f"采集异常: {e}")
        sys.exit(1)
