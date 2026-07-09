"""项目全局配置。"""
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# ---- 路径 ----
DATA_DIR = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
RAW_DIR = DATA_DIR / os.getenv("RAW_DIR", "raw")
PROCESSED_DIR = DATA_DIR / os.getenv("PROCESSED_DIR", "processed")
DAILY_DIR = DATA_DIR / "daily"

# ---- API Keys ----
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET", "")
DERIBIT_CLIENT_ID = os.getenv("DERIBIT_CLIENT_ID", "")
DERIBIT_CLIENT_SECRET = os.getenv("DERIBIT_CLIENT_SECRET", "")

# ---- 数据参数 ----
DEFAULT_TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]
DEFAULT_SYMBOLS = ["BTC/USDT", "ETH/USDT"]
OPTION_SYMBOLS = ["BTC", "ETH"]
