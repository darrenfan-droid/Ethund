#!/bin/bash
# Ethund — 一键安装脚本
# 用法: bash setup.sh

echo "╔══════════════════════════════════════════╗"
echo "║   Ethund  ETH/BTC期权量化交易系统 安装    ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# 检查Python
if ! command -v python3 &> /dev/null; then
    echo "❌ 需要 Python 3.10+，请先安装: https://python.org"
    exit 1
fi

PYVER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "✅ Python $PYVER"

# 创建虚拟环境
if [ ! -d "venv" ]; then
    echo "📦 创建虚拟环境..."
    python3 -m venv venv
fi

# 激活并安装依赖
echo "📦 安装依赖..."
source venv/bin/activate
pip install -q --upgrade pip
pip install -q numpy scipy pandas matplotlib python-docx scikit-learn 2>&1 | tail -1

echo ""
echo "══════════════════════════════════════════"
echo "  ✅ 安装完成！"
echo ""
echo "  使用方法:"
echo "    source venv/bin/activate"
echo "    python run.py                # 系统入口"
echo "    python run.py eval           # 交互式合约评估"
echo "    python run.py demo           # 快速演示(无需数据)"
echo ""
echo "  拉取数据(需要VPN连接Bybit/Binance):"
echo "    python run.py fetch"
echo "══════════════════════════════════════════"
