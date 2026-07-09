#!/bin/bash
# ============================================================
# 注册 ETH 期权自动采集 cron 任务
# 每 15 分钟执行一次
# ============================================================
#
# 使用方式:
#   chmod +x scripts/setup_cron.sh
#   ./scripts/setup_cron.sh
#
# 管理命令:
#   crontab -l                     # 查看当前 cron 任务
#   crontab -e                     # 编辑 cron
#   crontab -r                     # 删除所有 cron
# ============================================================

set -e

PROJECT_DIR="/Users/darrenfan/Desktop/期权"
VENV_PYTHON="${PROJECT_DIR}/venv/bin/python3"
SCRIPT="${PROJECT_DIR}/utils/auto_collect.py"
LOG_FILE="${PROJECT_DIR}/data/cron_output.log"
CRON_MARKER="# eth-options-auto-collect"

CRON_JOB="*/15 * * * * cd ${PROJECT_DIR} && ${VENV_PYTHON} ${SCRIPT} >> ${LOG_FILE} 2>&1 ${CRON_MARKER}"

echo "============================================"
echo "  ETH 期权自动采集 - Cron 注册"
echo "============================================"
echo ""
echo "项目目录: ${PROJECT_DIR}"
echo "Python:    ${VENV_PYTHON}"
echo "脚本:      ${SCRIPT}"
echo "日志:      ${LOG_FILE}"
echo ""
echo "Cron 表达式: */15 * * * * (每15分钟)"
echo ""

# 确保日志文件存在
touch "${LOG_FILE}"

# 检查是否已注册
if crontab -l 2>/dev/null | grep -q "${CRON_MARKER}"; then
    echo "⚠️  该 cron 任务已经存在，先移除旧的..."
    crontab -l 2>/dev/null | grep -v "${CRON_MARKER}" | crontab -
    echo "   已移除旧任务"
fi

# 追加新任务
(crontab -l 2>/dev/null || true; echo "${CRON_JOB}") | crontab -

echo ""
echo "✅ Cron 任务已注册!"
echo ""
echo "当前 crontab:"
echo "----------------------------------------"
crontab -l 2>/dev/null || echo "(空)"
echo "----------------------------------------"
echo ""
echo "📋 管理:"
echo "   查看: crontab -l"
echo "   编辑: crontab -e"
echo "   测试: ${VENV_PYTHON} ${SCRIPT}"
echo "   日志: tail -f ${LOG_FILE}"
echo "   采集日志: tail -f ${PROJECT_DIR}/data/collect_log.txt"
echo ""
