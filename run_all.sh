#!/usr/bin/env bash
set -euo pipefail

# 步骤 7：一键运行（脚本包装）
#
# 默认：跳过加载/归档/在线生成，仅做“合并+校验+汇总”，因为你已确认全量生成完成。
# 如需全流程，删除三个 --skip-* 参数即可。

mkdir -p logs
python3 run_all.py --skip-load --skip-archive --skip-generate > logs/run_all.log
echo "done. see logs/run_all.log"

