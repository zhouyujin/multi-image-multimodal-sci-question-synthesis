"""
步骤 7：一键运行脚本（可复现全流程）。

说明：
- 若你已提前生成 data/generated/*.jsonl，本脚本可用 --skip-generate 直接进入校验与汇总；
- 默认会执行：数据加载→图片归档→问题合成→合并→校验→报告与日志。

输出（按题目要求）：
- logs/run_all.log
- data/generated_dataset.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path


IMG_RE = re.compile(r"图(\d+)")


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _count_lines(p: Path) -> int:
    n = 0
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _validate_jsonl(path: Path) -> tuple[int, int]:
    """返回：(records, bad_count)"""
    bad = 0
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            if not line.strip():
                continue
            n += 1
            try:
                r = json.loads(line)
                imgs = r.get("images") or []
                qas = r.get("querys") or []
                if not isinstance(imgs, list) or len(imgs) < 2:
                    bad += 1
                    continue
                if not isinstance(qas, list) or len(qas) != 3:
                    bad += 1
                    continue
                for qa in qas:
                    q = str(qa.get("query", ""))
                    s = str(qa.get("solution", "")).strip()
                    if q.count("<image>") != len(imgs):
                        bad += 1
                        break
                    if not s:
                        bad += 1
                        break
                    refs = set(int(x) for x in IMG_RE.findall(s))
                    if len(refs) < 2:
                        bad += 1
                        break
            except Exception:
                bad += 1
    return n, bad


def _merge(out_path: Path, inputs: list[Path]) -> None:
    recs: list[dict] = []
    for p in inputs:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                recs.append(rec)
    # 稳定排序
    def key(r: dict) -> tuple[str, str]:
        m = r.get("meta") or {}
        return str(m.get("dataset", "")), str(m.get("sample_id", ""))

    recs.sort(key=key)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-load", action="store_true", help="跳过步骤3数据加载")
    parser.add_argument("--skip-archive", action="store_true", help="跳过步骤4图片归档")
    parser.add_argument("--skip-generate", action="store_true", help="跳过在线生成（若已生成）")
    args = parser.parse_args()

    start = time.time()

    # 1) 数据加载
    if not args.skip_load:
        _run([sys.executable, "-m", "src.data_adapters.build_raw_and_processed"])

    # 2) 图片归档
    if not args.skip_archive:
        _run([sys.executable, "-m", "src.image.step4_archive_images"])

    # 3) 生成（在线模式需要 .env 配置）
    if not args.skip_generate:
        _run([sys.executable, "-m", "src.generator.run_generate_100"])

    # 4) 校验 + 合并
    remi = Path("data/generated/ReMI_sample_100_generate_querys.jsonl")
    mmdu = Path("data/generated/MMDU_sample_100_generate_querys.jsonl")
    out = Path("data/generated_dataset.jsonl")
    if not remi.exists() or not mmdu.exists():
        raise RuntimeError("缺少 data/generated/*.jsonl，请先生成或取消 --skip-generate")

    _merge(out, [remi, mmdu])

    # 5) 统计与打印（日志由外部重定向到 logs/run_all.log）
    r1, b1 = _validate_jsonl(remi)
    r2, b2 = _validate_jsonl(mmdu)
    r3, b3 = _validate_jsonl(out)
    elapsed = time.time() - start
    print(f"ReMI generated: records={r1} bad={b1} file={remi}")
    print(f"MMDU generated: records={r2} bad={b2} file={mmdu}")
    print(f"Merged dataset: records={r3} bad={b3} file={out}")
    print(f"Elapsed seconds: {elapsed:.2f}")


if __name__ == "__main__":
    main()

