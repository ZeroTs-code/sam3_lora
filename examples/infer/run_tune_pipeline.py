"""
run_tune_pipeline.py — 一站式阈值调优流水线（采集推理 → 联合调优 → 统一阈值文件）
==============================================================================
串联两个既有脚本，一条命令从验证数据目录直达最优统一阈值配置：

  1) 对每个 K（--k-values，默认 1 8）子进程调用 dump_candidates.py，
     用真引擎做一次低阈值全量推理，缓存落盘 <work-dir>/dump_k<N>/；
  2) 子进程调用 tune_class_thresholds_v2.py：
     - 多 K → 联合调优模式（--cache K1=... --cache K8=...），
       一套阈值对所有 K 同时最优，直接产出唯一统一阈值文件；
     - 单 K → 单缓存模式（--cache-dir）。

产物（均在 --work-dir 下，可用对应参数改路径）：
  dump_k<N>/                     候选缓存（candidates.jsonl + meta.json）
  class_thresholds_unified.json  调优后的统一按类阈值（最终交付物）
  tune_joint.log                 调优报告
  tune_joint.json                调优详细结果（逐起点/逐侧指标）

用法：
  python run_tune_pipeline.py \
    --val-data-dir /workspace/data/custom_dataset/valid_dataset_2 \
    --weights <lora.pt> \
    --work-dir E:/sam3_train/log/golden_0921/v10_low_lr

  已有缓存只重调优：加 --skip-dump
  额外透传参数：--dump-extra "--max-image-side 1024" / --tune-extra "--max-rounds 12"

注意：回放不含 tile，最终阈值仍须用真引擎（开 tile）复核，如 eval_golden_v8.py。
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent

DUMP_SCRIPT = _HERE / "dump_candidates.py"
TUNE_SCRIPT = _HERE / "tune_class_thresholds_v2.py"
DEFAULT_CONFIG = str(_ROOT / "examples" / "configs" / "full_lora_npu.yaml")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SAM3 一站式阈值调优流水线（dump_candidates + tune_class_thresholds_v2）")
    p.add_argument("--val-data-dir", type=str, required=True, help="验证数据目录")
    p.add_argument("--weights", type=str, default="", help="LoRA 权重 .pt（--use-base-model 时可省）")
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="LoRA 结构配置 YAML")
    p.add_argument("--use-base-model", action="store_true", help="用基座模型（不加载 LoRA）")
    p.add_argument("--device", type=str, default=None, help="推理设备（默认自动）")
    p.add_argument("--work-dir", type=str, required=True,
                   help="工作目录：缓存/报告/统一阈值均输出于此")
    p.add_argument("--k-values", type=int, nargs="+", default=[1, 8], metavar="K",
                   help="负采样 K 值列表（默认 1 8；单个 K 走单缓存调优，多个走联合调优）")
    p.add_argument("--seed", type=int, default=42, help="负采样种子（与 eval_golden_v8 同参）")
    p.add_argument("--dump-confidence", type=float, default=0.05,
                   help="采集低阈值 = 回放阈值下界（默认 0.05 与生产一致）")
    p.add_argument("--annotations-file", type=str, default="", help="验证标注文件文件名（默认自动解析）")
    p.add_argument("--num-samples", type=int, default=None, help="只用前 N 张图（调试）")
    p.add_argument("--skip-dump", action="store_true",
                   help="跳过采集，复用 <work-dir>/dump_k<N> 已有缓存（只重调优）")
    # ---- 调优侧 ----
    p.add_argument("--thresholds", type=str, default="",
                   help="基线按类阈值 JSON（调优起点；默认用引擎 DEFAULT_CLASS_THRESHOLDS）")
    p.add_argument("--gate-penalty", type=float, default=None,
                   help="门禁违约惩罚权重（默认：联合=50，单缓存=0）")
    p.add_argument("--max-rounds", type=int, default=None, help="坐标下降最大轮数（默认 8）")
    p.add_argument("--thresholds-out", type=str, default="",
                   help="统一阈值输出路径（默认 <work-dir>/class_thresholds_unified.json）")
    # ---- 透传 ----
    p.add_argument("--dump-extra", type=str, default="",
                   help="透传给 dump_candidates.py 的额外参数（引号包裹，如 \"--max-image-side 1024\"）")
    p.add_argument("--tune-extra", type=str, default="",
                   help="透传给 tune_class_thresholds_v2.py 的额外参数")
    return p


def run_step(title: str, cmd: list[str]) -> int:
    print(f"\n{'=' * 70}\n[PIPELINE] {title}\n[CMD] {' '.join(cmd)}\n{'=' * 70}", flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    args = build_arg_parser().parse_args()
    t0 = time.time()

    if not args.use_base_model and not args.weights:
        print("[ERR] 需 --weights <lora.pt>（或 --use-base-model）")
        return 1
    if args.weights and not args.use_base_model and not Path(args.weights).is_file():
        print(f"[ERR] 权重不存在: {args.weights}")
        return 1

    k_list = sorted({int(k) for k in args.k_values})
    if not k_list or any(k < 0 for k in k_list):
        print(f"[ERR] --k-values 非法: {args.k_values}")
        return 1

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    # ---- 阶段 1：逐 K 采集候选缓存（真引擎推理）----
    caches: list[tuple[str, Path]] = []
    for k in k_list:
        out_dir = work / f"dump_k{k}"
        if args.skip_dump:
            if not (out_dir / "candidates.jsonl").is_file():
                print(f"[ERR] --skip-dump 但缓存不存在: {out_dir / 'candidates.jsonl'}")
                return 1
            print(f"[PIPELINE] 复用缓存 K{k}: {out_dir}")
            caches.append((f"K{k}", out_dir))
            continue
        cmd = [sys.executable, str(DUMP_SCRIPT),
               "--val-data-dir", args.val_data_dir,
               "--config", args.config,
               "--full-plan-negatives", str(k),
               "--seed", str(args.seed),
               "--dump-confidence", str(args.dump_confidence),
               "--output-dir", str(out_dir)]
        if args.use_base_model:
            cmd.append("--use-base-model")
        else:
            cmd += ["--weights", args.weights]
        if args.device:
            cmd += ["--device", args.device]
        if args.annotations_file:
            cmd += ["--annotations-file", args.annotations_file]
        if args.num_samples is not None:
            cmd += ["--num-samples", str(args.num_samples)]
        if args.dump_extra:
            cmd += shlex.split(args.dump_extra)
        rc = run_step(f"采集候选缓存 K={k} -> {out_dir}", cmd)
        if rc != 0:
            print(f"[ERR] dump_candidates.py K={k} 失败 (exit={rc})")
            return rc
        caches.append((f"K{k}", out_dir))

    # ---- 阶段 2：调优（多 K 联合 / 单 K 单缓存）----
    thr_out = Path(args.thresholds_out) if args.thresholds_out \
        else work / "class_thresholds_unified.json"
    log_out = work / "tune_joint.log"
    json_out = work / "tune_joint.json"
    cmd = [sys.executable, str(TUNE_SCRIPT),
           "--val-data-dir", args.val_data_dir,
           "--output", str(log_out),
           "--json-output", str(json_out),
           "--thresholds-out", str(thr_out)]
    if len(caches) == 1:
        cmd += ["--cache-dir", str(caches[0][1])]
    else:
        for name, d in caches:
            cmd += ["--cache", f"{name}={d}"]
    if args.thresholds:
        cmd += ["--thresholds", args.thresholds]
    if args.gate_penalty is not None:
        cmd += ["--gate-penalty", str(args.gate_penalty)]
    if args.max_rounds is not None:
        cmd += ["--max-rounds", str(args.max_rounds)]
    if args.num_samples is not None:
        cmd += ["--num-samples", str(args.num_samples)]
    if args.tune_extra:
        cmd += shlex.split(args.tune_extra)
    mode = "联合调优" if len(caches) > 1 else "单缓存调优"
    rc = run_step(f"{mode}（{len(caches)} 缓存）-> {thr_out}", cmd)
    if rc != 0:
        print(f"[ERR] tune_class_thresholds_v2.py 失败 (exit={rc})")
        return rc

    # ---- 汇总 ----
    print(f"\n{'=' * 70}")
    print(f"[PIPELINE] 完成，总耗时 {time.time() - t0:.1f}s")
    if thr_out.is_file():
        with open(thr_out, encoding="utf-8") as f:
            payload = json.load(f)
        meta = {k: v for k, v in payload.items() if str(k).startswith("_")}
        n_thr = len(payload) - len(meta)
        print(f"[OUT] 统一阈值: {thr_out}（{n_thr} 个类阈值键）")
        for k in sorted(meta):
            if k == "_comment":
                continue
            print(f"       {k}: {meta[k]}")
    print(f"[OUT] 调优报告: {log_out}")
    print(f"[OUT] 调优详情: {json_out}")
    print("[NEXT] 最终裁决须真引擎开 tile 复核: python eval_golden_v8.py "
          f"--thresholds {thr_out} ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
