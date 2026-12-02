"""
replay_eval.py — L2 离线回放评测（纯 CPU，秒级；口径 = eval_golden_v8 计数门禁）
==============================================================================
读取 dump_candidates.py 产出的候选缓存，对任意按类阈值 JSON 做离线回放：

  每图回放链（与 inference_engine.infer_image ③→⑥ 严格对齐，tile 除外）：
    ① 存在性门控：max_score < max(cls_thr, gate_thr) → 整类丢弃
       （max_score 取该图该 prompt 全部缓存候选的最高分；采集下界 = dump_confidence，
         与真引擎 internal_confidence 一致时该值精确等于引擎侧 max_score）
    ② 按类阈值：score < cls_thr 丢弃（cls_thr = 类别id阈值 > 类名阈值 > default）
    ③ 最小掩码面积：area_ratio < min_mask_area_ratio 丢弃（采集期已预计算）
    ④ 合并 NMS：直接调生产同一函数 _gi.nms_filter_multiprompt_detections
       （候选按 dump 顺序 = 引擎产出顺序拼接，平票行为一致）
    ⑤ 计数评测：count_preds_by_cat + accumulate_count_metrics（逐图 miss/false）
    ⑥ 汇总：summarize_run + evaluate_quality_gate + target_score（0.25/0.75）

  限制：
    - 回放阈值必须 >= meta.dump_confidence（采集下界）
    - 不含滑窗补检（tile）；最终阈值须用真引擎（开 tile）复核
    - 掩码 NMS 需要缓存含 mask（dump 未加 --no-masks）；框 NMS 用 --box-nms

  一致性对拍（验收标准 = 逐图 miss/false diff 全 0）：
    1) 真引擎基线：python eval_golden_v8.py ... --no-tile-refine --full-plan-negatives K
       [--box-nms 与回放通道一致] [--allow-maskless-boxes 两侧一致]
    2) 本脚本：--compare <基线 .json> 逐图比对 miss/false/ok

用法：
  python replay_eval.py --cache-dir <dump输出目录> \
    --thresholds examples/thresholds/xxx.json \
    --output docs/replay_eval_k8.log [--box-nms] [--compare docs/eval_golden_v8_k8.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inference_engine import (  # noqa: E402
    DEFAULT_CLASS_THRESHOLDS,
    DEFAULT_TOOL_MAPPING,
    DEFAULT_TRANSLATION,
    norm_class_name,
)
import sam3_gradio_inference as _gi  # noqa: E402
from zh_en_prompt_map import build_zh_to_en, map_coco_categories  # noqa: E402
from eval_golden_v8 import (  # noqa: E402
    MAX_MISS_RATE,
    TARGET_FALSE_RATE,
    accumulate_count_metrics,
    build_id_thresholds,
    count_preds_by_cat,
    display_name,
    ensure_prompt_category_ids,
    evaluate_quality_gate,
    format_pct,
    load_coco_meta,
    load_name_thresholds,
    load_translation,
    resolve_annotations_file,
    summarize_run,
    target_score,
)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **kwargs):
        return it

TZ_CN = timezone(timedelta(hours=8))


# ============================================================
# 缓存加载
# ============================================================
def load_cache(cache_dir: Path) -> tuple[dict, list[dict]]:
    meta_path = cache_dir / "meta.json"
    jsonl_path = cache_dir / "candidates.jsonl"
    if not meta_path.is_file() or not jsonl_path.is_file():
        raise FileNotFoundError(f"缓存不完整: {cache_dir}（需 meta.json + candidates.jsonl）")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    records: list[dict] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return meta, records


def decode_rle(rle: dict | None) -> np.ndarray | None:
    """COCO RLE(dict) → bool mask (h, w)；与 dump 端 _encode_mask_rle 互逆。"""
    if rle is None:
        return None
    from pycocotools import mask as mask_utils
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    m = mask_utils.decode({"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": counts})
    return np.ascontiguousarray(m).astype(bool)


# ============================================================
# 单图回放（与 infer_image ③→⑥ 对齐）
# ============================================================
def replay_image_detections(
    rec: dict,
    resolve_thr,
    *,
    prompts: list[str] | None = None,
    gate_enabled: bool,
    gate_thr: float,
    min_area_ratio: float,
    use_mask_nms: bool,
    allow_maskless_boxes: bool,
    nms_iou: float,
    max_dets: int,
    cross_class_box_iou: float,
    nms_max_side: int,
    prob_threshold: float,
) -> list[dict]:
    h = int(rec["height"])
    w = int(rec["width"])
    cands = rec.get("candidates") or {}
    # prompts=None → 用采集期完整 prompts（GT+全部K负类）；否则用传入的子集（支持 K 对比）
    run_prompts = rec["prompts"] if prompts is None else prompts

    all_dets: list[dict] = []
    for prompt in run_prompts:                        # GT 正类在前、负类在后（与 eval 相同）
        lst = cands.get(prompt) or []
        if not lst:
            continue
        cls_thr = float(resolve_thr(prompt))
        # ① 存在性门控（采集期关闭，回放补算）。缓存为面积过滤前候选（area_stage=
        #   pre_area）时，max_score 含被面积过滤的候选，与引擎（门控用原始分数最大值）一致
        max_score = max(float(c["s"]) for c in lst)
        if gate_enabled and max_score < max(cls_thr, float(gate_thr)):
            continue
        for c in lst:
            # ② 按类阈值（NMS 内 prefilter 还会用 class_thr 二次过滤，双保险与引擎一致）
            if float(c["s"]) < cls_thr:
                continue
            # ③ 最小掩码面积（ratio 采集期预计算；无 mask 记 1.0 视为通过）
            if min_area_ratio > 0.0 and float(c.get("a", 1.0)) < min_area_ratio:
                continue
            all_dets.append({
                "prompt": prompt,
                "box": np.asarray(c["b"], dtype=np.float32),
                "mask": None if use_mask_nms is False else decode_rle(c.get("m")),
                "score": float(c["s"]),
                "class_thr": cls_thr,
            })

    if not all_dets:
        return []
    # ④ 合并 NMS（生产同一函数；掩码/框通道由 use_mask_nms 决定）
    return _gi.nms_filter_multiprompt_detections(
        all_dets,
        prob_threshold=prob_threshold,
        nms_iou=nms_iou,
        max_dets=max_dets,
        height=h,
        width=w,
        nms_max_side=nms_max_side,
        cross_class_box_iou=cross_class_box_iou,
        allow_maskless_boxes=allow_maskless_boxes,
        use_mask_nms=use_mask_nms,
        quiet=True,
    )


# ============================================================
# 主流程
# ============================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="SAM3 候选缓存离线回放评测（L2，计数门禁口径）")
    parser.add_argument("--cache-dir", type=str, required=True, help="dump_candidates.py 输出目录")
    parser.add_argument("--thresholds", type=str, default=DEFAULT_CLASS_THRESHOLDS,
                        help="按类阈值 JSON（类名键，strip+lower）")
    parser.add_argument("--default-threshold", type=float, default=0.55,
                        help="未按类命中时的回退阈值（与 eval_golden_v8 基线一致）")
    parser.add_argument("--box-nms", action="store_true",
                        help="框 NMS 快路径（默认掩码 NMS，需缓存含 mask）")
    parser.add_argument("--allow-maskless-boxes", action="store_true",
                        help="与真引擎基线同开同关（默认关，正式口径）")
    parser.add_argument("--no-gate", action="store_true",
                        help="消融：关闭存在性门控回放（默认按采集期生产配置开启）")
    parser.add_argument("--full-plan-negatives", type=int, default=None, dest="req_negatives",
                        help="回放的每图干扰负类数 K（默认=采集期 K）。因采样前缀一致性，"
                             "只要 <= 采集期 K 即可用同一份缓存回放（如 K=8 缓存可回放 K=1）")
    parser.add_argument("--translation", type=str, default=DEFAULT_TRANSLATION,
                        help="须与 dump 采集期一致（中文类名映射 + 显示名）")
    parser.add_argument("--tool-mapping", type=str, default=DEFAULT_TOOL_MAPPING)
    parser.add_argument("--output", type=str, default=str(_ROOT / "docs" / "replay_eval.log"))
    parser.add_argument("--json-output", type=str, default="")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--val-data-dir", type=str, default="",
                        help="覆盖缓存 meta 中记录的 val_data_dir（本地复跑缓存时使用）")
    parser.add_argument("--compare", type=str, default="",
                        help="对拍：eval_golden_v8 基线 .json（需 --no-tile-refine 同阈值同通道），"
                             "逐图比对 miss/false/ok，diff 全 0 返回 0 否则返回 2")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    meta, records = load_cache(cache_dir)
    thr_path = Path(args.thresholds)
    if not thr_path.is_file():
        print(f"[ERR] 阈值文件不存在: {thr_path}")
        return 1

    use_mask_nms = not args.box_nms
    if use_mask_nms and not meta.get("masks"):
        print("[ERR] 缓存不含 mask（dump 用了 --no-masks），回放只能 --box-nms")
        return 1
    # ---- 缓存阶段校验：旧版 dump 存的是 NMS 后候选，高阈值回放会系统性少检 ----
    if str(meta.get("nms_stage", "")) != "pre_nms" or str(meta.get("area_stage", "")) != "pre_area":
        print("[WARN] 缓存由旧版 dump_candidates.py 生成（存了 NMS 后/面积过滤后的候选）："
              "回放会系统性少检（对拍实测 K=1 时约 6% 图数），请用新版脚本重新 dump")
        if args.compare:
            print("[ERR] 旧缓存不可用于 --compare 对拍验收，请重新 dump 后再验")
            return 1
    # ---- K 覆盖校验：只能回放到 <= 采集期 K（前缀子集）----
    dump_k = int(meta.get("full_plan_negatives", 0))
    req_k = args.req_negatives
    if req_k is not None:
        if req_k < 0:
            print("[ERR] --full-plan-negatives 不能为负")
            return 1
        if req_k > dump_k:
            print(f"[ERR] 请求 K={req_k} > 采集期 K={dump_k}；缓存缺其余干扰类候选，"
                  f"请用 --full-plan-negatives {req_k} 重新 dump_candidates")
            return 1
    eff_k = dump_k if req_k is None else req_k
    if args.num_samples is not None:
        records = records[: args.num_samples]

    # ---- 阈值解析（与 eval_golden_v8 主流程 resolve_threshold 闭包一致：id 优先再类名）----
    name_thr = load_name_thresholds(thr_path)
    val_dir = Path(args.val_data_dir) if args.val_data_dir else Path(meta["val_data_dir"])
    # 缓存 meta 记录的是采集机绝对路径，只取文件名在 val_dir 下解析（与 tune_class_thresholds_v2 一致）
    ann_name = Path(str(meta.get("annotations_file") or "")).name or None
    ann_file = resolve_annotations_file(val_dir, ann_name)
    _, categories, _images, gt_counts = load_coco_meta(val_dir, ann_file)
    zh_pack = build_zh_to_en(Path(args.translation), Path(args.tool_mapping))
    categories, _zh_info = map_coco_categories(
        categories, zh_pack["zh_to_en"], mode=str(meta.get("zh_to_en_mode", "auto")))
    thr_by_cat = build_id_thresholds(categories, name_thr, args.default_threshold)
    prompt_to_cat = {str(n).strip().lower(): int(cid) for cid, n in categories.items()}
    translation = load_translation(Path(args.translation))

    def resolve_thr(prompt: str) -> float:
        key = str(prompt).strip().lower()
        cid = prompt_to_cat.get(key)
        if cid is not None:
            return float(thr_by_cat.get(cid, args.default_threshold))
        return float(name_thr.get(key, args.default_threshold))

    # ---- 回放参数（全部取自采集期 meta，保证与真引擎一致）----
    gate_enabled = bool(meta.get("presence_gate_enabled", True)) and not args.no_gate
    gate_thr = float(meta.get("presence_gate_threshold", 0.55))
    min_area_ratio = float(meta.get("min_mask_area_ratio", 0.0002))
    nms_iou = float(meta.get("nms_iou", 0.7))
    max_dets = int(meta.get("max_detections", 100))
    cross_iou = float(meta.get("cross_class_box_iou", 0.7))
    nms_max_side = int(meta.get("nms_mask_max_side", 288))
    dump_conf = float(meta.get("dump_confidence", 0.05))

    # 阈值下界校验：低于采集下界的阈值回放结果不可信
    below = sorted({k for k, v in name_thr.items() if v < dump_conf - 1e-9})
    if below:
        print(f"[WARN] {len(below)} 个类阈值低于采集下界 dump_confidence={dump_conf}，"
              f"回放对这些类不精确: {below[:8]}{' ...' if len(below) > 8 else ''}")

    print(f"Cache: {cache_dir} | images={len(records)} K={eff_k}"
          f"{'' if eff_k == dump_k else f'(采集K={dump_k})'} "
          f"masks={meta.get('masks')} dump_conf={dump_conf}")
    print(f"Thresholds: {thr_path} ({len(name_thr)} 类) default={args.default_threshold}")
    print(f"Replay: mask_nms={use_mask_nms} gate={'on' if gate_enabled else 'off'}({gate_thr}) "
          f"min_area={min_area_ratio} nms_iou={nms_iou} cross_iou={cross_iou} "
          f"max_dets={max_dets} allow_maskless={args.allow_maskless_boxes} tile=off(不可回放)")

    # ---- 逐图回放 + 计数（复刻 run_negative_plan 的评测循环）----
    cats = dict(categories)
    p2c = dict(prompt_to_cat)
    next_synth_id = -1
    per_class_acc: dict[int, dict[str, int]] = {
        cid: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0} for cid in cats
    }
    per_image_rows: list[dict] = []
    image_ok = 0
    distractor_fp_total = 0
    distractor_hit_images = 0
    distractor_prompt_sum = 0

    for rec in tqdm(records, desc="replay"):
        image_id = int(rec["image_id"])
        distractors_full = [str(p) for p in (rec.get("distractors") or [])]
        # K 覆盖：干扰类取采集顺序前 eff_k 个（= 真实 K=eff_k 采样结果，前缀一致性）
        distractors = distractors_full[:eff_k]
        distractor_norm_full = {norm_class_name(p) for p in distractors_full}
        # GT 正类 = 采集 prompts 去掉全部干扰类（保序）；有效 prompts = GT + 前 eff_k 干扰类
        gt_prompts = [p for p in rec["prompts"] if norm_class_name(str(p)) not in distractor_norm_full]
        eff_prompts = [*gt_prompts, *distractors]
        # 缺席负类合成 id（与 eval_golden_v8 相同：GT 正类在前、负类按序递减负 id）
        prompt_list = [norm_class_name(str(p)) for p in eff_prompts]
        next_synth_id = ensure_prompt_category_ids(prompt_list, p2c, cats, next_synth_id)
        # 与 L336 计数侧同式（strip().lower()，保留内部空白），也与基线 eval_golden_v8 完全一致。
        # 勿用 norm_class_name：其折叠内部空白，而 det prompt 是缓存原样键（如双空格类名），
        # 两侧不对称会漏计 distractor_fp（实例：...hard case  with short circuit...，7 图差 10）。
        distractor_set = {str(p).strip().lower() for p in distractors}

        dets = replay_image_detections(
            rec, resolve_thr,
            prompts=eff_prompts,
            gate_enabled=gate_enabled, gate_thr=gate_thr,
            min_area_ratio=min_area_ratio,
            use_mask_nms=use_mask_nms,
            allow_maskless_boxes=args.allow_maskless_boxes,
            nms_iou=nms_iou, max_dets=max_dets,
            cross_class_box_iou=cross_iou, nms_max_side=nms_max_side,
            prob_threshold=dump_conf,      # 与引擎 infer_image 传 global_threshold 一致
        )

        pred_by_cat = count_preds_by_cat(dets, p2c)
        gt_by_cat = gt_counts.get(image_id, {})
        per, img_miss, img_false = accumulate_count_metrics(gt_by_cat, pred_by_cat)
        ok = img_miss == 0 and img_false == 0
        if ok:
            image_ok += 1

        img_dfp = sum(1 for d in dets if str(d["prompt"]).strip().lower() in distractor_set)
        distractor_fp_total += img_dfp
        if img_dfp > 0:
            distractor_hit_images += 1
        distractor_prompt_sum += len(distractors)

        for cid, st in per.items():
            acc = per_class_acc.setdefault(cid, {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0})
            for k in ("gt", "pred", "tp", "fp", "fn"):
                acc[k] += st[k]

        per_image_rows.append({
            "image_id": image_id,
            "file_name": rec.get("file_name", ""),
            "ok": ok,
            "miss": img_miss,
            "false": img_false,
            "distractor_fp": img_dfp,
            "distractors": distractors,
            "per_class": {str(k): v for k, v in per.items()},
            "tile_enabled": False,
        })

    evaluated = len(per_image_rows)
    summary = summarize_run(per_class_acc, image_ok, evaluated)
    quality_gate = evaluate_quality_gate(float(summary["miss_rate"]), float(summary["false_rate"]))
    tscore = target_score(float(summary["miss_rate"]), float(summary["false_rate"]))

    # ---- 文本报告（版式对齐 eval_golden_v8.build_report）----
    lines: list[str] = []
    lines.append(f"SAM3 Replay Evaluation (cache={cache_dir.name}, "
                 f"K={eff_k}{'' if eff_k == dump_k else f'/dumpK={dump_k}'})")
    lines.append("=" * 60)
    lines.append(f"finished_at: {datetime.now(TZ_CN).isoformat(timespec='seconds')}")
    lines.append(f"mode       : replay(L2, CPU) | mask_nms={use_mask_nms} gate={gate_enabled} "
                 f"tile=off")
    lines.append(f"cache_meta : weights={meta.get('weights')} dump_conf={dump_conf} "
                 f"seed={meta.get('full_plan_seed')}")
    lines.append(f"thresholds : {thr_path} (default={args.default_threshold})")
    lines.append("")
    lines.append("---- Overall (count-based) ----")
    lines.append(f"images            : {summary['images']} (ok={summary['image_ok']} "
                 f"mismatch={summary['image_mismatch']})")
    lines.append(f"image_success_rate: {format_pct(summary['image_success_rate'])}")
    lines.append(f"GT={summary['gt']} Pred={summary['pred']} TP={summary['tp']} "
                 f"FP={summary['fp']} FN={summary['fn']}")
    lines.append(f"precision={summary['precision']:.4f} recall={summary['recall']:.4f} "
                 f"f1={summary['f1']:.4f}")
    lines.append(f"miss_rate ={format_pct(summary['miss_rate'])} (budget {format_pct(MAX_MISS_RATE)})")
    lines.append(f"false_rate={format_pct(summary['false_rate'])} (target {format_pct(TARGET_FALSE_RATE)})")
    lines.append(f"score(0.6/0.4)   = {summary['score']:.4f}")
    lines.append(f"target_score(0.25/0.75) = {tscore:.4f}")
    lines.append(f"quality_gate     : promote_ok={quality_gate['promote_ok']} "
                 f"reasons={quality_gate['reasons'] or '-'}")
    lines.append("")
    lines.append("---- Full-plan negatives ----")
    lines.append(f"distractor_fp={distractor_fp_total} hit_images={distractor_hit_images} "
                 f"prompts_total={distractor_prompt_sum}")
    lines.append("")
    lines.append("---- Per-class ----")
    lines.append(f"{'class':<40} {'GT':>5} {'Pred':>5} {'TP':>5} {'FP':>4} {'FN':>4} "
                 f"{'miss':>7} {'false':>7} {'thr':>5}")
    for cid in sorted(per_class_acc.keys()):
        st = per_class_acc[cid]
        if st["gt"] == 0 and st["pred"] == 0:
            continue
        name = display_name(cats.get(cid, str(cid)), translation)
        thr = thr_by_cat.get(cid, name_thr.get(str(cats.get(cid, "")).strip().lower(),
                                               args.default_threshold))
        c_miss = st["fn"] / max(st["gt"], 1)
        c_false = st["fp"] / max(st["gt"], 1)
        lines.append(f"{name:<40} {st['gt']:>5} {st['pred']:>5} {st['tp']:>5} {st['fp']:>4} "
                     f"{st['fn']:>4} {format_pct(c_miss):>7} {format_pct(c_false):>7} {thr:>5.2f}")
    lines.append("")
    lines.append("---- Per-image mismatches ----")
    n_bad = 0
    for row in per_image_rows:
        if row["ok"]:
            continue
        n_bad += 1
        lines.append(f"[{row['image_id']}] {row['file_name']} miss={row['miss']} "
                     f"false={row['false']} distractor_fp={row['distractor_fp']}")
    if n_bad == 0:
        lines.append("(all images ok)")
    report = "\n".join(lines)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(args.json_output) if args.json_output else out_path.with_suffix(".json")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "meta": {
                "mode": "replay",
                "cache_dir": str(cache_dir),
                "cache_meta": meta,
                "effective_negatives": eff_k,
                "dump_negatives": dump_k,
                "thresholds": str(thr_path),
                "default_threshold": args.default_threshold,
                "mask_nms": use_mask_nms,
                "gate_enabled": gate_enabled,
                "allow_maskless_boxes": bool(args.allow_maskless_boxes),
                "quality_gate": quality_gate,
                "target_score": tscore,
                "distractor_fp": distractor_fp_total,
                "distractor_hit_images": distractor_hit_images,
                "distractor_prompts_total": distractor_prompt_sum,
            },
            "summary": summary,
            "per_class": {str(k): v for k, v in per_class_acc.items()},
            "per_image": per_image_rows,
        }, f, ensure_ascii=False, indent=2)

    print(report)
    print(f"\n[OUT] report: {out_path}")
    print(f"[OUT] json  : {json_path}")

    # ---- 对拍：与真引擎基线逐图比对 ----
    if args.compare:
        cmp_path = Path(args.compare)
        if not cmp_path.is_file():
            print(f"[ERR] 对拍基线不存在: {cmp_path}")
            return 1
        with open(cmp_path, encoding="utf-8") as f:
            base = json.load(f)
        base_rows = {int(r["image_id"]): r for r in base.get("per_image", [])}
        replay_rows = {int(r["image_id"]): r for r in per_image_rows}
        diffs: list[str] = []
        only_base = sorted(set(base_rows) - set(replay_rows))
        only_replay = sorted(set(replay_rows) - set(base_rows))
        for iid in sorted(set(base_rows) & set(replay_rows)):
            b, r = base_rows[iid], replay_rows[iid]
            if int(b["miss"]) != int(r["miss"]) or int(b["false"]) != int(r["false"]) \
                    or bool(b["ok"]) != bool(r["ok"]):
                diffs.append(f"[{iid}] {r.get('file_name', '')} "
                             f"base(miss={b['miss']},false={b['false']},ok={b['ok']}) vs "
                             f"replay(miss={r['miss']},false={r['false']},ok={r['ok']})")
        bs = base.get("summary", {})
        print("\n" + "=" * 60)
        print(f"---- 对拍 vs {cmp_path.name} ----")
        print(f"基线   : miss={format_pct(float(bs.get('miss_rate', 0)))} "
              f"false={format_pct(float(bs.get('false_rate', 0)))} "
              f"img_ok={bs.get('image_ok')}/{bs.get('images')}")
        print(f"回放   : miss={format_pct(summary['miss_rate'])} "
              f"false={format_pct(summary['false_rate'])} "
              f"img_ok={summary['image_ok']}/{summary['images']}")
        if only_base:
            print(f"[WARN] 仅基线有的图 {len(only_base)}: {only_base[:10]}")
        if only_replay:
            print(f"[WARN] 仅回放有的图 {len(only_replay)}: {only_replay[:10]}")
        if diffs:
            print(f"[FAIL] 逐图 diff {len(diffs)} 条：")
            for d in diffs[:50]:
                print("  " + d)
            if len(diffs) > 50:
                print(f"  ... {len(diffs) - 50} more")
            return 2
        print(f"[PASS] 逐图 miss/false/ok diff = 0（共 {len(set(base_rows) & set(replay_rows))} 图）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
