"""
dump_candidates.py — L1 候选缓存采集（一次低阈值全量推理，供 replay_eval.py 离线回放）
====================================================================================
目的：把「模型推理」与「阈值评测」解耦。用与 eval_golden_v8.py 完全一致的
负采样/图像解析/提示词构造，对每图跑一次低阈值推理，把全部候选检测
（prompt、score、box、mask RLE、面积占比）落盘为 JSONL 缓存。
之后调阈值只需跑 replay_eval.py（纯 CPU 回放），不再碰模型。

采集口径（关键，决定回放一致性）：
  - internal_confidence = --dump-confidence（默认 0.05，与生产验证一致）。
    模型侧只出 score >= dump_confidence 的候选 → **回放阈值必须 >= dump_confidence**。
  - 采集期关闭存在性门控（presence_gate）与按类阈值（class_thresholds 清空，
    global_threshold=dump_confidence），拿到的是生产口径的严格超集；
    门控与按类阈值在回放期补算（门控公式 max_score < max(cls_thr, gate) 只依赖
    候选分数，可精确回放）。
  - **存 ⑥ 合并 NMS 之前的候选**（采集期把 sam3_gradio_inference.
    nms_filter_multiprompt_detections 临时替换为恒等函数）：NMS 的输入集与阈值耦合
    ——低分候选可能被「高分异类候选」跨类压制，而后者在高阈值下会先被滤掉；
    若存 NMS 后结果，高阈值回放会系统性少检。回放期由 replay_eval 重新执行 ⑥。
  - **存面积过滤之前的候选**（采集期 min_mask_area_ratio 置 0，缓存仍记录真实
    面积占比 a；回放期按 meta 中的生产 min_ratio 补过滤）：否则门控 max_score
    缺少被面积过滤的最高分候选，与引擎（门控在面积过滤之前、用原始分数最大值）
    不一致。
  - 关闭滑窗补检（tile_refine=False）：tile 依赖二次推理，不可回放。
    最终选定的阈值配置仍需用真引擎（开 tile）复核。
  - mask 以 resized 图尺寸 (rh, rw) 存 COCO RLE（NEAREST 缩放，与
    sam3_gradio_inference.mask_to_bool_hw 的缩放路径逐像素一致）。
  - 候选按 prompt 分组、组内按引擎产出顺序保存（保序 → NMS 平票行为与真引擎一致）；
    --max-cands-per-prompt 只保留每组前 N 个（引擎产出按分数降序，截断尾部
    低分候选不影响任何 thr >= dump_confidence 的回放结果）。

输出目录结构：
  <output-dir>/candidates.jsonl   每行一图：{image_id, file_name, width, height,
                                     prompts, distractors, candidates: {prompt: [...]}}
  <output-dir>/meta.json          采集参数 + 引擎配置（回放期一致性校验用）

用法（与 eval_golden_v8 的 --no-tile-refine 基线同参）：
  python dump_candidates.py \
    --val-data-dir <验证数据目录> --weights <lora.pt> \
    --config examples/configs/full_lora_npu.yaml \
    --full-plan-negatives 8 --seed 42 \
    --output-dir E:/sam3_train/log/golden_0917/cache_k8
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inference_engine import (  # noqa: E402
    DEFAULT_BASE_CHECKPOINT,
    DEFAULT_BPE_PATH,
    DEFAULT_TILE_MIN_THRESHOLD,
    DEFAULT_TOOL_MAPPING,
    DEFAULT_TRANSLATION,
    Sam3InferenceEngine,
    _encode_mask_rle,
    _limit_image_max_side,
)
# 注意：必须在 inference_engine 之后导入（其导入副作用 _ensure_sys_path 会把 sam3
# 包路径加入 sys.path）。采集期临时短路其 NMS（见 main 中的恒等替换）。
import sam3_gradio_inference as _sgi  # noqa: E402
from zh_en_prompt_map import (  # noqa: E402
    build_zh_to_en,
    format_unmapped_error,
    map_coco_categories,
)
# 复用生产评测脚本的全部数据口径（负采样 / 标注解析 / 提示词构造）
from eval_golden_v8 import (  # noqa: E402
    load_always_priority_negatives,
    load_coco_meta,
    load_exclude_from_negatives,
    load_hard_negative_groups,
    load_prompts_per_image_from_ann,
    load_translation,
    resolve_annotations_file,
    resolve_image_path,
    sample_absent_prompts,
    translation_prompt_pool,
)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **kwargs):
        return it

TZ_CN = timezone(timedelta(hours=8))


def _mask_area_ratio(mask, height: int, width: int) -> float:
    """与 inference_engine._passes_min_mask_area 完全同式的面积占比（阈值无关，可预计算）。"""
    if mask is None:
        return 1.0  # mask=None 视为通过（与 _passes_min_mask_area 一致）
    m = mask
    if hasattr(m, "detach"):  # torch.Tensor
        m = m.detach().cpu().numpy()
    m = np.asarray(m)
    if m.dtype in (np.float32, np.float64):
        m = m > 0.5
    else:
        m = m.astype(bool)
    if m.ndim > 2:
        m = np.squeeze(m)
    if m.ndim != 2:
        return 1.0
    total = float(height * width)
    if total <= 0:
        return 1.0
    return float(m.sum()) / total


def _mask_to_rle_json(mask, rh: int, rw: int) -> dict | None:
    """mask → 可 JSON 序列化的 COCO RLE（尺寸对齐 (rh, rw)，NEAREST）。"""
    rle = _encode_mask_rle(mask, (rh, rw))
    if rle is None:
        return None
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": counts}


def main() -> int:
    parser = argparse.ArgumentParser(description="SAM3 候选缓存采集（L1，供离线阈值回放）")
    parser.add_argument("--val-data-dir", type=str, required=True)
    parser.add_argument("--annotations-file", type=str, default="")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--config", type=str,
                        default=str(_ROOT / "examples" / "configs" / "full_lora_npu.yaml"))
    parser.add_argument("--base-checkpoint", type=str, default=DEFAULT_BASE_CHECKPOINT)
    parser.add_argument("--bpe-path", type=str, default=DEFAULT_BPE_PATH)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--use-base-model", action="store_true")
    parser.add_argument("--translation", type=str, default=DEFAULT_TRANSLATION)
    parser.add_argument("--tool-mapping", type=str, default=DEFAULT_TOOL_MAPPING)
    parser.add_argument("--zh-to-en", type=str, default="auto", choices=("auto", "on", "off"))
    parser.add_argument("--inference-config", type=str, default=None,
                        help="后处理配置 YAML（默认与引擎一致 examples/configs/gradio_inference.yaml）")
    parser.add_argument("--max-image-side", type=int, default=None)
    # ---- 采集口径 ----
    parser.add_argument("--dump-confidence", type=float, default=0.05,
                        help="模型侧低阈值 = 采集下界；回放阈值必须 >= 该值（默认 0.05 与生产一致）")
    parser.add_argument("--no-masks", action="store_true",
                        help="不存 mask RLE（缓存极小，但回放只能走 --box-nms 框 NMS 通道）")
    parser.add_argument("--max-cands-per-prompt", type=int, default=100,
                        help="每图每 prompt 最多保留的候选数（0=不限制；截断低分尾部，回放无损）")
    # ---- 负采样（与 eval_golden_v8 完全同参）----
    parser.add_argument("--full-plan-negatives", type=int, default=8,
                        help="每图缺席负类数 K（一个缓存只对应一个 K）")
    parser.add_argument("--full-plan-pool-from-annotations", action="store_true")
    parser.add_argument("--seed", "--full-plan-seed", type=int, default=42, dest="full_plan_seed")
    parser.add_argument("--always-priority-negatives", type=str,
                        default=str(_ROOT / "examples" / "configs" / "always_priority_negatives.yaml"))
    parser.add_argument("--hard-negative-groups", type=str,
                        default=str(_ROOT / "examples" / "configs" / "hard_negative_groups.yaml"))
    parser.add_argument("--exclude-from-negatives", type=str,
                        default=str(_ROOT / "examples" / "configs" / "exclude_from_negatives.yaml"),
                        help="不参与负采样（缺席类 distractor）的名单 YAML；与训练侧/eval_golden_v8 同一份配置")
    parser.add_argument("--always-priority-weight", type=float, default=3.0)
    parser.add_argument("--hard-negative-weight", type=float, default=3.0)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    val_dir = Path(args.val_data_dir)
    ann_file = resolve_annotations_file(val_dir, args.annotations_file or None)
    if not ann_file.is_file():
        print(f"[ERR] 找不到验证标注文件: {ann_file}")
        return 1
    if not args.use_base_model and not Path(args.weights).is_file():
        print(f"[ERR] 权重不存在: {args.weights}")
        return 1

    # ---- COCO 元数据 + 中文类名映射（与 eval_golden_v8 相同）----
    _, categories, images, _gt = load_coco_meta(val_dir, ann_file)
    zh_pack = build_zh_to_en(Path(args.translation), Path(args.tool_mapping))
    categories, zh_info = map_coco_categories(categories, zh_pack["zh_to_en"], mode=args.zh_to_en)
    if zh_info.get("unmapped"):
        print(format_unmapped_error(zh_info["unmapped"], zh_pack["skip_plan_names"]))
        return 1
    prompts_per_image = load_prompts_per_image_from_ann(ann_file, categories)
    translation = load_translation(Path(args.translation))

    # ---- 负类池（与 eval_golden_v8 相同）----
    plan_n = max(0, int(args.full_plan_negatives))
    if plan_n > 0 and args.full_plan_pool_from_annotations:
        pool = list(dict.fromkeys(str(n).strip().lower() for n in categories.values() if str(n).strip()))
        pool_src = f"annotations:{ann_file.name}"
    else:
        pool = translation_prompt_pool(translation) if plan_n > 0 else []
        pool_src = "translation.yaml"
    # ---- exclude_from_negatives：无论权重如何，一律不抽作负 query（正样本 query 不受影响）----
    exclude_neg = load_exclude_from_negatives(Path(args.exclude_from_negatives))
    n_excluded = 0
    if plan_n > 0 and exclude_neg:
        _before = len(pool)
        pool = [p for p in pool if str(p).strip().lower() not in exclude_neg]
        n_excluded = _before - len(pool)
        print(f"[exclude_from_negatives] 名单 {len(exclude_neg)} 项 | "
              f"池剔除 {n_excluded} 类 ({_before} -> {len(pool)}) | "
              f"来源 {args.exclude_from_negatives}")
    if plan_n > 0 and not pool:
        print("[ERR] 负类池为空")
        return 1
    always_priority: set[str] = set()
    hard_groups: list[set[str]] = []
    if plan_n > 0:
        always_priority = load_always_priority_negatives(Path(args.always_priority_negatives))
        hard_groups = load_hard_negative_groups(Path(args.hard_negative_groups))
        pool_set = {str(p).strip().lower() for p in pool}
        always_priority = {p for p in always_priority if p in pool_set}
        hard_groups = [g & pool_set for g in hard_groups]
        hard_groups = [g for g in hard_groups if len(g) >= 2]

    # ---- 引擎：采集口径 = 关 gate / 关 tile / 无按类阈值 / 低阈值 ----
    engine = Sam3InferenceEngine(
        device=args.device,
        base_checkpoint=args.base_checkpoint,
        bpe_path=args.bpe_path,
        lora_config=None if args.use_base_model else args.config,
        lora_weights=None if args.use_base_model else args.weights,
        use_base_model=args.use_base_model,
        class_thresholds_file=None,          # 不加载按类阈值（全部回退 global）
        inference_config_file=args.inference_config,
        translation_file=args.translation,
        tool_mapping_file=args.tool_mapping,
        tile_min_threshold=DEFAULT_TILE_MIN_THRESHOLD,
        tile_refine_enabled=False,           # 采集/回放不支持 tile
    )
    engine.class_thresholds = {}             # 双保险：resolve_threshold 全部回退 global
    engine.class_thresholds_raw = {}
    gate_enabled_cfg = bool(engine.presence_gate_enabled)
    gate_thr_cfg = float(engine.presence_gate_threshold)
    engine.presence_gate_enabled = False     # 采集期关门控，回放期补算
    if args.max_image_side is not None:
        engine.max_image_side = int(args.max_image_side)
    min_ratio = float(engine.min_mask_area_ratio)   # 先记生产值 → meta（回放期补过滤）
    engine.min_mask_area_ratio = 0.0        # 采集期不做面积过滤（缓存记真实 a，回放补算）
    dump_conf = float(args.dump_confidence)

    print(f"Device: {engine.device} | dump_confidence={dump_conf} | gate采集=off(生产配置 "
          f"enabled={gate_enabled_cfg} thr={gate_thr_cfg}) | tile=off | "
          f"max_side={engine.max_image_side} | masks={'off' if args.no_masks else 'on'} | "
          f"min_mask_area_ratio={min_ratio}(采集期不过滤,回放期补算)")
    print(f"Val: {val_dir} | ann={ann_file.name} | images={len(images)} | K={plan_n} "
          f"seed={args.full_plan_seed} pool={len(pool)} ({pool_src})")

    image_ids = sorted(images.keys())
    if args.num_samples is not None:
        image_ids = image_ids[: args.num_samples]
        print(f"[INFO] 限制样本数: {args.num_samples}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "candidates.jsonl"
    meta_path = out_dir / "meta.json"

    n_img = 0
    n_cand = 0

    # ---- 采集口径核心：短路 ⑥ 合并 NMS，直接拿 ④ 之后的全部候选 ----
    # NMS 输入集与阈值耦合（低分候选可被高分异类候选压制，后者在高阈值下先被滤掉），
    # 存 NMS 后结果会导致高阈值回放系统性少检（对拍实测：K=1 时 384 张干净图中
    # 24 张回放少检）。回放期由 replay_eval.py 用生产同一函数重新执行 ⑥。
    # inference_engine 以 `_gi.nms_filter_multiprompt_detections` 模块属性方式调用，
    # 替换模块属性即可短路；本进程一次性使用，循环后还原。
    _orig_nms_filter = _sgi.nms_filter_multiprompt_detections

    def _identity_nms(dets, *a, **kw):
        return list(dets)

    _sgi.nms_filter_multiprompt_detections = _identity_nms
    try:
        with open(jsonl_path, "w", encoding="utf-8") as fout:
            for image_id in tqdm(image_ids, desc=f"dump K={plan_n}"):
                img_info = images[image_id]
                file_name = img_info["file_name"]
                img_path = resolve_image_path(val_dir, file_name)
                if img_path is None:
                    print(f"[WARN] 跳过缺失图片: {file_name}")
                    continue
                gt_prompts = list(prompts_per_image.get(image_id, []))
                if not gt_prompts:
                    continue
                distractors = sample_absent_prompts(
                    pool, gt_prompts, plan_n,
                    seed=args.full_plan_seed, image_id=image_id,
                    always_priority=always_priority, hard_negative_groups=hard_groups,
                    always_priority_weight=args.always_priority_weight,
                    hard_negative_weight=args.hard_negative_weight,
                )
                prompts = list(dict.fromkeys([*gt_prompts, *distractors]))

                original = Image.open(img_path).convert("RGB")
                dets, _tile, _trace = engine.infer_image(
                    original, prompts,
                    global_threshold=dump_conf,
                    internal_confidence=dump_conf,
                    tile_refine=False,
                    use_mask_nms=True,          # NMS 已被恒等短路，仅取 ④ 后候选
                    allow_maskless_boxes=False,
                )
                # resized 尺寸（与引擎 ① 缩图口径一致）
                rw, rh = _limit_image_max_side(original, engine.max_image_side).size

                by_prompt: dict[str, list] = {}
                for d in dets:
                    p = str(d["prompt"])
                    mask = d.get("mask")
                    ratio = _mask_area_ratio(mask, rh, rw)
                    item = {
                        "s": float(d["score"]),
                        "b": [float(x) for x in np.asarray(d["box"], dtype=np.float64).reshape(-1)[:4]],
                        "a": ratio,                   # 真实面积占比（采集期不过滤，回放补算）
                        "m": None if args.no_masks else _mask_to_rle_json(mask, rh, rw),
                    }
                    by_prompt.setdefault(p, []).append(item)
                cap = int(args.max_cands_per_prompt)
                if cap > 0:
                    by_prompt = {p: lst[:cap] for p, lst in by_prompt.items()}
                n_cand += sum(len(v) for v in by_prompt.values())

                rec = {
                    "image_id": int(image_id),
                    "file_name": file_name,
                    "width": int(rw),
                    "height": int(rh),
                    "prompts": prompts,
                    "distractors": distractors,
                    "candidates": by_prompt,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_img += 1
    finally:
        _sgi.nms_filter_multiprompt_detections = _orig_nms_filter

    meta = {
        "created_at": datetime.now(TZ_CN).isoformat(timespec="seconds"),
        "script": "dump_candidates.py",
        "val_data_dir": str(val_dir),
        "annotations_file": str(ann_file),
        "weights": "BASE" if args.use_base_model else str(args.weights),
        "lora_config": None if args.use_base_model else str(args.config),
        "device": str(engine.device),
        "dump_confidence": dump_conf,
        "replay_min_threshold": dump_conf,   # 回放阈值下界
        # 候选阶段标记（回放期校验）：pre_nms=⑥ 合并 NMS 之前；pre_area=面积过滤之前
        # （真实 a 已记录，回放按 min_mask_area_ratio 补过滤）。旧缓存缺这两个字段。
        "nms_stage": "pre_nms",
        "area_stage": "pre_area",
        "masks": not args.no_masks,
        "max_cands_per_prompt": int(args.max_cands_per_prompt),
        "max_image_side": int(engine.max_image_side),
        # 引擎后处理配置（回放期直接引用，保证 NMS/门控参数一致）
        "presence_gate_enabled": gate_enabled_cfg,
        "presence_gate_threshold": gate_thr_cfg,
        "min_mask_area_ratio": min_ratio,
        "nms_iou": float(engine.nms_iou),
        "max_detections": int(engine.max_detections),
        "cross_class_box_iou": float(engine.cross_class_box_iou),
        "nms_mask_max_side": int(engine.nms_mask_max_side),
        "inference_config_path": str(engine.config.get("_config_path", "")),
        # 负采样参数（复现 prompts 构造）
        "full_plan_negatives": plan_n,
        "full_plan_seed": int(args.full_plan_seed),
        "full_plan_pool_size": len(pool),
        "full_plan_pool_source": pool_src,
        # exclude_from_negatives 溯源（名单/剔除数；名单外的类才可能被抽为 distractor）
        "exclude_from_negatives_path": str(args.exclude_from_negatives),
        "exclude_from_negatives_n": len(exclude_neg),
        "exclude_from_negatives_removed": n_excluded,
        "zh_to_en_mode": args.zh_to_en,
        "images": n_img,
        "candidates": n_cand,
        "tile_refine": False,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] images={n_img} candidates={n_cand}")
    print(f"[OUT] {jsonl_path}")
    print(f"[OUT] {meta_path}")
    print("下一步: python replay_eval.py --cache-dir <output-dir> --thresholds <thr.json> "
          "--box-nms  # 或去掉 --box-nms 走掩码 NMS（需缓存含 mask）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
