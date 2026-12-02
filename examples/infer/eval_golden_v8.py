"""
eval_golden_v8.py — SAM3 v8 验证评测入口（计数评测，部署口径）
================================================================
复用 inference_engine.Sam3InferenceEngine（与对外 API 服务同一推理引擎），
功能对齐主线 scripts/eval_golden_validate_style.py（run_eval_e3_vs_npu_out0908_k8.sh 口径）：

  - COCO 验证集（默认 _annotations.coco.json），中文类名经 map_coco_categories 转英文
  - 每图 prompt = GT 正类 + full-plan 负类（默认 K=1 与 K=8 各跑一轮，seed=42，
    RNG=(seed*1_000_003+image_id)&0xFFFFFFFF，always_priority/hard_groups ×3.0 加权无放回）
  - 同 seed 下小 K 的抽样结果是大 K 的前缀，两份报告可直接对比
  - 缺席负类分配负 category id（ensure_prompt_category_ids），FP 计入计数
  - 计数评测：FN=max(0,GT-Pred)、FP=max(0,Pred-GT)、TP=GT-FN
  - summarize_run：miss_rate/false_rate/score(1-0.6*miss-0.4*false)/image_success_rate
  - 质量门禁 evaluate_quality_gate：漏检≤5% 且 错检≤1% 才 promote_ok
  - target_score（调参口径 0.25/0.75）一并输出

用法：
  python eval_golden_v8.py \
    --val-data-dir <验证数据目录> \
    --weights <lora_weights.pt> \
    --config examples/configs/full_lora_npu.yaml \
    --thresholds examples/thresholds/class_thresholds_unified_k1k8.json \
    --full-plan-negatives 1 8 --seed 42 \
    --output docs/eval_golden_v8.log

  多个 K 时每个 K 各出一份报告（文件名主干追加 _k<N>）：
    docs/eval_golden_v8_k1.log / .json 与 docs/eval_golden_v8_k8.log / .json
  只传一个 K（如 --full-plan-negatives 8）时保持原文件名，兼容既有脚本。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

_HERE = Path(__file__).resolve().parent   # examples/infer
_ROOT = _HERE.parent.parent               # 包根（examples/docs）
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inference_engine import (  # noqa: E402
    DEFAULT_BPE_PATH,
    DEFAULT_BASE_CHECKPOINT,
    DEFAULT_CLASS_THRESHOLDS,
    DEFAULT_TILE_MIN_THRESHOLD,
    DEFAULT_TOOL_MAPPING,
    DEFAULT_TRANSLATION,
    Sam3InferenceEngine,
)
from zh_en_prompt_map import (  # noqa: E402
    build_zh_to_en,
    format_unmapped_error,
    map_coco_categories,
)

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **kwargs):
        return it

TZ_CN = timezone(timedelta(hours=8))

# ---- 计数评测权重（主线 eval_golden_validate_style.py 口径）----
MISS_WEIGHT = 0.6
FALSE_WEIGHT = 0.4

# ---- 质量门禁（主线 quality_targets.py）----
TARGET_FALSE_RATE = 0.01
MAX_MISS_RATE = 0.05
TUNE_MISS_WEIGHT = 0.25
TUNE_FALSE_WEIGHT = 0.75


# ============================================================
# 阈值 / 翻译辅助（复刻主线）
# ============================================================
def load_name_thresholds(path: Path) -> dict[str, float]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, float] = {}
    for k, v in raw.items():
        if str(k).startswith("_"):
            continue
        try:
            thr = float(v)
        except (TypeError, ValueError):
            continue
        if 0.0 <= thr <= 1.0:
            out[str(k).strip().lower()] = thr
    return out


def build_id_thresholds(
    categories: dict[int, str],
    name_thresholds: dict[str, float],
    fill_value: float,
) -> dict[int, float]:
    out: dict[int, float] = {}
    for cid, name in categories.items():
        key = str(name).strip().lower()
        out[int(cid)] = float(name_thresholds.get(key, fill_value))
    return out


def load_translation(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        return {}
    return {str(k).strip().lower(): str(v).strip() for k, v in data.items() if str(k).strip()}


def translation_prompt_pool(translation: dict[str, str]) -> list[str]:
    """稳定顺序的英文 prompt 池（translation.yaml 键）。"""
    return list(translation.keys())


def display_name(prompt: str, translation: dict[str, str]) -> str:
    key = str(prompt).strip().lower()
    return translation.get(key, str(prompt).strip())


# ============================================================
# full-plan 负采样（复刻主线 tune_class_thresholds.py）
# ============================================================
def sample_absent_prompts(
    pool: list[str],
    present_prompts: list[str] | set[str],
    n: int,
    *,
    seed: int,
    image_id: int,
    always_priority: set[str] | None = None,
    hard_negative_groups: list[set[str]] | None = None,
    always_priority_weight: float = 3.0,
    hard_negative_weight: float = 3.0,
) -> list[str]:
    """从 pool 中抽取 n 个不在本图 present 里的类；每图独立 RNG，加权无放回。"""
    if n <= 0:
        return []
    present = {str(p).strip().lower() for p in present_prompts if str(p).strip()}
    candidates = [str(p).strip().lower() for p in pool if str(p).strip().lower() not in present]
    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        return []
    rng = random.Random((int(seed) * 1_000_003 + int(image_id)) & 0xFFFFFFFF)
    if n >= len(candidates):
        return list(candidates)

    pri = {str(x).strip().lower() for x in (always_priority or set()) if str(x).strip()}
    groups = hard_negative_groups or []
    apw = max(float(always_priority_weight), 1e-6)
    hnw = max(float(hard_negative_weight), 1e-6)

    triggered_groups: list[set[str]] = []
    for g in groups:
        g_norm = {str(x).strip().lower() for x in g if str(x).strip()}
        if present & g_norm:
            triggered_groups.append(g_norm)

    weights: list[float] = []
    for key in candidates:
        w = 1.0
        if key in pri:
            w *= apw
        if any(key in g for g in triggered_groups):
            w *= hnw
        weights.append(w)

    return _weighted_sample_without_replacement(rng, candidates, weights, n)


def _weighted_sample_without_replacement(
    rng: random.Random,
    items: list[str],
    weights: list[float],
    k: int,
) -> list[str]:
    chosen: list[str] = []
    pool_items = list(items)
    pool_w = [max(float(w), 0.0) for w in weights]
    for _ in range(min(k, len(pool_items))):
        total = sum(pool_w)
        if total <= 0:
            idx = rng.randrange(len(pool_items))
        else:
            idx = rng.choices(range(len(pool_items)), weights=pool_w, k=1)[0]
        chosen.append(pool_items.pop(idx))
        pool_w.pop(idx)
    return chosen


def load_always_priority_negatives(path: Path | None) -> set[str]:
    if path is None or not Path(path).is_file():
        return set()
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    items = data.get("always_priority") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return set()
    return {str(x).strip().lower() for x in items if str(x).strip()}


def load_exclude_from_negatives(path: Path | None) -> set[str]:
    """不参与负采样（缺席类 distractor）的名单；与训练侧 neg_query_sampling 同一格式。"""
    if path is None or not Path(path).is_file():
        return set()
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    items = data.get("exclude_from_negatives") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return set()
    return {str(x).strip().lower() for x in items if str(x).strip()}


def load_hard_negative_groups(path: Path | None) -> list[set[str]]:
    if path is None or not Path(path).is_file():
        return []
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    groups = data.get("groups") if isinstance(data, dict) else None
    if not isinstance(groups, dict):
        return []
    out: list[set[str]] = []
    for _name, members in groups.items():
        if not isinstance(members, list):
            continue
        s = {str(x).strip().lower() for x in members if str(x).strip()}
        if len(s) >= 2:
            out.append(s)
    return out


def ensure_prompt_category_ids(
    prompts: list[str],
    prompt_to_cat: dict[str, int],
    categories: dict[int, str],
    next_synth_id: int,
) -> int:
    """缺席 prompt 分配递减负 category id，便于 FP 计入计数。"""
    for prompt in prompts:
        key = str(prompt).strip().lower()
        if not key or key in prompt_to_cat:
            continue
        prompt_to_cat[key] = int(next_synth_id)
        categories[int(next_synth_id)] = key
        next_synth_id -= 1
    return next_synth_id


# ============================================================
# COCO 验证集加载（复刻主线）
# ============================================================
def resolve_image_path(val_dir: Path, file_name: str) -> Path | None:
    """解析验证图路径；中文文件名乱码时按 __数字.后缀 对齐。"""
    direct = val_dir / file_name
    if direct.is_file():
        return direct
    m = re.search(r"(__\d+\.(?:jpg|jpeg|png))$", file_name, re.I)
    if not m:
        return None
    key = m.group(1).lower()
    for p in val_dir.iterdir():
        if not p.is_file():
            continue
        m2 = re.search(r"(__\d+\.(?:jpg|jpeg|png))$", p.name, re.I)
        if m2 and m2.group(1).lower() == key:
            return p
    return None


def resolve_annotations_file(val_data_dir: Path, annotations_file: str | None = None) -> Path:
    if annotations_file:
        p = Path(annotations_file)
        if not p.is_file():
            p = val_data_dir / annotations_file
        return p
    return val_data_dir / "_annotations.coco.json"


def load_coco_meta(
    val_data_dir: Path,
    annotations_file: str | Path | None = None,
) -> tuple[dict, dict[int, str], dict[int, dict], dict[int, dict[int, int]]]:
    ann_file = resolve_annotations_file(val_data_dir, str(annotations_file) if annotations_file else None)
    with open(ann_file, encoding="utf-8") as f:
        coco = json.load(f)
    categories = {int(c["id"]): str(c["name"]) for c in coco["categories"]}
    images = {int(im["id"]): im for im in coco["images"]}
    gt_counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for ann in coco["annotations"]:
        gt_counts[int(ann["image_id"])][int(ann["category_id"])] += 1
    gt_counts = {iid: dict(per) for iid, per in gt_counts.items()}
    return coco, categories, images, gt_counts


def load_prompts_per_image_from_ann(
    ann_file: Path,
    categories: dict[int, str],
) -> dict[int, list[str]]:
    with open(ann_file, encoding="utf-8") as f:
        data = json.load(f)
    img_to_cats: dict[int, set[int]] = defaultdict(set)
    for ann in data["annotations"]:
        img_to_cats[int(ann["image_id"])].add(int(ann["category_id"]))
    out: dict[int, list[str]] = {}
    for image_id, cat_ids in img_to_cats.items():
        prompts = [categories[cid].strip().lower() for cid in sorted(cat_ids) if cid in categories]
        out[image_id] = list(dict.fromkeys(prompts))
    return out


# ============================================================
# 计数评测（复刻主线）
# ============================================================
def count_preds_by_cat(
    detections: list[dict],
    prompt_to_cat: dict[str, int],
) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for det in detections:
        prompt = str(det["prompt"]).strip().lower()
        cat_id = prompt_to_cat.get(prompt)
        if cat_id is None:
            continue
        counts[int(cat_id)] += 1
    return dict(counts)


def accumulate_count_metrics(
    gt_by_cat: dict[int, int],
    pred_by_cat: dict[int, int],
) -> tuple[dict[int, dict[str, int]], int, int]:
    """按类计数：FN=max(0,GT-Pred), FP=max(0,Pred-GT), TP=GT-FN。"""
    per: dict[int, dict[str, int]] = {}
    img_miss = 0
    img_false = 0
    for cid in set(gt_by_cat) | set(pred_by_cat):
        gt = int(gt_by_cat.get(cid, 0))
        pred = int(pred_by_cat.get(cid, 0))
        if gt == 0 and pred == 0:
            continue
        miss = max(0, gt - pred)
        false = max(0, pred - gt)
        tp = gt - miss
        per[cid] = {"gt": gt, "pred": pred, "tp": tp, "fp": false, "fn": miss}
        img_miss += miss
        img_false += false
    return per, img_miss, img_false


def summarize_run(
    per_class_acc: dict[int, dict[str, int]],
    image_ok: int,
    image_total: int,
) -> dict:
    gt = sum(v["gt"] for v in per_class_acc.values())
    pred = sum(v["pred"] for v in per_class_acc.values())
    tp = sum(v["tp"] for v in per_class_acc.values())
    fp = sum(v["fp"] for v in per_class_acc.values())
    fn = sum(v["fn"] for v in per_class_acc.values())
    miss_rate = fn / max(gt, 1)
    false_rate = fp / max(gt, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if precision + recall <= 0 else 2 * precision * recall / (precision + recall)
    score = 1.0 - MISS_WEIGHT * miss_rate - FALSE_WEIGHT * false_rate
    image_success_rate = image_ok / max(image_total, 1)
    return {
        "gt": gt,
        "pred": pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "miss_rate": miss_rate,
        "false_rate": false_rate,
        "score": score,
        "images": image_total,
        "image_ok": image_ok,
        "image_mismatch": image_total - image_ok,
        "image_success_rate": image_success_rate,
    }


# ============================================================
# 质量门禁（复刻主线 quality_targets.py）
# ============================================================
def miss_feasible(miss_rate: float, max_miss: float = MAX_MISS_RATE) -> bool:
    return float(miss_rate) <= float(max_miss) + 1e-12


def false_on_target(false_rate: float, target_false: float = TARGET_FALSE_RATE) -> bool:
    return float(false_rate) <= float(target_false) + 1e-12


def target_score(
    miss_rate: float,
    false_rate: float,
    *,
    miss_weight: float = TUNE_MISS_WEIGHT,
    false_weight: float = TUNE_FALSE_WEIGHT,
) -> float:
    return 1.0 - float(miss_weight) * float(miss_rate) - float(false_weight) * float(false_rate)


def evaluate_quality_gate(
    miss_rate: float,
    false_rate: float,
    *,
    max_miss: float = MAX_MISS_RATE,
    target_false: float = TARGET_FALSE_RATE,
    base_miss: float | None = None,
    base_false: float | None = None,
) -> dict:
    """绝对门禁：漏检≤5% 且 错检≤1% 才晋级。"""
    reasons: list[str] = []
    if not miss_feasible(miss_rate, max_miss):
        reasons.append("miss_over_budget")
    if not false_on_target(false_rate, target_false):
        reasons.append("false_over_target")
    if base_false is not None and float(false_rate) > float(base_false) + 1e-9:
        reasons.append("false_worse_than_base")
    if base_miss is not None and float(miss_rate) > max(float(max_miss), float(base_miss)) + 1e-9:
        reasons.append("miss_worse_than_budget")
    return {
        "promote_ok": not reasons,
        "reasons": reasons,
        "max_miss_rate": float(max_miss),
        "target_false_rate": float(target_false),
        "miss_rate": float(miss_rate),
        "false_rate": float(false_rate),
    }


def format_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


# ============================================================
# 单轮评测（一个 K 值 = 一次完整遍历，每图一次推理）
# ============================================================
def run_negative_plan(
    plan_n: int,
    *,
    engine,
    args,
    image_ids: list[int],
    images: dict[int, dict],
    val_dir: Path,
    prompts_per_image: dict[int, list[str]],
    gt_counts: dict[int, dict[int, int]],
    categories: dict[int, str],
    prompt_to_cat: dict[str, int],
    full_plan_pool: list[str],
    always_priority: set[str],
    hard_groups: list[set[str]],
    apw: float,
    hnw: float,
) -> dict:
    """按 K=plan_n 跑一遍验证：每图 prompt = GT 正类 + plan_n 个缺席负类。

    缺席负类的合成 category id 只写进本轮的 categories/prompt_to_cat 副本，
    不跨轮污染，保证各 K 的 per-class 表互不影响。
    """
    cats = dict(categories)
    p2c = dict(prompt_to_cat)
    next_synth_id = -1

    per_class_acc: dict[int, dict[str, int]] = {
        cid: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0} for cid in cats
    }
    per_image_rows: list[dict] = []
    image_ok = 0
    tile_hit_images = 0
    distractor_fp_total = 0
    distractor_hit_images = 0
    distractor_prompt_sum = 0

    for image_id in tqdm(image_ids, desc=f"Golden v8 K={plan_n}"):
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
            full_plan_pool,
            gt_prompts,
            plan_n,
            seed=args.full_plan_seed,
            image_id=image_id,
            always_priority=always_priority,
            hard_negative_groups=hard_groups,
            always_priority_weight=apw,
            hard_negative_weight=hnw,
        )
        if distractors:
            next_synth_id = ensure_prompt_category_ids(
                distractors, p2c, cats, next_synth_id
            )
            distractor_prompt_sum += len(distractors)
        distractor_set = {str(p).strip().lower() for p in distractors}
        # GT 类在前，缺席负类在后；去重保序
        prompts = list(dict.fromkeys([*gt_prompts, *distractors]))

        original = Image.open(img_path).convert("RGB")
        dets, tile_stats, _trace = engine.infer_image(
            original,
            prompts,
            global_threshold=args.default_threshold,
            internal_confidence=args.internal_confidence,
            tile_refine=not args.no_tile_refine,
            use_mask_nms=not args.box_nms,
            allow_maskless_boxes=bool(args.allow_maskless_boxes),
        )
        # 评测口径下按主线 resolve_threshold（类别 id 优先）重新解析阈值时，
        # 引擎内部已用同一阈值文件按类名解析，两者对同一 prompt 结果一致。
        if tile_stats.get("enabled") and any(
            (st or {}).get("hits", 0) > 0 for st in (tile_stats.get("prompts") or {}).values()
        ):
            tile_hit_images += 1

        pred_by_cat = count_preds_by_cat(dets, p2c)
        gt_by_cat = gt_counts.get(image_id, {})
        per, img_miss, img_false = accumulate_count_metrics(gt_by_cat, pred_by_cat)
        ok = img_miss == 0 and img_false == 0
        if ok:
            image_ok += 1

        img_distractor_fp = 0
        for det in dets:
            if str(det["prompt"]).strip().lower() in distractor_set:
                img_distractor_fp += 1
        distractor_fp_total += img_distractor_fp
        if img_distractor_fp > 0:
            distractor_hit_images += 1

        # ---- 逐图诊断打印：快速确认是否符合预期、定位不符合的步骤 ----
        # 默认仅打印不符合预期的图（miss/false/负样本误检）；--verbose-infer 打印全部
        if args.verbose_infer or (not ok) or img_distractor_fp > 0:
            tag = "OK " if ok else "BAD"
            n_gt = sum(int(v) for v in gt_by_cat.values())
            print(f"[IMG {image_id:>4}] {tag} {file_name} | GT={n_gt} PRED={len(dets)} "
                  f"miss={img_miss} false={img_false} dist_fp={img_distractor_fp}/{len(distractors)} "
                  f"tile={'on' if tile_stats.get('enabled') else 'off'}")
            if (not ok) or img_distractor_fp > 0:
                missed_gt = [cats.get(cid, str(cid)) for cid, st in per.items() if st["fn"] > 0]
                false_pred = [cats.get(cid, str(cid)) for cid, st in per.items() if st["fp"] > 0]
                dfp_prompts = [str(det["prompt"]) for det in dets
                               if str(det["prompt"]).strip().lower() in distractor_set]
                if missed_gt:
                    print(f"           漏检GT(fn>0)={missed_gt}")
                if false_pred:
                    print(f"           误检类(fp>0)={false_pred}")
                if dfp_prompts:
                    print(f"           负样本误检={dfp_prompts}")

        for cid, st in per.items():
            acc = per_class_acc.setdefault(
                cid, {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0}
            )
            for k in ("gt", "pred", "tp", "fp", "fn"):
                acc[k] += st[k]

        per_image_rows.append(
            {
                "image_id": image_id,
                "file_name": file_name,
                "ok": ok,
                "miss": img_miss,
                "false": img_false,
                "distractor_fp": img_distractor_fp,
                "distractors": distractors,
                "per_class": {str(k): v for k, v in per.items()},
                "tile_enabled": bool(tile_stats.get("enabled")),
            }
        )

    evaluated = len(per_image_rows)
    return {
        "plan_n": plan_n,
        "categories": cats,
        "evaluated": evaluated,
        "image_ok": image_ok,
        "summary": summarize_run(per_class_acc, image_ok, evaluated),
        "per_class": per_class_acc,
        "per_image": per_image_rows,
        "tile_hit_images": tile_hit_images,
        "distractor_fp": distractor_fp_total,
        "distractor_hit_images": distractor_hit_images,
        "distractor_prompts_total": distractor_prompt_sum,
    }


def plan_output_path(path: Path, plan_n: int, multi: bool) -> Path:
    """多 K 时在文件名主干后加 _k<N>；单 K 保持原名（兼容既有脚本/报告路径）。"""
    if not multi:
        return path
    return path.with_name(f"{path.stem}_k{plan_n}{path.suffix}")


def build_report(
    *,
    meta: dict,
    summary: dict,
    res: dict,
    translation: dict[str, str],
    thr_by_cat: dict[int, float],
    name_thr: dict[str, float],
    default_threshold: float,
) -> str:
    """单个 K 的文本报告（与主线 eval_golden_validate_style.py 版式一致）。"""
    plan_n = int(meta["full_plan_negatives"])
    categories: dict[int, str] = res["categories"]
    per_class_acc: dict[int, dict[str, int]] = res["per_class"]
    quality_gate: dict = meta["quality_gate"]

    lines: list[str] = []
    lines.append(f"SAM3 v8 Golden Evaluation ({meta['label']}, K={plan_n})")
    lines.append("=" * 60)
    lines.append(f"finished_at: {meta['finished_at']}")
    lines.append(f"device     : {meta['device']}")
    lines.append(f"weights    : {meta['weights']}")
    lines.append(f"thresholds : {meta['thresholds']}")
    lines.append(f"annotations: {meta['annotations_file']}")
    lines.append(f"pipeline   : {meta['pipeline']}")
    lines.append(f"negatives plans: {meta['negatives_plans']} (本报告 K={plan_n})")
    lines.append("")
    lines.append("---- Overall (count-based) ----")
    lines.append(f"images            : {summary['images']} (ok={summary['image_ok']} "
                 f"mismatch={summary['image_mismatch']})")
    lines.append(f"image_success_rate: {format_pct(summary['image_success_rate'])}")
    lines.append(f"GT={summary['gt']} Pred={summary['pred']} TP={summary['tp']} "
                 f"FP={summary['fp']} FN={summary['fn']}")
    lines.append(f"precision={summary['precision']:.4f} recall={summary['recall']:.4f} "
                 f"f1={summary['f1']:.4f}")
    lines.append(f"miss_rate ={format_pct(summary['miss_rate'])} "
                 f"(budget {format_pct(MAX_MISS_RATE)})")
    lines.append(f"false_rate={format_pct(summary['false_rate'])} "
                 f"(target {format_pct(TARGET_FALSE_RATE)})")
    lines.append(f"score(0.6/0.4)   = {summary['score']:.4f}")
    lines.append(f"target_score(0.25/0.75) = {meta['target_score']:.4f}")
    lines.append(f"quality_gate     : promote_ok={quality_gate['promote_ok']} "
                 f"reasons={quality_gate['reasons'] or '-'}")
    lines.append("")
    if plan_n > 0:
        lines.append("---- Full-plan negatives ----")
        lines.append(f"n={plan_n} seed={meta['full_plan_seed']} "
                     f"pool={meta['full_plan_pool_size']} ({meta['full_plan_pool_source']})")
        lines.append(f"distractor_fp={meta['distractor_fp']} "
                     f"hit_images={meta['distractor_hit_images']} "
                     f"prompts_total={meta['distractor_prompts_total']}")
        lines.append(f"tile_hit_images={meta['tile_hit_images']}")
        lines.append("")
    lines.append("---- Per-class ----")
    lines.append(f"{'class':<40} {'GT':>5} {'Pred':>5} {'TP':>5} {'FP':>4} {'FN':>4} "
                 f"{'miss':>7} {'false':>7} {'thr':>5}")
    for cid in sorted(per_class_acc.keys()):
        st = per_class_acc[cid]
        if st["gt"] == 0 and st["pred"] == 0:
            continue
        name = display_name(categories.get(cid, str(cid)), translation)
        thr = thr_by_cat.get(cid, name_thr.get(str(categories.get(cid, "")).strip().lower(),
                                               default_threshold))
        c_miss = st["fn"] / max(st["gt"], 1)
        c_false = st["fp"] / max(st["gt"], 1)
        lines.append(f"{name:<40} {st['gt']:>5} {st['pred']:>5} {st['tp']:>5} {st['fp']:>4} "
                     f"{st['fn']:>4} {format_pct(c_miss):>7} {format_pct(c_false):>7} "
                     f"{thr:>5.2f}")
    lines.append("")
    lines.append("---- Per-image mismatches ----")
    n_bad = 0
    for row in res["per_image"]:
        if row["ok"]:
            continue
        n_bad += 1
        lines.append(f"[{row['image_id']}] {row['file_name']} miss={row['miss']} "
                     f"false={row['false']} distractor_fp={row['distractor_fp']}")
    if n_bad == 0:
        lines.append("(all images ok)")
    return "\n".join(lines)


# ============================================================
# 主流程
# ============================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="SAM3 v8 验证评测（部署口径，计数评测）")
    parser.add_argument("--val-data-dir", type=str, required=True, help="验证数据目录（含 COCO json 与图片）")
    parser.add_argument("--annotations-file", type=str, default="",
                        help="COCO 标注文件名或路径（默认 _annotations.coco.json）")
    parser.add_argument("--weights", type=str, required=True, help="LoRA 权重 .pt")
    parser.add_argument("--config", type=str,
                        default=str(_ROOT / "examples" / "configs" / "full_lora_npu.yaml"),
                        help="LoRA 结构配置 YAML（与训练同一份）")
    parser.add_argument("--thresholds", type=str, default=DEFAULT_CLASS_THRESHOLDS,
                        help="按类阈值 JSON（默认 thresholds/class_thresholds_unified_k1k8.json）")
    parser.add_argument("--base-checkpoint", type=str, default=DEFAULT_BASE_CHECKPOINT)
    parser.add_argument("--bpe-path", type=str, default=DEFAULT_BPE_PATH)
    parser.add_argument("--device", type=str, default=None, help="npu/cuda/cpu（默认自动）")
    parser.add_argument("--use-base-model", action="store_true", help="对照：不加载 LoRA")
    parser.add_argument("--output", type=str, default=str(_ROOT / "docs" / "eval_golden_v8.log"))
    parser.add_argument("--json-output", type=str, default="",
                        help="机器可读 JSON（默认跟随 --output 换 .json 扩展名）")
    parser.add_argument("--translation", type=str, default=DEFAULT_TRANSLATION)
    parser.add_argument("--tool-mapping", type=str, default=DEFAULT_TOOL_MAPPING)
    parser.add_argument("--zh-to-en", type=str, default="auto", choices=("auto", "on", "off"),
                        help="COCO 中文类名转英文 prompt：auto=检测到中文才转；on=强制；off=不转")
    parser.add_argument("--label", type=str, default="lora_v8")
    parser.add_argument("--default-threshold", type=float, default=0.55,
                        help="未按类命中时的回退阈值")
    parser.add_argument("--internal-confidence", type=float, default=0.05)
    parser.add_argument("--max-image-side", type=int, default=None, help="覆盖引擎缩图最长边")
    parser.add_argument("--no-tile-refine", action="store_true", help="关闭滑窗补检")
    parser.add_argument("--allow-maskless-boxes", action="store_true",
                        help="诊断用：NMS 保留无有效 mask 的框（正式评测勿开）")
    parser.add_argument("--box-nms", action="store_true",
                        help="调参快路径：仅框 NMS（默认掩码 NMS，与线上一致）")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--verbose-infer", action="store_true",
                        help="逐图打印推理分步漏斗（①缩图 ②映射 ③主推理/门控/阈值 ④命中 ⑤tile ⑥NMS）"
                             "与每图评测结果（miss/false/distractor_fp + 漏检/误检明细），快速定位不符合预期的步骤")
    # ---- full-plan 负采样 ----
    parser.add_argument("--full-plan-negatives", type=int, nargs="+", default=[1, 8],
                        help="每图从负类池抽 N 个本图未出现的类（模拟全计划清单；0=关闭）；"
                             "可传多个 K（默认 1 8），每个 K 各跑一轮并各出一份报告")
    parser.add_argument("--full-plan-pool-from-annotations", action="store_true",
                        help="负类池仅用当前标注 JSON 的 categories（默认用 translation.yaml 全量）")
    parser.add_argument("--seed", "--full-plan-seed", type=int, default=42, dest="full_plan_seed",
                        help="full-plan 负类抽样种子（与 image_id 组合，可复现）")
    parser.add_argument("--always-priority-negatives", type=str,
                        default=str(_ROOT / "examples" / "configs" / "always_priority_negatives.yaml"))
    parser.add_argument("--hard-negative-groups", type=str,
                        default=str(_ROOT / "examples" / "configs" / "hard_negative_groups.yaml"))
    parser.add_argument("--exclude-from-negatives", type=str,
                        default=str(_ROOT / "examples" / "configs" / "exclude_from_negatives.yaml"),
                        help="不参与负采样（缺席类 distractor）的名单 YAML；与训练侧同一份配置")
    parser.add_argument("--always-priority-weight", type=float, default=3.0)
    parser.add_argument("--hard-negative-weight", type=float, default=3.0)
    # ---- 滑窗覆盖 ----
    parser.add_argument("--tile-min-threshold", type=float, default=DEFAULT_TILE_MIN_THRESHOLD)
    parser.add_argument("--tile-size", type=int, default=None)
    parser.add_argument("--tile-overlap", type=float, default=None)
    parser.add_argument("--tile-min-image-side", type=int, default=None)
    parser.add_argument("--tile-source-max-side", type=int, default=None)
    args = parser.parse_args()

    val_dir = Path(args.val_data_dir)
    thr_path = Path(args.thresholds)
    ann_file = resolve_annotations_file(val_dir, args.annotations_file or None)
    if not ann_file.is_file():
        print(f"[ERR] 找不到验证标注文件: {ann_file}")
        return 1
    if not thr_path.is_file():
        print(f"[ERR] 阈值文件不存在: {thr_path}")
        return 1
    if not args.use_base_model and not Path(args.weights).is_file():
        print(f"[ERR] 权重不存在: {args.weights}")
        return 1

    # ---- COCO 元数据 + 中文类名映射 ----
    _, categories, images, gt_counts = load_coco_meta(val_dir, ann_file)
    zh_pack = build_zh_to_en(Path(args.translation), Path(args.tool_mapping))
    categories, zh_info = map_coco_categories(categories, zh_pack["zh_to_en"], mode=args.zh_to_en)
    if zh_info.get("unmapped"):
        print(format_unmapped_error(zh_info["unmapped"], zh_pack["skip_plan_names"]))
        return 1
    if zh_info.get("applied"):
        print(f"ZH→EN: mapped={len(zh_info['mapped'])} already_en={len(zh_info['already_en'])} "
              f"(mode={args.zh_to_en})")
        for row in zh_info["mapped"][:20]:
            print(f"  {row['zh']} -> {row['en']}")
        if len(zh_info["mapped"]) > 20:
            print(f"  ... {len(zh_info['mapped']) - 20} more")

    prompts_per_image = load_prompts_per_image_from_ann(ann_file, categories)
    name_thr = load_name_thresholds(thr_path)
    thr_by_cat = build_id_thresholds(categories, name_thr, args.default_threshold)
    prompt_to_cat = {str(n).strip().lower(): int(cid) for cid, n in categories.items()}
    translation = load_translation(Path(args.translation))

    # ---- full-plan 负类池（各 K 共用同一池与同一 seed）----
    plan_list = sorted({max(0, int(x)) for x in args.full_plan_negatives})
    if not plan_list:
        print("[ERR] --full-plan-negatives 至少需要一个 K 值")
        return 1
    need_negatives = max(plan_list) > 0
    if need_negatives and args.full_plan_pool_from_annotations:
        full_plan_pool = list(
            dict.fromkeys(str(n).strip().lower() for n in categories.values() if str(n).strip())
        )
        pool_src = f"annotations:{ann_file.name}"
    else:
        full_plan_pool = translation_prompt_pool(translation) if need_negatives else []
        pool_src = "translation.yaml"
    # ---- exclude_from_negatives：无论权重如何，一律不抽作负 query（正样本 query 不受影响）----
    exclude_neg = load_exclude_from_negatives(Path(args.exclude_from_negatives))
    if need_negatives and exclude_neg:
        _before = len(full_plan_pool)
        full_plan_pool = [p for p in full_plan_pool
                          if str(p).strip().lower() not in exclude_neg]
        print(f"[exclude_from_negatives] 名单 {len(exclude_neg)} 项 | "
              f"池剔除 {_before - len(full_plan_pool)} 类 ({_before} -> {len(full_plan_pool)}) | "
              f"来源 {args.exclude_from_negatives}")
    if need_negatives and not full_plan_pool:
        print(f"[ERR] --full-plan-negatives={plan_list} 但负类池为空 "
              f"(pool_from_annotations={args.full_plan_pool_from_annotations})")
        return 1
    always_priority: set[str] = set()
    hard_groups: list[set[str]] = []
    apw = float(args.always_priority_weight)
    hnw = float(args.hard_negative_weight)
    if need_negatives:
        always_priority = load_always_priority_negatives(Path(args.always_priority_negatives))
        hard_groups = load_hard_negative_groups(Path(args.hard_negative_groups))
        pool_set = {str(p).strip().lower() for p in full_plan_pool}
        always_priority = {p for p in always_priority if p in pool_set}
        hard_groups = [g & pool_set for g in hard_groups]
        hard_groups = [g for g in hard_groups if len(g) >= 2]

    # ---- 引擎（与 API 服务同一推理入口）----
    engine = Sam3InferenceEngine(
        device=args.device,
        base_checkpoint=args.base_checkpoint,
        bpe_path=args.bpe_path,
        lora_config=None if args.use_base_model else args.config,
        lora_weights=None if args.use_base_model else args.weights,
        use_base_model=args.use_base_model,
        class_thresholds_file=str(thr_path),
        translation_file=args.translation,
        tool_mapping_file=args.tool_mapping,
        tile_min_threshold=args.tile_min_threshold,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        tile_min_image_side=args.tile_min_image_side,
        tile_source_max_side=args.tile_source_max_side,
        tile_refine_enabled=False if args.no_tile_refine else None,
        verbose=args.verbose_infer,
    )
    if args.max_image_side is not None:
        engine.max_image_side = int(args.max_image_side)

    def resolve_threshold(prompt: str, global_threshold: float) -> float:
        """与主线一致：先按 COCO 类别 id 查，再按类名查，最后回退。"""
        key = str(prompt).strip().lower()
        cid = prompt_to_cat.get(key)
        if cid is not None:
            return float(thr_by_cat.get(cid, global_threshold))
        return float(name_thr.get(key, global_threshold))

    print(f"Device: {engine.device}")
    print(f"Val: {val_dir} | ann={ann_file.name} | images={len(images)} cats={len(categories)}")
    print(f"Weights: {'BASE' if args.use_base_model else args.weights}")
    print(f"Thresholds: {thr_path} ({len(name_thr)} classes)")
    print(f"Pipeline: engine.infer_image + tile={not args.no_tile_refine} | "
          f"max_side={engine.max_image_side} | mask_nms={not args.box_nms} | "
          f"allow_maskless_boxes={args.allow_maskless_boxes}")
    if need_negatives:
        print(f"Full-plan negatives: K={plan_list} seed={args.full_plan_seed} "
              f"pool={len(full_plan_pool)} (from {pool_src})")
        print(f"  always_priority={len(always_priority)} (x{apw:g}) | "
              f"hard_groups={len(hard_groups)} (x{hnw:g})")
        print("  每个 K 各跑一轮完整评测并各出一份报告（引擎只加载一次）")

    image_ids = sorted(images.keys())
    if args.num_samples is not None:
        image_ids = image_ids[: args.num_samples]
        print(f"[INFO] 限制样本数: {args.num_samples}")

    finished_at = datetime.now(TZ_CN).isoformat(timespec="seconds")
    base_out = Path(args.output)
    base_out.parent.mkdir(parents=True, exist_ok=True)
    base_json = Path(args.json_output) if args.json_output else base_out.with_suffix(".json")
    base_json.parent.mkdir(parents=True, exist_ok=True)
    multi_plan = len(plan_list) > 1

    meta_common = {
        "finished_at": finished_at,
        "label": args.label,
        "pipeline": "engine.infer_image(1920+gate+tile+mask_nms+cross_class_box)",
        "annotations_file": str(ann_file),
        "weights": "BASE" if args.use_base_model else str(args.weights),
        "lora_config": None if args.use_base_model else str(args.config),
        "thresholds": str(thr_path),
        "device": str(engine.device),
        "max_image_side": engine.max_image_side,
        "tile_refine": not args.no_tile_refine,
        "mask_nms": not args.box_nms,
        "allow_maskless_boxes": bool(args.allow_maskless_boxes),
        "negatives_plans": plan_list,
        "full_plan_pool_size": len(full_plan_pool) if need_negatives else 0,
        "full_plan_pool_source": pool_src if need_negatives else None,
        "always_priority_n": len(always_priority) if need_negatives else 0,
        "hard_groups_n": len(hard_groups) if need_negatives else 0,
        "always_priority_weight": apw if need_negatives else None,
        "hard_negative_weight": hnw if need_negatives else None,
        "target_false_rate": TARGET_FALSE_RATE,
        "max_miss_rate": MAX_MISS_RATE,
        "zh_to_en": {
            "mode": args.zh_to_en,
            "applied": bool(zh_info.get("applied")),
            "mapped_n": len(zh_info.get("mapped") or []),
            "unmapped_n": len(zh_info.get("unmapped") or []),
            "mapped": zh_info.get("mapped") or [],
        },
    }

    # ---- 逐个 K 评测：引擎只加载一次，每个 K 独立遍历、独立报告 ----
    plan_results: list[dict] = []
    for plan_n in plan_list:
        res = run_negative_plan(
            plan_n,
            engine=engine,
            args=args,
            image_ids=image_ids,
            images=images,
            val_dir=val_dir,
            prompts_per_image=prompts_per_image,
            gt_counts=gt_counts,
            categories=categories,
            prompt_to_cat=prompt_to_cat,
            full_plan_pool=full_plan_pool,
            always_priority=always_priority,
            hard_groups=hard_groups,
            apw=apw,
            hnw=hnw,
        )
        summary = res["summary"]
        quality_gate = evaluate_quality_gate(
            float(summary["miss_rate"]), float(summary["false_rate"])
        )
        meta = dict(meta_common)
        meta.update({
            "full_plan_negatives": plan_n,
            "full_plan_seed": int(args.full_plan_seed) if plan_n > 0 else None,
            "tile_hit_images": res["tile_hit_images"],
            "distractor_fp": res["distractor_fp"],
            "distractor_hit_images": res["distractor_hit_images"],
            "distractor_prompts_total": res["distractor_prompts_total"],
            "quality_gate": quality_gate,
            "target_score": target_score(
                float(summary["miss_rate"]), float(summary["false_rate"])
            ),
        })

        # ---- 报告（每个 K 一份 .log + .json）----
        report = build_report(
            meta=meta,
            summary=summary,
            res=res,
            translation=translation,
            thr_by_cat=thr_by_cat,
            name_thr=name_thr,
            default_threshold=args.default_threshold,
        )
        out_path = plan_output_path(base_out, plan_n, multi_plan)
        json_path = plan_output_path(base_json, plan_n, multi_plan)
        json_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "summary": summary,
                       "per_class": {str(k): v for k, v in res["per_class"].items()},
                       "per_image": res["per_image"]},
                      f, ensure_ascii=False, indent=2)

        print(report)
        print(f"\n[OUT] report(K={plan_n}): {out_path}")
        print(f"[OUT] json  (K={plan_n}): {json_path}")
        plan_results.append({
            "plan_n": plan_n,
            "summary": summary,
            "quality_gate": quality_gate,
            "target_score": float(meta["target_score"]),
            "distractor_fp": int(res["distractor_fp"]),
        })

    if multi_plan:
        print("\n" + "=" * 60)
        print("---- K 对比（同权重/同阈值/同 seed，仅每图负样本数不同）----")
        print(f"{'K':>3} {'images':>7} {'img_ok':>8} {'miss':>8} {'false':>8} "
              f"{'score':>8} {'target':>8} {'gate':>6} {'distr_fp':>9}")
        for row in plan_results:
            s = row["summary"]
            print(f"{row['plan_n']:>3} {s['images']:>7} "
                  f"{format_pct(s['image_success_rate']):>8} "
                  f"{format_pct(s['miss_rate']):>8} {format_pct(s['false_rate']):>8} "
                  f"{s['score']:>8.4f} {row['target_score']:>8.4f} "
                  f"{'PASS' if row['quality_gate']['promote_ok'] else 'FAIL':>6} "
                  f"{row['distractor_fp']:>9}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
