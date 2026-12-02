"""
tune_class_thresholds_v2.py — L3 按类阈值坐标下降调优器（基于 L1 候选缓存 + L2 回放层）
========================================================================================
与逐类真引擎扫描（单提示词口径）不同，本脚本在
**full-plan 负采样口径**（每图 GT 正类 + K 个干扰负类同批推理、合并 NMS、计数门禁）
下对全部类的阈值做坐标下降，评测通道 = replay_eval.py 的离线回放（纯 CPU）。

口径与 replay_eval.py 逐位对齐（因此也与 eval_golden_v8.py --no-tile-refine 基线对齐）：
  ① 存在性门控 max_score < max(cls_thr, gate_thr) → 整类丢弃
  ② score < cls_thr 丢弃 → ③ area_ratio < min_mask_area_ratio 丢弃
  ④ _gi.nms_filter_multiprompt_detections（掩码 NMS + 跨类框互斥 + max_dets 截断）
  ⑤ count_preds_by_cat + accumulate_count_metrics（逐图 miss/false）
  ⑥ summarize_run + evaluate_quality_gate + target_score(0.25/0.75)

快速路径（与生产 NMS 位精确等价，非近似）：
  每图一次性解码全部掩码候选 → canvas(≤nms_max_side) 布尔栈 → 调生产同一函数
  sam3.perflib.masks_ops.mask_iou 算**全量** N×N IoU 矩阵；每个阈值配置只对通过
  ①②③ 的子集抽子矩阵，再跑与生产同一贪心 generic_nms_cpu 逐语句同式的实现。
  等价性依据：
    - mask_iou 逐对独立：0/1 掩码 flatten.float 后 torch.mm 交集为精确整数
      （canvas ≤288×288=82944 < 2^24，float32 精确表示），union = a1+a2-inter，
      clamp(min=1) 后同操作数同结果除法 ⇒ 子矩阵元素与生产逐次计算逐位相同；
    - generic_nms_cpu 只读 (iou 子矩阵, 分数) 做局部贪心，与全集无关；
    - suppress_cross_class_box_overlaps 为纯局部贪心（分数降序 + 框 IoU）。
  候选顺序严格保持「GT 正类在前、干扰类在后、组内按引擎产出顺序」，平票行为一致。

调优算法：
  - 坐标下降：逐 key 扫阈值档位，只重算「prompts 含该 key」的图（增量），其余图的
    per-class 计数复用缓存；多轮直到无 key 变化或达 --max-rounds。
  - 档位网格 = --threshold-grid（默认 0.45..0.95 共 11 档）∪ 基线阈值文件中
    >= dump_confidence 的值（保证搜索空间含基线 ⇒ 结果单调不劣于基线）。
  - 目标函数 target_score = 1 - 0.25*miss_rate - 0.75*false_rate；同分档位取
    **平台中位档**（并列最优取中位，偶数个取偏左中位）；若当前值也在最优平台上
    则保持不变，避免无谓抖动。
  - 干扰负类（distractor）同样纳入调优：replay_eval 的 resolve_thr 闭包引用
    GT-only prompt_to_cat（ensure_prompt_category_ids 只写副本），distractor 的
    阈值实际走 name_thr 类名层 ⇒ 写进输出 JSON 的类名键即可命中。
  - 输出键 = str(prompt).strip().lower()（**保留内部空白**，勿用 norm_class_name
    折叠，否则双空格类名的 distractor_fp 会漏计；当前数据集类名折叠前后同串）。

自检：
  --verify-only 用基线阈值跑一遍完整回放；配 --compare 可与 eval_golden_v8 /
  replay_eval 的 --json-output 逐图对拍 miss/false/ok（diff 全 0 返回 0，否则 2）。

限制：
  - 回放阈值必须 >= meta.dump_confidence（采集下界），低于下界的档位会被剔除；
  - 不含滑窗补检（tile）；最终阈值须用真引擎（开 tile）复核，false 门禁预留余量。

用法（单缓存模式）：
  python tune_class_thresholds_v2.py \
    --cache-dir E:/sam3_train/log/golden_0918/v10_low_lr/dump \
    --val-data-dir /workspace/data/custom_dataset/valid_dataset \
    --thresholds ../thresholds/class_thresholds_unified_k1k8.json \
    --compare E:/sam3_train/log/golden_0920/v10_low_lr_no_tile/validate_golden_k8.json \
    --output E:/sam3_train/log/golden_0918/v10_low_lr/tune_v2.log

  仅自检（不调优）：加 --verify-only

用法（联合调优模式，K1+K8 一套统一阈值，单文件输出）：
  python tune_class_thresholds_v2.py \
    --cache K1=E:/sam3_train/log/golden_0921/v10_low_lr/dumpk1 \
    --cache K8=E:/sam3_train/log/golden_0921/v10_low_lr/dumpk8 \
    --val-data-dir /workspace/data/custom_dataset/valid_dataset_2 \
    --output E:/sam3_train/log/golden_0921/v10_low_lr/unified_k1k8.log \
    --thresholds-out E:/sam3_train/log/golden_0921/v10_low_lr/class_thresholds_unified_k1k8.json

  联合模式说明（取代原 merge_thresholds_k1k8.py 两步流程）：
    - 目标函数 = Σ_各缓存 (1-0.25*miss-0.75*false - gate_penalty*门禁违约量)，
      默认 gate_penalty=50；
    - 内部先对各缓存分别坐标下降得到单侧解，仅作为多起点
      （production / 各侧解 / max(各侧) / min(各侧)）之一，不单独落盘；
    - 多起点联合坐标下降取 joint_obj 最优，直接输出唯一的统一阈值文件。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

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
from sam3.perflib.masks_ops import mask_iou  # noqa: E402  生产同一 IoU 实现（位精确）
from zh_en_prompt_map import build_zh_to_en, map_coco_categories  # noqa: E402
from eval_golden_v8 import (  # noqa: E402
    MAX_MISS_RATE,
    TARGET_FALSE_RATE,
    TUNE_FALSE_WEIGHT,
    TUNE_MISS_WEIGHT,
    accumulate_count_metrics,
    build_id_thresholds,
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
from replay_eval import decode_rle, load_cache  # noqa: E402

# 阈值档位网格（原从 tune_novel_prompts.py 导入，该脚本已删除，常量内联于此）
DEFAULT_THRESHOLD_GRID = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **kwargs):
        return it

TZ_CN = timezone(timedelta(hours=8))


# ============================================================
# 快速路径内核（位精确复刻生产 NMS 链）
# ============================================================
def greedy_nms_cpu(ious: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """与 sam3.perflib.nms.generic_nms_cpu 逐语句同式（numpy 化 + Python 循环）。

    generic_nms_cpu 先 ious.float().numpy() / scores.float().numpy()，再
    argsort()[::-1] 降序贪心；此处入参已是 float32 numpy，结果逐位一致。
    """
    order = scores.argsort()[::-1]
    kept: list[int] = []
    while order.size > 0:
        i = order.item(0)
        kept.append(i)
        inds = np.where(ious[i, order[1:]] <= iou_threshold)[0]
        order = order[inds + 1]
    return kept


def box_iou_matrix(boxes: np.ndarray) -> np.ndarray:
    """框 IoU 全量矩阵（float64，与 _gi.box_iou_xyxy 同式：inter<=0 → 0.0）。"""
    n = boxes.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    ix1 = np.maximum(x1[:, None], x1[None, :])
    iy1 = np.maximum(y1[:, None], y1[None, :])
    ix2 = np.minimum(x2[:, None], x2[None, :])
    iy2 = np.minimum(y2[:, None], y2[None, :])
    inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)
    inter[inter <= 0.0] = 0.0
    area = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)
    union = area[:, None] + area[None, :] - inter
    out = np.zeros((n, n), dtype=np.float64)
    m = (union > 0.0) & (inter > 0.0)
    out[m] = inter[m] / union[m]
    return out


class ImageState:
    """单图预计算：候选扁平化 + 全量掩码 IoU 矩阵 + 全量框 IoU 矩阵。

    候选顺序 = 生产顺序（prompts 顺序 × 组内引擎产出顺序），平票行为与真引擎一致。
    """

    __slots__ = ("image_id", "file_name", "h", "w", "prompts", "keys",
                 "cand_prompt", "cand_key", "cand_slot", "score", "score64", "area_ok",
                 "max_score", "mask_slot", "mask_pos", "ious", "box_ious", "gt_by_cat",
                 "gt_total", "distractor_set", "n_cand", "n_mask", "n_dist")

    def __init__(self, rec: dict, gt_by_cat: dict, cfg: dict):
        h = int(rec["height"])
        w = int(rec["width"])
        cands = rec.get("candidates") or {}
        prompts = [str(p) for p in rec["prompts"]]
        keys = [str(p).strip().lower() for p in prompts]
        key_slot = {k: i for i, k in enumerate(keys)}
        min_ratio = float(cfg["min_area_ratio"])

        self.image_id = int(rec["image_id"])
        self.file_name = rec.get("file_name", "")
        self.h = h
        self.w = w
        self.prompts = prompts
        self.keys = keys

        cand_prompt: list[str] = []
        cand_key: list[str] = []
        cand_slot: list[int] = []
        score: list[float] = []
        area_ok: list[bool] = []
        max_score: list[float] = []
        boxes: list[list[float]] = []
        masks: list[np.ndarray | None] = []
        for prompt in prompts:
            lst = cands.get(prompt) or []
            ms = max((float(c["s"]) for c in lst), default=-1.0)
            slot = key_slot[str(prompt).strip().lower()]
            for c in lst:
                a = float(c.get("a", 1.0))
                cand_prompt.append(prompt)
                cand_key.append(keys[slot])
                cand_slot.append(slot)
                score.append(float(c["s"]))
                area_ok.append(not (min_ratio > 0.0 and a < min_ratio))
                max_score.append(ms)
                boxes.append([float(x) for x in c["b"]][:4])
                masks.append(None if c.get("m") is None else decode_rle(c.get("m")))

        self.cand_prompt = cand_prompt
        self.cand_key = cand_key
        self.cand_slot = np.asarray(cand_slot, dtype=np.int64)
        # score64 = replay_eval 的 float(c["s"])（门控/阈值比较、跨类互斥与最终排序全用它）；
        # score  = float32，仅用于喂 greedy_nms_cpu（生产 torch.tensor(..., float32)）
        self.score64 = np.asarray(score, dtype=np.float64)
        self.score = self.score64.astype(np.float32)
        self.area_ok = np.asarray(area_ok, dtype=bool)
        self.max_score = np.asarray(max_score, dtype=np.float64)
        self.n_cand = len(score)

        # 有效 mask 候选（mask_to_bool_hw + .any()，与生产 with_mask 分流同式）
        mask_slots: list[int] = []
        stack: list[np.ndarray] = []
        for i, m in enumerate(masks):
            mb = _gi.mask_to_bool_hw(m, h, w)
            if mb is not None and mb.any():
                mask_slots.append(i)
                stack.append(mb)
        self.mask_slot = np.asarray(mask_slots, dtype=np.int64)
        self.n_mask = len(mask_slots)

        if self.n_mask:
            nh, nw = _gi.nms_canvas_hw(h, w, int(cfg["nms_max_side"]))
            small = np.stack(
                [_gi.mask_bool_resize_to(mb, nh, nw).astype(np.float32) for mb in stack], axis=0)
            bool_stack = torch.from_numpy(small > 0)
            # 全量 N×N IoU：生产 mask_iou 原函数（bool → flatten.float → mm → /clamp(min=1)）
            self.ious = mask_iou(bool_stack, bool_stack).numpy()
            del small, stack, bool_stack
        else:
            self.ious = np.zeros((0, 0), dtype=np.float32)

        # 生产 box_iou_xyxy 收 np.asarray(c["b"], dtype=np.float32) 后 float() 逐元素运算
        # ⇒ 坐标先按 float32 舍入再升回 float64，此处严格同式
        box_arr = np.asarray(boxes, dtype=np.float32).astype(np.float64).reshape(-1, 4)
        self.box_ious = box_iou_matrix(box_arr)

        distractor_set = {str(d).strip().lower() for d in (rec.get("distractors") or [])}
        self.distractor_set = distractor_set
        self.n_dist = sum(1 for k in keys if k in distractor_set)

        self.gt_by_cat = {int(k): int(v) for k, v in (gt_by_cat or {}).items()}
        self.gt_total = int(sum(self.gt_by_cat.values()))


class ReplayEvaluator:
    """阈值配置 → 计数指标；支持全量评估与「只重算含指定 key 的图」的增量评估。"""

    def __init__(self, states: list[ImageState], cfg: dict, p2c: dict[str, int],
                 gate_penalty: float = 0.0):
        self.states = states
        self.cfg = cfg
        self.p2c = p2c
        # >0 时把硬门禁（miss<=MAX_MISS_RATE, false<=TARGET_FALSE_RATE）的违约量按此权重
        # 计入目标函数：惩罚权重 >> 0.25/0.75 即近似「先进门禁可行域、再优化 target_score」的字典序
        self.gate_penalty = float(gate_penalty)
        gt_total = sum(st.gt_total for st in states)
        self.gt_denom = max(int(gt_total), 1)
        # 预绑定 p2c.get，热路径减少属性查找
        self._cid_get = p2c.get
        self.per_class: list[dict[int, dict[str, int]]] = [{} for _ in states]
        self.img_stats: list[tuple[int, int, int]] = [(0, 0, 0) for _ in states]

    # ---- 单图单配置评估（位精确复刻 ①→⑤）----
    def eval_image(self, gi: int, thr_map: dict[str, float],
                   trace: dict | None = None) -> tuple[dict, int, int, int]:
        st = self.states[gi]
        cfg = self.cfg
        default = float(cfg["default"])
        gate_enabled = bool(cfg["gate_enabled"])
        gate_thr = float(cfg["gate_thr"])
        allow_maskless = bool(cfg["allow_maskless"])
        nms_iou = float(cfg["nms_iou"])
        cross_iou = float(cfg["cross_iou"])
        max_dets = int(cfg["max_dets"])
        get = self._cid_get

        sel: list[int] = []
        if st.n_cand:
            cls_thr = np.asarray([thr_map.get(k, default) for k in st.cand_key], dtype=np.float64)
            # ① 门控：max_score < max(cls_thr, gate_thr) → 整类丢弃（float64，同 replay_eval）
            ok = (st.max_score >= np.maximum(cls_thr, gate_thr)) if gate_enabled \
                else np.ones(st.n_cand, dtype=bool)
            # ② 按类阈值 + ③ 最小掩码面积
            ok &= st.score64 >= cls_thr
            if float(cfg["min_area_ratio"]) > 0.0:
                ok &= st.area_ok
            sel = np.flatnonzero(ok).tolist()

        kept: list[int] = []
        no_mask_kept: list[int] = []
        if sel:
            sel_arr = np.asarray(sel, dtype=np.int64)
            if st.n_mask:
                pos = np.searchsorted(st.mask_slot, sel_arr)
                pos_c = np.clip(pos, 0, st.n_mask - 1)
                in_mask = st.mask_slot[pos_c] == sel_arr
            else:
                pos = np.zeros(len(sel), dtype=np.int64)
                in_mask = np.zeros(len(sel), dtype=bool)
            mi = sel_arr[in_mask]
            # ④-a 掩码 NMS（nms_masks: is_valid = probs > 0.0，候选分数恒 > 0 ⇒ 全有效）
            if mi.size:
                sub = st.ious[np.ix_(pos[in_mask], pos[in_mask])]
                loc = greedy_nms_cpu(sub, st.score[mi], nms_iou)
                # 生产 kept = [with_mask[i] for i in range(n) if keep_np[i]] ⇒ **输入序**，
                # 不是贪心序；后续稳定排序的 tie-break 依赖此顺序，必须一致
                kept = [int(mi[j]) for j in sorted(loc)]
            if allow_maskless:
                # 生产 combined = kept + no_mask（no_mask 保持 prefiltered 输入顺序）
                no_mask_kept = [int(x) for x, flag in zip(sel_arr, in_mask) if not flag]

        combined = kept + no_mask_kept
        # ④-b 跨类框互斥（suppress_cross_class_box_overlaps 同式：分数降序稳定排序 + 贪心）
        if cross_iou > 0.0 and len(combined) > 1:
            order = sorted(range(len(combined)),
                           key=lambda t: -st.score64[combined[t]])
            suppressed: set[int] = set()
            out: list[int] = []
            for t in order:
                if t in suppressed:
                    continue
                i = combined[t]
                out.append(i)
                pi = st.cand_prompt[i]
                for u in order:
                    if u == t or u in suppressed:
                        continue
                    j = combined[u]
                    if st.cand_prompt[j] == pi:
                        continue
                    if st.box_ious[i, j] >= cross_iou:
                        suppressed.add(u)
            combined = out

        # ④-c 分数降序稳定排序 + max_dets 截断
        combined.sort(key=lambda i: -st.score64[i])
        if max_dets > 0 and len(combined) > max_dets:
            combined = combined[:max_dets]

        # ⑤ 计数（count_preds_by_cat + accumulate_count_metrics 同口径）
        pred_by_cat: dict[int, int] = defaultdict(int)
        dist_fp = 0
        for i in combined:
            k = st.cand_key[i]
            cid = get(k)
            if cid is None:
                continue
            pred_by_cat[int(cid)] += 1
            if k in st.distractor_set:
                dist_fp += 1
        per, img_miss, img_false = accumulate_count_metrics(st.gt_by_cat, dict(pred_by_cat))
        if trace is not None:
            trace.update({"sel": list(sel), "kept": list(kept),
                          "no_mask_kept": list(no_mask_kept), "combined": list(combined),
                          "pred_by_cat": dict(pred_by_cat), "dist_fp": dist_fp})
        return per, img_miss, img_false, dist_fp

    # ---- 全量评估（刷新逐图缓存并汇总）----
    def evaluate_full(self, thr_map: dict[str, float]) -> dict:
        acc: dict[int, dict[str, int]] = defaultdict(
            lambda: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0})
        image_ok = 0
        dist_fp = 0
        dist_hit = 0
        dist_prompts = 0
        for gi, st in enumerate(self.states):
            per, m, f, d = self.eval_image(gi, thr_map)
            self.per_class[gi] = per
            self.img_stats[gi] = (m, f, d)
            if m == 0 and f == 0:
                image_ok += 1
            dist_fp += d
            if d > 0:
                dist_hit += 1
            dist_prompts += st.n_dist
            for cid, s in per.items():
                a = acc[cid]
                for kk in ("gt", "pred", "tp", "fp", "fn"):
                    a[kk] += s[kk]
        summary = summarize_run(dict(acc), image_ok, len(self.states))
        return {
            "summary": summary,
            "per_class": dict(acc),
            "target_score": target_score(float(summary["miss_rate"]), float(summary["false_rate"])),
            "quality_gate": evaluate_quality_gate(float(summary["miss_rate"]),
                                                  float(summary["false_rate"])),
            "distractor_fp": dist_fp,
            "distractor_hit_images": dist_hit,
            "distractor_prompts_total": dist_prompts,
        }

    # ---- 目标函数与增量重算 ----
    def total_objective(self) -> tuple[float, int, int]:
        fn = 0
        fp = 0
        for pc in self.per_class:
            for s in pc.values():
                fn += s["fn"]
                fp += s["fp"]
        obj = (1.0 - TUNE_MISS_WEIGHT * (fn / self.gt_denom)
               - TUNE_FALSE_WEIGHT * (fp / self.gt_denom))
        if self.gate_penalty:
            viol = (max(0.0, fn / self.gt_denom - MAX_MISS_RATE)
                    + max(0.0, fp / self.gt_denom - TARGET_FALSE_RATE))
            obj -= self.gate_penalty * viol
        return obj, fn, fp

    def recompute_key(self, key: str, thr_map: dict[str, float],
                      image_idx: list[int]) -> tuple[float, int, int]:
        for gi in image_idx:
            per, m, f, d = self.eval_image(gi, thr_map)
            self.per_class[gi] = per
            self.img_stats[gi] = (m, f, d)
        return self.total_objective()


# ============================================================
# CLI
# ============================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SAM3 按类阈值坐标下降调优器（L3，基于候选缓存离线回放）")
    p.add_argument("--cache-dir", type=str, default=None,
                   help="单缓存模式：dump_candidates.py 输出目录（与 --cache 互斥）")
    p.add_argument("--cache", action="append", default=[], metavar="NAME=PATH",
                   help="联合调优模式：NAME=PATH 指定候选缓存，可多次（如 --cache K1=... --cache K8=...）；"
                        "多缓存联合坐标下降，直接产出唯一统一阈值文件（不生成单侧中间文件）")
    p.add_argument("--thresholds", type=str, default=DEFAULT_CLASS_THRESHOLDS,
                   help="基线按类阈值 JSON（调优起点；不会被修改）")
    p.add_argument("--default-threshold", type=float, default=0.55,
                   help="未按类命中时的回退阈值（与 eval_golden_v8 基线一致）")
    p.add_argument("--val-data-dir", type=str, default="",
                   help="验证数据目录（默认取 meta.val_data_dir；服务器路径需本地覆盖）")
    p.add_argument("--translation", type=str, default=DEFAULT_TRANSLATION)
    p.add_argument("--tool-mapping", type=str, default=DEFAULT_TOOL_MAPPING)
    p.add_argument("--full-plan-negatives", type=int, default=None, dest="req_negatives",
                   help="回放的每图干扰负类数 K（默认=采集期 K；只能 <= 采集期 K）")
    p.add_argument("--threshold-grid", type=float, nargs="+", default=DEFAULT_THRESHOLD_GRID,
                   help="阈值档位网格（默认与基线阈值文件中 >= dump_confidence 的值取并集）")
    p.add_argument("--no-extend-grid", action="store_true",
                   help="不把基线阈值并入网格（可能劣于基线，不推荐）")
    p.add_argument("--max-rounds", type=int, default=8, help="坐标下降最大轮数")
    p.add_argument("--gate-penalty", type=float, default=None,
                   help="硬门禁违约惩罚权重：目标函数减去 W*(max(0,miss-5%%)+max(0,false-1%%))。"
                        "默认：单缓存模式=0（只优化 target_score），联合调优模式=50；"
                        "W>>0.75 时近似「先入可行域再优化分数」的字典序")
    p.add_argument("--sweep-shift", type=float, nargs="*", default=None, metavar="V",
                   help="诊断模式：对起点阈值做全局平移扫描并打印 (miss,false) 前沿后退出，"
                        "可选 3 个值 LO HI STEP（默认 -0.20 0.30 0.01）")
    p.add_argument("--num-samples", type=int, default=None, help="只用前 N 张图（调试）")
    p.add_argument("--box-nms", action="store_true",
                   help="框 NMS 快路径（本脚本仅实现掩码通道，指定则报错退出）")
    p.add_argument("--allow-maskless-boxes", action="store_true",
                   help="与真引擎基线同开同关（默认关，正式口径）")
    p.add_argument("--no-gate", action="store_true", help="消融：关闭存在性门控")
    p.add_argument("--verify-only", action="store_true",
                   help="只用基线阈值跑一遍完整回放并输出报告，不做调优")
    p.add_argument("--compare", type=str, default="",
                   help="对拍基线 .json（eval_golden_v8 / replay_eval 的 --json-output），"
                        "逐图比对 miss/false/ok，diff 全 0 返回 0 否则返回 2")
    p.add_argument("--output", type=str,
                   default=str(_ROOT / "docs" / "tune_class_thresholds_v2.log"))
    p.add_argument("--json-output", type=str, default="")
    p.add_argument("--thresholds-out", type=str, default="",
                   help="输出按类阈值 JSON（默认 <output 主干>_class_thresholds.json；不覆盖基线）")
    return p


# ============================================================
# 对拍
# ============================================================
def verify_against_baseline(result: dict, rows: list[dict], cmp_path: Path) -> int:
    with open(cmp_path, encoding="utf-8") as f:
        base = json.load(f)
    base_rows = {int(r["image_id"]): r for r in base.get("per_image", [])}
    cur_rows = {int(r["image_id"]): r for r in rows}
    diffs: list[str] = []
    dfp_diffs: list[str] = []
    for iid in sorted(set(base_rows) & set(cur_rows)):
        b, r = base_rows[iid], cur_rows[iid]
        if int(b["miss"]) != int(r["miss"]) or int(b["false"]) != int(r["false"]) \
                or bool(b["ok"]) != bool(r["ok"]):
            diffs.append(f"[{iid}] {r.get('file_name', '')} "
                         f"base(miss={b['miss']},false={b['false']},ok={b['ok']}) vs "
                         f"v2(miss={r['miss']},false={r['false']},ok={r['ok']})")
        if "distractor_fp" in b and int(b["distractor_fp"]) != int(r["distractor_fp"]):
            dfp_diffs.append(f"[{iid}] base={b['distractor_fp']} v2={r['distractor_fp']}")
    only_b = sorted(set(base_rows) - set(cur_rows))
    only_c = sorted(set(cur_rows) - set(base_rows))
    bs = base.get("summary", {})
    s = result["summary"]
    print("\n" + "=" * 60)
    print(f"---- 对拍 vs {cmp_path.name} ----")
    print(f"基线 : miss={format_pct(float(bs.get('miss_rate', 0)))} "
          f"false={format_pct(float(bs.get('false_rate', 0)))} "
          f"img_ok={bs.get('image_ok')}/{bs.get('images')} "
          f"dfp={base.get('meta', {}).get('distractor_fp')}")
    print(f"v2   : miss={format_pct(s['miss_rate'])} false={format_pct(s['false_rate'])} "
          f"img_ok={s['image_ok']}/{s['images']} dfp={result['distractor_fp']}")
    if only_b:
        print(f"[WARN] 仅基线有的图 {len(only_b)}: {only_b[:10]}")
    if only_c:
        print(f"[WARN] 仅本次有的图 {len(only_c)}: {only_c[:10]}")
    if dfp_diffs:
        print(f"[WARN] distractor_fp 逐图差异 {len(dfp_diffs)} 条（旧缓存口径差异，"
              f"不参与门禁判定）: {dfp_diffs[:10]}")
    if diffs:
        print(f"[FAIL] 逐图 diff {len(diffs)} 条：")
        for d in diffs[:50]:
            print("  " + d)
        if len(diffs) > 50:
            print(f"  ... {len(diffs) - 50} more")
        return 2
    print(f"[PASS] 逐图 miss/false/ok diff = 0（共 {len(set(base_rows) & set(cur_rows))} 图）")
    return 0


# ============================================================
# 联合调优模式（多缓存 → 一套统一阈值，单文件输出）
# ============================================================
def build_joint_ctx(name: str, cache_dir: Path, args, name_thr: dict,
                    gate_penalty: float) -> dict:
    """加载单个缓存并构建 ReplayEvaluator（口径同 main 单缓存流程）。"""
    meta, records = load_cache(cache_dir)
    if not meta.get("masks"):
        raise SystemExit(f"[ERR] {name}: 缓存不含 mask（dump 用了 --no-masks）: {cache_dir}")
    if str(meta.get("nms_stage", "")) != "pre_nms" or str(meta.get("area_stage", "")) != "pre_area":
        raise SystemExit(f"[ERR] {name}: 缓存不是 pre_nms + pre_area 口径: {cache_dir}")
    dump_k = int(meta.get("full_plan_negatives", 0))
    req_k = args.req_negatives
    if req_k is not None and req_k > dump_k:
        raise SystemExit(f"[ERR] {name}: 请求 K={req_k} > 采集期 K={dump_k}，缓存缺其余干扰类候选")
    eff_k = dump_k if req_k is None else req_k
    if args.num_samples is not None:
        records = records[: args.num_samples]
    dump_conf = float(meta.get("dump_confidence", 0.05))
    cfg = {
        "gate_enabled": bool(meta.get("presence_gate_enabled", True)) and not args.no_gate,
        "gate_thr": float(meta.get("presence_gate_threshold", 0.55)),
        "min_area_ratio": float(meta.get("min_mask_area_ratio", 0.0002)),
        "nms_iou": float(meta.get("nms_iou", 0.7)),
        "max_dets": int(meta.get("max_detections", 100)),
        "cross_iou": float(meta.get("cross_class_box_iou", 0.7)),
        "nms_max_side": int(meta.get("nms_mask_max_side", 288)),
        "dump_conf": dump_conf,
        "default": float(args.default_threshold),
        "allow_maskless": bool(args.allow_maskless_boxes),
    }
    val_dir = Path(args.val_data_dir) if args.val_data_dir else Path(str(meta["val_data_dir"]))
    if not val_dir.is_dir():
        raise SystemExit(f"[ERR] {name}: 验证数据目录不存在: {val_dir}"
                         "（meta 中为服务器路径时请用 --val-data-dir 指定本地目录）")
    ann_name = Path(str(meta.get("annotations_file") or "")).name or None
    ann_file = resolve_annotations_file(val_dir, ann_name)
    _, categories, _images, gt_counts = load_coco_meta(val_dir, ann_file)
    zh_pack = build_zh_to_en(Path(args.translation), Path(args.tool_mapping))
    categories, _ = map_coco_categories(
        categories, zh_pack["zh_to_en"], mode=str(meta.get("zh_to_en_mode", "auto")))
    thr_by_cat = build_id_thresholds(categories, name_thr, cfg["default"])
    prompt_to_cat = {str(n).strip().lower(): int(cid) for cid, n in categories.items()}

    def resolve_thr(prompt: str) -> float:
        key = str(prompt).strip().lower()
        cid = prompt_to_cat.get(key)
        if cid is not None:
            return float(thr_by_cat.get(cid, cfg["default"]))
        return float(name_thr.get(key, cfg["default"]))

    cats = dict(categories)
    p2c = dict(prompt_to_cat)
    next_synth = -1
    states: list[ImageState] = []
    for rec in tqdm(records, desc=f"prepare-{name}"):
        distractors_full = [str(p) for p in (rec.get("distractors") or [])]
        distractors = distractors_full[:eff_k]
        distractor_norm_full = {norm_class_name(p) for p in distractors_full}
        gt_prompts = [p for p in rec["prompts"]
                      if norm_class_name(str(p)) not in distractor_norm_full]
        eff_prompts = [str(p) for p in (*gt_prompts, *distractors)]
        next_synth = ensure_prompt_category_ids(eff_prompts, p2c, cats, next_synth)
        rec2 = dict(rec)
        rec2["prompts"] = eff_prompts
        rec2["distractors"] = distractors
        states.append(ImageState(rec2, gt_counts.get(int(rec["image_id"]), {}), cfg))
    if not states:
        raise SystemExit(f"[ERR] {name}: 缓存为空: {cache_dir}")

    base_map: dict[str, float] = {}
    for st in states:
        for k in st.keys:
            if k not in base_map:
                base_map[k] = resolve_thr(k)
    key_images: dict[str, list[int]] = defaultdict(list)
    for gi, st in enumerate(states):
        for k in st.keys:
            key_images[k].append(gi)
    ev = ReplayEvaluator(states, cfg, p2c, gate_penalty=gate_penalty)
    print(f"  {name}: images={len(states)} K={eff_k} dump_conf={dump_conf} "
          f"candidates={sum(st.n_cand for st in states)}")
    return {"name": name, "cache_dir": cache_dir, "meta": meta, "ev": ev,
            "states": states, "base_map": base_map, "key_images": key_images,
            "dump_conf": dump_conf, "eff_k": eff_k}


def joint_evaluate(ctxs: list[dict], thr_map: dict[str, float]) -> list[dict]:
    return [c["ev"].evaluate_full(thr_map) for c in ctxs]


def joint_obj(ctxs: list[dict]) -> float:
    return sum(c["ev"].total_objective()[0] for c in ctxs)


def joint_coord_descent(ctxs: list[dict], thr_map: dict[str, float],
                        cand_vals: dict[str, list[float]], max_rounds: int,
                        verbose: bool = True) -> tuple[dict[str, float], float, int]:
    """多缓存联合坐标下降：目标 = Σ各缓存 total_objective（含各自门禁惩罚项）。"""
    thr_map = dict(thr_map)
    joint_evaluate(ctxs, thr_map)   # 预热：填充各侧 per_class/img_stats 缓存
    cur = joint_obj(ctxs)
    n_changed = 0
    for rnd in range(max_rounds):
        changed = 0
        for key in sorted(cand_vals):
            imgs = [set(c["key_images"].get(key, [])) for c in ctxs]
            if not any(imgs):
                continue
            old = thr_map.get(key)
            best_v, best_obj = old, cur
            for v in cand_vals[key]:
                if v == old:
                    continue
                thr_map[key] = v
                objs = []
                for c, gset in zip(ctxs, imgs):
                    c["ev"].recompute_key(key, thr_map, sorted(gset))
                    objs.append(c["ev"].total_objective()[0])
                tot = sum(objs)
                if tot > best_obj + 1e-12:
                    best_obj, best_v = tot, v
            if best_v != old:
                thr_map[key] = best_v
                for c, gset in zip(ctxs, imgs):
                    c["ev"].recompute_key(key, thr_map, sorted(gset))
                cur = best_obj
                changed += 1
            else:
                if old is not None:
                    thr_map[key] = old
                for c, gset in zip(ctxs, imgs):
                    if gset:
                        c["ev"].recompute_key(key, thr_map, sorted(gset))
        n_changed += changed
        if verbose:
            print(f"  round {rnd + 1}: changed {changed} keys, joint_obj {cur:.6f}")
        if changed == 0:
            break
    return thr_map, cur, n_changed


def run_joint(args, t_start: float) -> int:
    """联合调优主流程：多缓存 → 多起点联合坐标下降 → 唯一统一阈值文件。"""
    specs: list[tuple[str, Path]] = []
    for spec in args.cache:
        if "=" not in spec:
            print(f"[ERR] --cache 需 NAME=PATH 形式: {spec}")
            return 1
        name, path = spec.split("=", 1)
        name, path = name.strip(), path.strip()
        if not name or not path:
            print(f"[ERR] --cache NAME=PATH 名称/路径不能为空: {spec}")
            return 1
        specs.append((name, Path(path)))
    if len(specs) < 2:
        print("[ERR] 联合调优模式需至少 2 个 --cache（单缓存请用 --cache-dir）")
        return 1
    names = [n for n, _ in specs]
    if len(set(names)) != len(names):
        print(f"[ERR] --cache 名称重复: {names}")
        return 1

    gate_penalty = float(args.gate_penalty)
    thr_path = Path(args.thresholds)
    if not thr_path.is_file():
        print(f"[ERR] 阈值文件不存在: {thr_path}")
        return 1
    name_thr = load_name_thresholds(thr_path)

    n_steps = len(specs) + 2
    ctxs: list[dict] = []
    for i, (name, cdir) in enumerate(specs, 1):
        print(f"[{i}/{n_steps}] 加载缓存 {name}: {cdir}")
        ctxs.append(build_joint_ctx(name, cdir, args, name_thr, gate_penalty))

    dump_conf = min(c["dump_conf"] for c in ctxs)
    default = float(args.default_threshold)
    all_keys = sorted(set().union(*(set(c["base_map"]) for c in ctxs)))
    prod_map = {k: float(name_thr.get(k, next(
        (c["base_map"][k] for c in ctxs if k in c["base_map"]), default))) for k in all_keys}

    grid = sorted({round(float(x), 4) for x in args.threshold_grid})
    if not args.no_extend_grid:
        base_vals = {round(float(v), 4) for v in name_thr.values() if v >= dump_conf - 1e-9}
        grid = sorted(set(grid) | base_vals)
    grid = [g for g in grid if g >= dump_conf - 1e-9]
    if not grid:
        print(f"[ERR] 阈值网格全部低于采集下界 dump_confidence={dump_conf}")
        return 1

    # ---- 各缓存单独坐标下降得单侧解（仅作多起点，不落盘）----
    print(f"[{len(specs) + 1}/{n_steps}] 单侧预调优（起点=production，仅作联合调优起点）")
    side_cand = {k: sorted({round(prod_map[k], 4)} | set(grid)) for k in all_keys}
    side_sols: dict[str, dict[str, float]] = {}
    for c in ctxs:
        m, obj, n_ch = joint_coord_descent([c], prod_map, side_cand,
                                           int(args.max_rounds), verbose=False)
        side_sols[c["name"]] = m
        s = c["ev"].evaluate_full(m)["summary"]
        print(f"  {c['name']}: obj {obj:.6f} miss {s['miss_rate']:.2%} "
              f"false {s['false_rate']:.2%}（{n_ch} 键变化）")

    starts: dict[str, dict[str, float]] = {"production": prod_map}
    for c in ctxs:
        starts[f"{c['name'].strip().lower()}_only"] = {
            k: float(side_sols[c["name"]].get(k, prod_map[k])) for k in all_keys}
    starts["max_sides"] = {k: max(float(side_sols[c["name"]].get(k, prod_map[k]))
                                  for c in ctxs) for k in all_keys}
    starts["min_sides"] = {k: min(float(side_sols[c["name"]].get(k, prod_map[k]))
                                  for c in ctxs) for k in all_keys}

    cand_vals: dict[str, list[float]] = {}
    for k in all_keys:
        vals = {round(prod_map[k], 4)}
        for sol in side_sols.values():
            if k in sol and float(sol[k]) >= dump_conf - 1e-9:
                vals.add(round(float(sol[k]), 4))
        vals.update(grid)
        cand_vals[k] = sorted(vals)

    print(f"[{n_steps}/{n_steps}] 联合坐标下降（{len(starts)} 起点 × {len(all_keys)} 键，"
          f"gate_penalty={gate_penalty:g}）")
    best: tuple[str, dict[str, float], float] | None = None
    results: dict[str, dict] = {}
    for sname, smap in starts.items():
        m, obj, n_ch = joint_coord_descent(ctxs, smap, cand_vals,
                                           int(args.max_rounds), verbose=False)
        rs = joint_evaluate(ctxs, m)
        results[sname] = {"obj": obj, "changed": n_ch,
                          "sides": {c["name"]: r["summary"] for c, r in zip(ctxs, rs)}}
        detail = " | ".join(f"{c['name']} miss {r['summary']['miss_rate']:.2%} "
                            f"false {r['summary']['false_rate']:.2%}"
                            for c, r in zip(ctxs, rs))
        print(f"  起点 {sname}: joint_obj {obj:.6f} | {detail}")
        if best is None or obj > best[2] + 1e-12:
            best = (sname, m, obj)

    sname, unified, obj = best
    print(f"最优起点: {sname}（joint_obj {obj:.6f}）")
    rs = joint_evaluate(ctxs, unified)
    gates: dict[str, bool] = {}
    for c, r in zip(ctxs, rs):
        s = r["summary"]
        ok = (s["fn"] <= int(s["gt"] * MAX_MISS_RATE)
              and s["fp"] <= int(s["gt"] * TARGET_FALSE_RATE))
        gates[c["name"]] = ok
        print(f"{c['name']}: miss {s['miss_rate']:.2%} (FN{s['fn']}) "
              f"false {s['false_rate']:.2%} (FP{s['fp']}) score {s['score']:.4f} "
              f"img_ok {s['image_ok']}/{s['images']} gate {'PASS' if ok else 'FAIL'}")

    # ---- 唯一统一阈值文件（`_` 前缀键为溯源元数据）----
    out_thr = Path(args.thresholds_out) if args.thresholds_out else \
        Path(args.output).with_name("class_thresholds_unified.json")
    payload = {k: round(float(v), 4) for k, v in sorted(unified.items())}
    thr_meta: dict = {
        "_comment": ("SAM3 按类统一阈值；由 tune_class_thresholds_v2.py 联合调优模式"
                     "（多缓存联合坐标下降，一套配置对所有 K 生效）产出；"
                     f"objective=Σ(1-{TUNE_MISS_WEIGHT}*miss-{TUNE_FALSE_WEIGHT}*false"
                     f"-{gate_penalty:g}*门禁违约量)；"
                     "_ 前缀键为溯源元数据，其余键为 类名->阈值。"),
        "_generated_at": datetime.now(TZ_CN).isoformat(timespec="seconds"),
        "_script": "tune_class_thresholds_v2.py",
        "_mode": "joint",
        "_start": sname,
        "_joint_obj": round(obj, 6),
        "_gate_penalty": gate_penalty,
        "_base_thresholds": str(thr_path),
    }
    for c, r in zip(ctxs, rs):
        tag = c["name"].strip().lower()
        thr_meta[f"_cache_{tag}"] = str(c["cache_dir"].resolve())
        thr_meta[f"_miss_rate_{tag}"] = round(float(r["summary"]["miss_rate"]), 6)
        thr_meta[f"_false_rate_{tag}"] = round(float(r["summary"]["false_rate"]), 6)
        thr_meta[f"_gate_{tag}"] = bool(gates[c["name"]])
    out_thr.parent.mkdir(parents=True, exist_ok=True)
    out_thr.write_text(json.dumps({**thr_meta, **payload}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    print(f"[OK] 统一阈值 -> {out_thr}（{len(payload)} 键）")

    if args.json_output:
        json_path = Path(args.json_output)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps({
            "meta": thr_meta,
            "best_start": sname,
            "starts": {k: {"obj": v["obj"], "changed": v["changed"],
                           "sides": {cn: {kk: cs[kk] for kk in
                                          ("miss_rate", "false_rate", "fn", "fp",
                                           "score", "image_ok")}
                                     for cn, cs in v["sides"].items()}}
                       for k, v in results.items()},
            "sides": {c["name"]: {"summary": r["summary"], "gate": gates[c["name"]],
                                  "per_class": {str(k): v for k, v in r["per_class"].items()}}
                      for c, r in zip(ctxs, rs)},
            "thresholds_unified": payload,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] json -> {json_path}")

    log_lines = [f"unified thresholds | caches={names} | start={sname} | "
                 f"joint_obj={obj:.6f} | gate_penalty={gate_penalty:g}"]
    for c, r in zip(ctxs, rs):
        s = r["summary"]
        log_lines.append(f"{c['name']}: " + json.dumps(
            {k: s[k] for k in ("miss_rate", "false_rate", "fn", "fp", "score",
                               "image_ok", "images")}, ensure_ascii=False)
            + f" gate={'PASS' if gates[c['name']] else 'FAIL'}")
    log_lines.append("starts:")
    for sn, v in results.items():
        log_lines.append(f"  {sn}: obj={v['obj']:.6f} changed={v['changed']}")
    log_lines.append(f"elapsed={time.time() - t_start:.1f}s")
    out_log = Path(args.output)
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"[OUT] report: {out_log}")
    return 0


# ============================================================
# 输出
# ============================================================
def build_per_image_rows(states: list[ImageState], ev: ReplayEvaluator) -> list[dict]:
    rows: list[dict] = []
    for gi, st in enumerate(states):
        m, f, d = ev.img_stats[gi]
        rows.append({
            "image_id": st.image_id,
            "file_name": st.file_name,
            "ok": (m == 0 and f == 0),
            "miss": int(m),
            "false": int(f),
            "distractor_fp": int(d),
            "per_class": {str(k): v for k, v in ev.per_class[gi].items()},
            "tile_enabled": False,
        })
    return rows


def write_outputs(out_path: Path, args, meta: dict, cfg: dict, grid: list[float],
                  base_map: dict[str, float], final_map: dict[str, float],
                  changes: list[dict], rounds: list[dict],
                  base_result: dict, final_result: dict, rows: list[dict],
                  cats: dict[int, str], translation: dict[str, str],
                  t_start: float, *, tuned: bool) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(args.json_output) if args.json_output else out_path.with_suffix(".json")
    thr_out = Path(args.thresholds_out) if args.thresholds_out else out_path.with_name(
        f"{out_path.stem}_class_thresholds.json")

    summary = final_result["summary"]
    base_s = base_result["summary"]
    changed_keys = sorted({c["key"] for c in changes})
    pc_base = base_result["per_class"]
    pc_fin = final_result["per_class"]

    lines: list[str] = []
    lines.append("SAM3 按类阈值坐标下降调优 (L3, 候选缓存离线回放)")
    lines.append("=" * 78)
    lines.append(f"finished_at : {datetime.now(TZ_CN).isoformat(timespec='seconds')}")
    lines.append(f"mode        : {'coordinate-descent' if tuned else 'verify-only'} | "
                 f"mask_nms=True gate={cfg['gate_enabled']}({cfg['gate_thr']}) tile=off")
    lines.append(f"cache       : {args.cache_dir} (K={meta.get('full_plan_negatives')} "
                 f"dump_conf={cfg['dump_conf']} weights={meta.get('weights')})")
    lines.append(f"base thr    : {args.thresholds} (default={cfg['default']})")
    lines.append(f"grid({len(grid)})    : {grid}")
    lines.append(f"objective   : target_score = 1 - {TUNE_MISS_WEIGHT}*miss - "
                 f"{TUNE_FALSE_WEIGHT}*false（同分取平台中位档 median_low）")
    lines.append(f"gate        : miss<={format_pct(MAX_MISS_RATE)} 且 "
                 f"false<={format_pct(TARGET_FALSE_RATE)}")
    lines.append(f"elapsed     : {time.time() - t_start:.1f}s")
    lines.append("")
    lines.append("---- Overall (count-based) ----")
    lines.append(f"{'':<10}{'miss':>10}{'false':>10}{'FN':>7}{'FP':>6}"
                 f"{'img_ok':>12}{'target':>11}{'dfp':>6}{'gate':>7}")
    for tag, r in (("baseline", base_result), ("tuned", final_result)):
        s = r["summary"]
        lines.append(f"{tag:<10}{format_pct(s['miss_rate']):>10}"
                     f"{format_pct(s['false_rate']):>10}{s['fn']:>7}{s['fp']:>6}"
                     f"{str(s['image_ok']) + '/' + str(s['images']):>12}"
                     f"{r['target_score']:>11.6f}{r['distractor_fp']:>6}"
                     f"{'PASS' if r['quality_gate']['promote_ok'] else 'FAIL':>7}")
    lines.append("")
    lines.append(f"quality_gate reasons: baseline="
                 f"{base_result['quality_gate']['reasons'] or '-'} | "
                 f"tuned={final_result['quality_gate']['reasons'] or '-'}")
    gt_denom = max(int(summary["gt"]), 1)
    fn_budget = int(MAX_MISS_RATE * gt_denom)
    fp_budget = int(TARGET_FALSE_RATE * gt_denom)
    lines.append(f"预算: FN<={fn_budget} (当前 {summary['fn']}, "
                 f"需再降 {max(0, summary['fn'] - fn_budget)}) | "
                 f"FP<={fp_budget} (当前 {summary['fp']}, "
                 f"需再降 {max(0, summary['fp'] - fp_budget)})")
    lines.append("注意: 回放不含 tile；最终裁决须真引擎开 tile 复核"
                 "（false 门禁预留 ~0.2pp tile 余量）")
    lines.append("")
    if rounds:
        lines.append("---- Rounds ----")
        for r in rounds:
            lines.append(f"round {r['round']}: changed={r['changed']} evals={r['evals']} "
                         f"obj={r['obj']:.6f} FN={r['fn']} FP={r['fp']} [{r['seconds']}s]")
        lines.append("")
    lines.append("---- Per-class (tuned) ----")
    lines.append(f"{'class':<40}{'GT':>5}{'FN':>5}{'FP':>5}{'thr_base':>9}{'thr_new':>9}"
                 f"{'chg':>5}")
    for cid in sorted(set(pc_base) | set(pc_fin)):
        b = pc_base.get(cid, {"gt": 0, "fn": 0, "fp": 0})
        f = pc_fin.get(cid, {"gt": 0, "fn": 0, "fp": 0})
        if not b.get("gt", 0) and not f.get("gt", 0) and not f.get("fp", 0):
            continue
        name = str(cats.get(cid, str(cid)))
        key = name.strip().lower()
        tb = float(base_map.get(key, cfg["default"]))
        tn = float(final_map.get(key, cfg["default"]))
        mark = "*" if key in changed_keys else ""
        lines.append(f"{display_name(name, translation):<40}{int(f.get('gt', 0)):>5}"
                     f"{int(f.get('fn', 0)):>5}{int(f.get('fp', 0)):>5}"
                     f"{tb:>9.2f}{tn:>9.2f}{mark:>5}")
    lines.append("")
    lines.append(f"---- Changed thresholds ({len(changes)}) ----")
    for c in changes:
        lines.append(f"round{c['round']}: {c['key']} {c['from']:.2f} -> {c['to']:.2f} "
                     f"(obj {c['obj_before']:.6f} -> {c['obj_after']:.6f})")
    if not changes:
        lines.append("(none)")
    lines.append("")
    lines.append("---- Per-image mismatches (tuned) ----")
    n_bad = 0
    for row in rows:
        if row["ok"]:
            continue
        n_bad += 1
        lines.append(f"[{row['image_id']}] {row['file_name']} miss={row['miss']} "
                     f"false={row['false']} distractor_fp={row['distractor_fp']}")
    if n_bad == 0:
        lines.append("(all images ok)")
    report = "\n".join(lines)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "meta": {
                "mode": "tune_v2" if tuned else "verify",
                "finished_at": datetime.now(TZ_CN).isoformat(timespec="seconds"),
                "cache_dir": str(args.cache_dir),
                "cache_meta": meta,
                "thresholds_base": str(args.thresholds),
                "default_threshold": cfg["default"],
                "threshold_grid": grid,
                "objective": f"1-{TUNE_MISS_WEIGHT}*miss-{TUNE_FALSE_WEIGHT}*false",
                "gate_penalty": float(args.gate_penalty),
                "gate_penalty_term": (f"-{float(args.gate_penalty)}*(max(0,miss-{MAX_MISS_RATE})"
                                      f"+max(0,false-{TARGET_FALSE_RATE}))"
                                      if float(args.gate_penalty) else "off"),
                "tie_break": "median_low",
                "max_rounds": int(args.max_rounds),
                "rounds": rounds,
                "allow_maskless_boxes": cfg["allow_maskless"],
                "gate_enabled": cfg["gate_enabled"],
                "quality_gate_base": base_result["quality_gate"],
                "quality_gate": final_result["quality_gate"],
                "target_score_base": base_result["target_score"],
                "target_score": final_result["target_score"],
                "distractor_fp_base": base_result["distractor_fp"],
                "distractor_fp": final_result["distractor_fp"],
                "distractor_hit_images": final_result["distractor_hit_images"],
                "distractor_prompts_total": final_result["distractor_prompts_total"],
                "elapsed_seconds": round(time.time() - t_start, 1),
            },
            "summary_base": base_s,
            "summary": summary,
            "changes": changes,
            "thresholds_base": base_map,
            "thresholds_tuned": final_map,
            "per_class_base": {str(k): v for k, v in pc_base.items()},
            "per_class": {str(k): v for k, v in pc_fin.items()},
            "per_image": rows,
        }, f, ensure_ascii=False, indent=2)

    # ---- 阈值输出：新文件（基线不动）。键 = 基线原始键名（保留内部空白）+ 新增 key ----
    with open(Path(args.thresholds), encoding="utf-8") as f:
        raw = json.load(f)
    out_json: dict = {
        "_comment": ("SAM3 按类阈值；由 tune_class_thresholds_v2.py 在候选缓存离线回放"
                     "（full-plan 负采样 + 计数门禁口径）下坐标下降调优得到；"
                     f"objective=1-{TUNE_MISS_WEIGHT}*miss-{TUNE_FALSE_WEIGHT}*false, "
                     f"gate: miss<={MAX_MISS_RATE}, false<={TARGET_FALSE_RATE}；"
                     "键名须与 translation.yaml / COCO 英文 prompt 一致（保留内部空白）；"
                     "回放不含 tile，最终须真引擎开 tile 复核。"),
        "_generated_at": datetime.now(TZ_CN).isoformat(timespec="seconds"),
        "_cache_dir": str(args.cache_dir),
        "_base_thresholds": str(args.thresholds),
        "_miss_rate": round(float(summary["miss_rate"]), 6),
        "_false_rate": round(float(summary["false_rate"]), 6),
        "_target_score": round(float(final_result["target_score"]), 6),
        "_promote_ok": bool(final_result["quality_gate"]["promote_ok"]),
        "_changed": changed_keys,
    }
    written: set[str] = set()
    for k_orig, v in raw.items():
        if str(k_orig).startswith("_"):
            continue
        key = str(k_orig).strip().lower()
        written.add(key)
        try:
            out_json[str(k_orig)] = round(float(final_map.get(key, float(v))), 4)
        except (TypeError, ValueError):
            out_json[str(k_orig)] = v
    for key in sorted(set(final_map) - written):
        out_json[key] = round(float(final_map[key]), 4)
    with open(thr_out, "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    print(report)
    print(f"\n[OUT] report: {out_path}")
    print(f"[OUT] json  : {json_path}")
    print(f"[OUT] 阈值  : {thr_out}（新文件；基线 {args.thresholds} 未修改）")


# ============================================================
# 主流程
# ============================================================
def main() -> int:
    args = build_arg_parser().parse_args()
    t_start = time.time()

    if args.box_nms:
        print("[ERR] 本脚本仅实现掩码 NMS 通道（正式口径）；框 NMS 请用 replay_eval.py --box-nms")
        return 1

    # ---- 模式分流：--cache（联合调优，多缓存一套统一阈值） / --cache-dir（单缓存）----
    if args.cache:
        if args.cache_dir:
            print("[ERR] --cache（联合调优）与 --cache-dir（单缓存）互斥")
            return 1
        if args.gate_penalty is None:
            args.gate_penalty = 50.0
        return run_joint(args, t_start)
    if not args.cache_dir:
        print("[ERR] 需指定 --cache-dir（单缓存模式）或 --cache NAME=PATH（联合调优模式，可多次）")
        return 1
    if args.gate_penalty is None:
        args.gate_penalty = 0.0

    cache_dir = Path(args.cache_dir)
    meta, records = load_cache(cache_dir)
    thr_path = Path(args.thresholds)
    if not thr_path.is_file():
        print(f"[ERR] 阈值文件不存在: {thr_path}")
        return 1
    if not meta.get("masks"):
        print("[ERR] 缓存不含 mask（dump 用了 --no-masks），无法走掩码 NMS 回放")
        return 1
    if str(meta.get("nms_stage", "")) != "pre_nms" or str(meta.get("area_stage", "")) != "pre_area":
        print("[ERR] 缓存不是 pre_nms + pre_area 口径（旧版 dump）：高阈值回放会系统性少检，"
              "请用新版 dump_candidates.py 重新采集")
        return 1

    dump_k = int(meta.get("full_plan_negatives", 0))
    req_k = args.req_negatives
    if req_k is not None:
        if req_k < 0:
            print("[ERR] --full-plan-negatives 不能为负")
            return 1
        if req_k > dump_k:
            print(f"[ERR] 请求 K={req_k} > 采集期 K={dump_k}，缓存缺其余干扰类候选，"
                  f"请用 --full-plan-negatives {req_k} 重新 dump_candidates")
            return 1
    eff_k = dump_k if req_k is None else req_k
    if args.num_samples is not None:
        records = records[: args.num_samples]

    dump_conf = float(meta.get("dump_confidence", 0.05))
    cfg = {
        "gate_enabled": bool(meta.get("presence_gate_enabled", True)) and not args.no_gate,
        "gate_thr": float(meta.get("presence_gate_threshold", 0.55)),
        "min_area_ratio": float(meta.get("min_mask_area_ratio", 0.0002)),
        "nms_iou": float(meta.get("nms_iou", 0.7)),
        "max_dets": int(meta.get("max_detections", 100)),
        "cross_iou": float(meta.get("cross_class_box_iou", 0.7)),
        "nms_max_side": int(meta.get("nms_mask_max_side", 288)),
        "dump_conf": dump_conf,
        "default": float(args.default_threshold),
        "allow_maskless": bool(args.allow_maskless_boxes),
    }

    grid = sorted({round(float(x), 4) for x in args.threshold_grid})
    name_thr = load_name_thresholds(thr_path)
    if not args.no_extend_grid:
        base_vals = {round(float(v), 4) for v in name_thr.values() if v >= dump_conf - 1e-9}
        added = sorted(base_vals - set(grid))
        grid = sorted(set(grid) | base_vals)
        if added:
            print(f"[INFO] 网格并入基线阈值 {len(added)} 档: {added}")
    grid = [g for g in grid if g >= dump_conf - 1e-9]
    if not grid:
        print(f"[ERR] 阈值网格全部低于采集下界 dump_confidence={dump_conf}")
        return 1
    below = sorted({k for k, v in name_thr.items() if v < dump_conf - 1e-9})
    if below:
        print(f"[WARN] {len(below)} 个基线类阈值低于采集下界 {dump_conf}（回放对这些类不精确，"
              f"且不进入网格）: {below[:8]}{' ...' if len(below) > 8 else ''}")

    # ---- 验证元数据（本地路径可覆盖 meta 中的服务器路径）----
    val_dir = Path(args.val_data_dir) if args.val_data_dir else Path(str(meta["val_data_dir"]))
    if not val_dir.is_dir():
        print(f"[ERR] 验证数据目录不存在: {val_dir}"
              "（meta 中为服务器路径时请用 --val-data-dir 指定本地目录）")
        return 1
    ann_name = Path(str(meta.get("annotations_file") or "")).name or None
    ann_file = resolve_annotations_file(val_dir, ann_name)
    if not ann_file.is_file():
        print(f"[ERR] 找不到验证标注文件: {ann_file}")
        return 1
    _, categories, _images, gt_counts = load_coco_meta(val_dir, ann_file)
    zh_pack = build_zh_to_en(Path(args.translation), Path(args.tool_mapping))
    categories, _zh_info = map_coco_categories(
        categories, zh_pack["zh_to_en"], mode=str(meta.get("zh_to_en_mode", "auto")))
    thr_by_cat = build_id_thresholds(categories, name_thr, cfg["default"])
    prompt_to_cat = {str(n).strip().lower(): int(cid) for cid, n in categories.items()}
    translation = load_translation(Path(args.translation))

    # 与 replay_eval 同构：resolve_thr 引用 GT-only prompt_to_cat（synth 注册前构建），
    # distractor 的 cid 查不到 → 走 name_thr 类名层 ⇒ 调优只需按类名键写阈值
    def resolve_thr(prompt: str) -> float:
        key = str(prompt).strip().lower()
        cid = prompt_to_cat.get(key)
        if cid is not None:
            return float(thr_by_cat.get(cid, cfg["default"]))
        return float(name_thr.get(key, cfg["default"]))

    # ---- 预计算：K 覆盖下的 prompts / synth id 注册 / ImageState ----
    cats = dict(categories)
    p2c = dict(prompt_to_cat)
    next_synth_id = -1
    states: list[ImageState] = []
    for rec in tqdm(records, desc="prepare"):
        distractors_full = [str(p) for p in (rec.get("distractors") or [])]
        distractors = distractors_full[:eff_k]
        distractor_norm_full = {norm_class_name(p) for p in distractors_full}
        gt_prompts = [p for p in rec["prompts"]
                      if norm_class_name(str(p)) not in distractor_norm_full]
        eff_prompts = [str(p) for p in (*gt_prompts, *distractors)]
        # 注册口径与 replay_eval 一致（ensure 内部 strip().lower()，保留内部空白）
        next_synth_id = ensure_prompt_category_ids(eff_prompts, p2c, cats, next_synth_id)
        rec2 = dict(rec)
        rec2["prompts"] = eff_prompts
        rec2["distractors"] = distractors
        states.append(ImageState(rec2, gt_counts.get(int(rec["image_id"]), {}), cfg))

    if not states:
        print("[ERR] 缓存为空")
        return 1

    # ---- 阈值映射（key = strip().lower() 缓存键；起点 = 基线阈值）----
    base_map: dict[str, float] = {}
    for st in states:
        for k in st.keys:
            if k not in base_map:
                base_map[k] = resolve_thr(k)
    for k, v in name_thr.items():
        base_map.setdefault(k, float(v))
    tunable = sorted({k for st in states for k in st.keys})
    key_images: dict[str, list[int]] = defaultdict(list)
    for gi, st in enumerate(states):
        for k in st.keys:
            key_images[k].append(gi)

    print(f"Cache: {cache_dir} | images={len(states)} K={eff_k}"
          f"{'' if eff_k == dump_k else f'(采集K={dump_k})'} dump_conf={dump_conf} "
          f"candidates={sum(st.n_cand for st in states)}")
    print(f"Thresholds: {thr_path} ({len(name_thr)} 类) default={cfg['default']}")
    print(f"Grid({len(grid)}): {grid}")
    print(f"Keys: 可调 {len(tunable)} / 映射 {len(base_map)} | "
          f"max_images_per_key={max(len(v) for v in key_images.values())}")
    print(f"Replay: mask_nms=True gate={'on' if cfg['gate_enabled'] else 'off'}"
          f"({cfg['gate_thr']}) min_area={cfg['min_area_ratio']} nms_iou={cfg['nms_iou']} "
          f"cross_iou={cfg['cross_iou']} max_dets={cfg['max_dets']} "
          f"allow_maskless={cfg['allow_maskless']} tile=off(不可回放)")
    print(f"Objective: 1-{TUNE_MISS_WEIGHT}*miss-{TUNE_FALSE_WEIGHT}*false"
          + (f" - {args.gate_penalty:g}*(max(0,miss-{MAX_MISS_RATE})"
             f"+max(0,false-{TARGET_FALSE_RATE}))  [硬门禁惩罚]"
             if args.gate_penalty else "  [无门禁惩罚]"))

    ev = ReplayEvaluator(states, cfg, p2c, gate_penalty=args.gate_penalty)

    # ---- 基线完整评估（自检 + 调优起点）----
    base_result = ev.evaluate_full(base_map)
    base_rows = build_per_image_rows(states, ev)
    bs = base_result["summary"]
    print(f"\n[BASE] miss={format_pct(bs['miss_rate'])} false={format_pct(bs['false_rate'])} "
          f"img_ok={bs['image_ok']}/{bs['images']} FN={bs['fn']} FP={bs['fp']} "
          f"target_score={base_result['target_score']:.6f} "
          f"gate={'PASS' if base_result['quality_gate']['promote_ok'] else 'FAIL'}"
          f"({','.join(base_result['quality_gate']['reasons']) or '-'}) "
          f"dfp={base_result['distractor_fp']} [{time.time() - t_start:.1f}s]")

    # ---- 诊断：全局平移前沿扫描（判断双门禁能否由阈值单独达成）----
    if args.sweep_shift is not None:
        vals = [float(v) for v in args.sweep_shift]
        while len(vals) < 3:
            vals.append((-0.20, 0.30, 0.01)[len(vals)])
        lo, hi, step = vals[0], vals[1], vals[2]
        if step <= 0 or hi < lo:
            print("[ERR] --sweep-shift 需 LO HI STEP 且 STEP>0, HI>=LO")
            return 1
        n_pts = int(round((hi - lo) / step)) + 1
        print(f"\n[SWEEP] 起点阈值全体平移 delta∈[{lo:+.2f},{hi:+.2f}] step={step} "
              f"({n_pts} 点；截断到 [{dump_conf},0.99])")
        feas = 0
        for i in range(n_pts):
            delta = round(lo + i * step, 6)
            shifted = {k: float(min(0.99, max(dump_conf, v + delta)))
                       for k, v in base_map.items()}
            res = ev.evaluate_full(shifted)
            s = res["summary"]
            ok = bool(res["quality_gate"]["promote_ok"])
            feas += int(ok)
            print(f"[SWEEP] delta={delta:+.2f} miss={format_pct(s['miss_rate'])} "
                  f"false={format_pct(s['false_rate'])} FN={s['fn']} FP={s['fp']} "
                  f"img_ok={s['image_ok']}/{s['images']} ts={res['target_score']:.4f} "
                  f"gate={'PASS' if ok else 'FAIL'}")
        print(f"[SWEEP] 双门禁可行点 {feas}/{n_pts}；"
              f"预算 FN<={round(MAX_MISS_RATE * ev.gt_denom)} "
              f"FP<={round(TARGET_FALSE_RATE * ev.gt_denom)}")
        return 0

    if args.compare:
        cmp_path = Path(args.compare)
        if not cmp_path.is_file():
            print(f"[ERR] 对拍基线不存在: {cmp_path}")
            return 1
        rc = verify_against_baseline(base_result, base_rows, cmp_path)
        if rc != 0:
            return rc

    if args.verify_only:
        write_outputs(Path(args.output), args, meta, cfg, grid, base_map, base_map, [], [],
                      base_result, base_result, base_rows, cats, translation, t_start,
                      tuned=False)
        return 0

    # ---- 坐标下降 ----
    cur_map = dict(base_map)
    cur_obj, cur_fn, cur_fp = ev.total_objective()
    changes: list[dict] = []
    rounds: list[dict] = []
    for rnd in range(1, int(args.max_rounds) + 1):
        t_rnd = time.time()
        n_changed = 0
        n_evals = 0
        for key in tqdm(tunable, desc=f"round{rnd}", leave=False):
            imgs = key_images.get(key) or []
            if not imgs:
                continue
            cur_val = float(cur_map.get(key, cfg["default"]))
            best_obj = None
            winners: list[float] = []
            obj_at_cur = None
            for thr in grid:
                cur_map[key] = thr
                obj, fn, fp = ev.recompute_key(key, cur_map, imgs)
                n_evals += len(imgs)
                if best_obj is None or obj > best_obj + 1e-12:
                    best_obj = obj
                    winners = [thr]
                elif abs(obj - best_obj) <= 1e-12:
                    winners.append(thr)
                if abs(thr - cur_val) < 1e-12:
                    obj_at_cur = obj
            # 平台中位档 tie-break；当前值同在最优平台 → 保持不变（避免抖动）
            chosen = float(statistics.median_low(winners))
            if obj_at_cur is not None and abs(best_obj - obj_at_cur) <= 1e-12:
                chosen = cur_val
            if abs(chosen - cur_val) > 1e-12:
                changes.append({"round": rnd, "key": key, "from": round(cur_val, 4),
                                "to": round(chosen, 4), "obj_before": round(cur_obj, 8),
                                "obj_after": round(float(best_obj), 8)})
                cur_map[key] = chosen
                cur_obj, cur_fn, cur_fp = ev.recompute_key(key, cur_map, imgs)
                n_changed += 1
            else:
                cur_map[key] = cur_val
                ev.recompute_key(key, cur_map, imgs)   # 恢复当前配置下的逐图计数缓存
        rounds.append({"round": rnd, "changed": n_changed, "evals": n_evals,
                       "obj": round(cur_obj, 8), "fn": int(cur_fn), "fp": int(cur_fp),
                       "seconds": round(time.time() - t_rnd, 1)})
        print(f"[ROUND {rnd}] changed={n_changed} evals={n_evals} obj={cur_obj:.6f} "
              f"FN={cur_fn} FP={cur_fp} [{time.time() - t_rnd:.1f}s]")
        if n_changed == 0:
            print(f"[ROUND {rnd}] 收敛（无 key 变化）")
            break

    final_result = ev.evaluate_full(cur_map)
    final_rows = build_per_image_rows(states, ev)
    fs = final_result["summary"]
    print(f"\n[FINAL] miss={format_pct(fs['miss_rate'])} false={format_pct(fs['false_rate'])} "
          f"img_ok={fs['image_ok']}/{fs['images']} FN={fs['fn']} FP={fs['fp']} "
          f"target_score={final_result['target_score']:.6f} "
          f"gate={'PASS' if final_result['quality_gate']['promote_ok'] else 'FAIL'}"
          f"({','.join(final_result['quality_gate']['reasons']) or '-'}) "
          f"dfp={final_result['distractor_fp']} [{time.time() - t_start:.1f}s]")

    write_outputs(Path(args.output), args, meta, cfg, grid, base_map, cur_map, changes,
                  rounds, base_result, final_result, final_rows, cats, translation,
                  t_start, tuned=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
