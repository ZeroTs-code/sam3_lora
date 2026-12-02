"""Gradio segment_image 与 validate 脚本共用的 NMS / 掩码工具（不加载模型、不启动 Gradio）。

后处理默认值来自 configs/gradio_inference.yaml；环境变量 SAM3_* 可覆盖。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage

from sam3.perflib.nms import nms_masks

_ROOT = Path(__file__).resolve().parent.parent.parent  # 包根（examples/infer 的上两级）
_DEFAULT_INFERENCE_CONFIG = _ROOT / "examples" / "configs" / "gradio_inference.yaml"

# 硬编码兜底（配置文件缺失时）
_FALLBACK = {
    "cross_class_box_iou": 0.7,
    "min_mask_area_ratio": 0.0002,
    "multi_prompt_nms_iou": 0.7,
    "multi_prompt_max_detections": 100,
    "nms_mask_max_side": 288,
    "prompt_presence_gate": True,
    "prompt_presence_gate_threshold": 0.55,
    "max_image_side": 1920,
}


def load_inference_config(path: str | Path | None = None) -> dict:
    """读取推理后处理配置。优先级：环境变量 > YAML > 硬编码兜底。"""
    cfg = dict(_FALLBACK)
    cfg_path = Path(
        path
        or os.environ.get("SAM3_INFERENCE_CONFIG", "")
        or str(_DEFAULT_INFERENCE_CONFIG)
    )
    if cfg_path.is_file():
        try:
            import yaml

            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            if isinstance(data, dict):
                cfg.update({k: v for k, v in data.items() if v is not None})
        except Exception as e:
            print(f"[WARN] 读取推理配置失败 {cfg_path}: {e}，使用内置默认")

    def _env_float(name: str, key: str) -> None:
        if name in os.environ and str(os.environ[name]).strip() != "":
            cfg[key] = float(os.environ[name])

    def _env_int(name: str, key: str) -> None:
        if name in os.environ and str(os.environ[name]).strip() != "":
            cfg[key] = int(os.environ[name])

    def _env_bool(name: str, key: str) -> None:
        if name in os.environ and str(os.environ[name]).strip() != "":
            cfg[key] = str(os.environ[name]).strip().lower() not in ("0", "false", "no", "off")

    _env_float("SAM3_CROSS_CLASS_BOX_IOU", "cross_class_box_iou")
    _env_float("SAM3_MIN_MASK_AREA_RATIO", "min_mask_area_ratio")
    _env_float("SAM3_PROMPT_PRESENCE_GATE_THRESHOLD", "prompt_presence_gate_threshold")
    _env_int("SAM3_MAX_IMAGE_SIDE", "max_image_side")
    _env_bool("SAM3_PROMPT_PRESENCE_GATE", "prompt_presence_gate")

    cfg["_config_path"] = str(cfg_path) if cfg_path.is_file() else ""
    return cfg


INFERENCE_CFG = load_inference_config()

NMS_MASK_MAX_SIDE = int(INFERENCE_CFG["nms_mask_max_side"])
MULTI_PROMPT_MAX_DETECTIONS = int(INFERENCE_CFG["multi_prompt_max_detections"])
MULTI_PROMPT_NMS_IOU = float(INFERENCE_CFG["multi_prompt_nms_iou"])
# 跨提示词：同一物体被多个类别同时命中时，用框 IoU 互斥，只留更高分
CROSS_CLASS_BOX_IOU = float(INFERENCE_CFG["cross_class_box_iou"])
MIN_MASK_AREA_RATIO = float(INFERENCE_CFG["min_mask_area_ratio"])
PROMPT_PRESENCE_GATE_ENABLED = bool(INFERENCE_CFG["prompt_presence_gate"])
PROMPT_PRESENCE_GATE_THRESHOLD = float(INFERENCE_CFG["prompt_presence_gate_threshold"])
MAX_IMAGE_SIDE = int(INFERENCE_CFG["max_image_side"])


def box_iou_xyxy(a, b) -> float:
    """axis-aligned box IoU；box 为 [x1,y1,x2,y2]。"""
    ax1, ay1, ax2, ay2 = (float(a[0]), float(a[1]), float(a[2]), float(a[3]))
    bx1, by1, bx2, by2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def suppress_cross_class_box_overlaps(detections, box_iou_thr: float = CROSS_CLASS_BOX_IOU):
    """
    不同提示词、框高度重叠 → 视为同一物体，只保留置信度最高的那条。
    同提示词多实例不在这里互斥（仍由掩码 NMS 处理）。
    """
    thr = float(box_iou_thr)
    if thr <= 0.0 or len(detections) <= 1:
        return detections

    order = sorted(range(len(detections)), key=lambda i: -float(detections[i].get("score", 0.0)))
    kept = []
    suppressed = set()
    for i in order:
        if i in suppressed:
            continue
        kept.append(detections[i])
        bi = detections[i].get("box")
        pi = detections[i].get("prompt")
        if bi is None:
            continue
        for j in order:
            if j == i or j in suppressed:
                continue
            if detections[j].get("prompt") == pi:
                continue
            bj = detections[j].get("box")
            if bj is None:
                continue
            if box_iou_xyxy(bi, bj) >= thr:
                suppressed.add(j)
    return kept


def mask_to_bool_hw(mask, height: int, width: int) -> np.ndarray | None:
    if mask is None:
        return None
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    if mask.dtype in (np.float32, np.float64):
        mask = mask > 0.5
    else:
        mask = mask.astype(bool)
    if mask.ndim > 2:
        mask = np.squeeze(mask)
    if mask.ndim != 2:
        return None
    if mask.shape != (height, width):
        m = PILImage.fromarray(mask.astype(np.uint8) * 255)
        m = m.resize((width, height), PILImage.NEAREST)
        mask = np.array(m) > 0
    return mask


def nms_canvas_hw(height: int, width: int, max_side: int) -> tuple[int, int]:
    m = max(height, width)
    if m <= max_side:
        return height, width
    scale = max_side / m
    nh = max(1, int(round(height * scale)))
    nw = max(1, int(round(width * scale)))
    return nh, nw


def mask_bool_resize_to(mask_bool: np.ndarray, nh: int, nw: int) -> np.ndarray:
    if mask_bool.shape == (nh, nw):
        return mask_bool
    img = PILImage.fromarray(mask_bool.astype(np.uint8) * 255)
    img = img.resize((nw, nh), PILImage.NEAREST)
    return np.array(img) > 0


def nms_filter_multiprompt_detections_box(
    detections,
    prob_threshold,
    nms_iou,
    max_dets,
    cross_class_box_iou: float = CROSS_CLASS_BOX_IOU,
):
    """多提示词 **框 NMS**（无 mask）。

    供阈值调参 count_image/count_f1 热路径使用：与 mask NMS 同为类无关抑制 +
    跨类框互斥，但避免逐候选反复算 mask IoU（491 图 × K=8 时 mask 路径可慢到每类数十分钟）。
    正式线上评测仍应走 mask NMS。
    """
    prefiltered = [
        dict(d)
        for d in detections
        if float(d.get("score", 0.0)) >= float(d.get("class_thr", prob_threshold))
        and d.get("box") is not None
    ]
    if not prefiltered:
        return []

    boxes = torch.tensor(
        [list(map(float, d["box"])) for d in prefiltered],
        dtype=torch.float32,
    )
    scores = torch.tensor(
        [float(d.get("score", 0.0)) for d in prefiltered],
        dtype=torch.float32,
    )
    try:
        from torchvision.ops import nms as tv_nms

        keep_idx = tv_nms(boxes, scores, float(nms_iou)).tolist()
    except Exception:
        # 无 torchvision 时：贪心框 NMS
        order = sorted(range(len(prefiltered)), key=lambda i: -float(scores[i]))
        keep_idx = []
        suppressed = set()
        thr = float(nms_iou)
        for i in order:
            if i in suppressed:
                continue
            keep_idx.append(i)
            bi = prefiltered[i]["box"]
            for j in order:
                if j == i or j in suppressed:
                    continue
                if box_iou_xyxy(bi, prefiltered[j]["box"]) >= thr:
                    suppressed.add(j)

    kept = [prefiltered[int(i)] for i in keep_idx]
    kept = suppress_cross_class_box_overlaps(kept, cross_class_box_iou)
    kept.sort(key=lambda x: -float(x["score"]))
    if max_dets > 0 and len(kept) > max_dets:
        kept = kept[:max_dets]
    return kept


def nms_filter_multiprompt_detections(
    detections,
    prob_threshold,
    nms_iou,
    max_dets,
    height,
    width,
    nms_max_side: int = NMS_MASK_MAX_SIDE,
    cross_class_box_iou: float = CROSS_CLASS_BOX_IOU,
    allow_maskless_boxes: bool = False,
    use_mask_nms: bool = True,
    quiet: bool = False,
):
    """多提示词 NMS。

    allow_maskless_boxes:
      False（默认）— 丢弃无有效 mask 的框（正式评测口径）
      True — 保留无 mask 框，仅靠框 IoU 跨类互斥（诊断对照）
    use_mask_nms:
      True（默认）— mask NMS（评测/线上）
      False — 仅框 NMS（调参 count_* 快路径，见 nms_filter_multiprompt_detections_box）
    """
    if not use_mask_nms:
        return nms_filter_multiprompt_detections_box(
            detections,
            prob_threshold=prob_threshold,
            nms_iou=nms_iou,
            max_dets=max_dets,
            cross_class_box_iou=cross_class_box_iou,
        )

    enriched = []
    for det in detections:
        d = dict(det)
        d["_mask_bool"] = mask_to_bool_hw(d.get("mask"), height, width)
        enriched.append(d)

    prefiltered = [
        d
        for d in enriched
        if float(d.get("score", 0.0)) >= float(d.get("class_thr", prob_threshold))
    ]

    with_mask = [d for d in prefiltered if d["_mask_bool"] is not None and d["_mask_bool"].any()]
    no_mask = [d for d in prefiltered if d["_mask_bool"] is None or not d["_mask_bool"].any()]

    if not allow_maskless_boxes and no_mask:
        reason = "no valid masks" if all(
            d["_mask_bool"] is None for d in no_mask
        ) else "empty/invalid masks"
        if not quiet:
            print(f"[NMS] drop {len(no_mask)} maskless box-only dets ({reason})")
        no_mask = []

    if not with_mask:
        combined = list(no_mask)
    else:
        nh, nw = nms_canvas_hw(height, width, nms_max_side)
        small_stack = np.stack(
            [mask_bool_resize_to(d["_mask_bool"], nh, nw).astype(np.float32) for d in with_mask],
            axis=0,
        )
        probs = torch.tensor([float(x["score"]) for x in with_mask], dtype=torch.float32, device="cpu")
        masks_t = torch.from_numpy(small_stack)
        keep = nms_masks(
            pred_probs=probs,
            pred_masks=masks_t,
            prob_threshold=0.0,
            iou_threshold=float(nms_iou),
        )
        keep_np = keep.numpy()
        kept = [with_mask[i] for i in range(len(with_mask)) if keep_np[i]]
        combined = kept + list(no_mask)

    # 掩码 IoU 不够高时，跨类仍可能各留一条；再用框 IoU 互斥
    # （无 mask 框也走框 IoU，便于 allow_maskless 对照）
    combined = suppress_cross_class_box_overlaps(combined, cross_class_box_iou)

    combined.sort(key=lambda x: -float(x["score"]))
    if max_dets > 0 and len(combined) > max_dets:
        combined = combined[:max_dets]
    return combined
