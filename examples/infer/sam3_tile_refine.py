"""大图小工具滑窗补检：整图未检出且 prompt 在白名单时，用较大滑窗再找一轮。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from sam3.model.data_misc import FindStage
from sam3.model import box_ops
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent  # examples/（本文件位于 examples/infer/，上一级为 examples）
# 归一(2026-09-24)：配置统一从代码目录 examples/configs 读取（不再依赖挂载 infer_config）
_CFG_DIR = ROOT / 'configs'

DEFAULT_WHITELIST = _CFG_DIR / "small_tools_whitelist.yaml"


# ============================================================
# 业务配置加载（tile 参数从业务配置文件 gradio_inference.yaml 读取）
# 优先级: 环境变量 SAM3_* > 业务 YAML (tile: 段) > 默认值
# ============================================================
def _load_business_config() -> dict:
    """读取业务配置（SAM3_INFERENCE_CONFIG 指定或默认 gradio_inference.yaml）。
    返回 tile 相关配置 dict（键去掉 tile_ 前缀），失败返回空 dict。
    """
    cfg_path = os.environ.get(
        "SAM3_INFERENCE_CONFIG",
        str(_CFG_DIR / "gradio_inference.yaml"),
    )
    try:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[WARN] tile config load failed ({cfg_path}): {e}")
        return {}
    # 支持两种写法：顶层 tile_refine_enabled / tile_size，或嵌套 tile: 段
    out = {}
    tile_sec = cfg.get("tile", {})
    if isinstance(tile_sec, dict):
        out.update(tile_sec)
    for k, v in cfg.items():
        if isinstance(k, str) and k.startswith("tile_"):
            out[k[len("tile_"):]] = v
    # 兼容旧键名 tile_refine_enabled -> refine_enabled
    if "refine_enabled" in out and "enabled" not in out:
        out["enabled"] = out["refine_enabled"]
    return out


_TILE_CFG = _load_business_config()


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _cfg_val(key: str, default):
    """业务 YAML 取值（tile 段内），类型跟随 default。"""
    v = _TILE_CFG.get(key)
    if v is None:
        return default
    try:
        if isinstance(default, bool):
            return str(v).strip().lower() not in ("0", "false", "no", "off")
        if isinstance(default, int):
            return int(v)
        if isinstance(default, float):
            return float(v)
    except (TypeError, ValueError):
        return default
    return v


# 默认开启；设 SAM3_TILE_REFINE=0 可关闭（env > 业务 YAML tile.enabled > 默认 True）
TILE_REFINE_ENABLED = _env_flag("SAM3_TILE_REFINE", _cfg_val("enabled", True))
# 原图最长边达到该值才启用滑窗（1280 档也需要：小窗才能相对整图「放大」）
TILE_MIN_IMAGE_SIDE = _env_int("SAM3_TILE_MIN_IMAGE_SIDE", _cfg_val("min_image_side", 1280))
# 滑窗边长：必须明显小于源图，否则退化成整图重跑；扣漏检可用 640–896
TILE_SIZE = _env_int("SAM3_TILE_SIZE", _cfg_val("size", 640))
TILE_OVERLAP = _env_float("SAM3_TILE_OVERLAP", _cfg_val("overlap", 0.30))
# 滑窗源图最长边：越大越能在裁剪窗里放大小目标
TILE_SOURCE_MAX_SIDE = _env_int("SAM3_TILE_SOURCE_MAX_SIDE", _cfg_val("source_max_side", 4096))
# 映射回推理图后，短边小于该像素则丢弃（人眼也很难确认的极小目标）
MIN_TOOL_SHORT_SIDE_PX = _env_int("SAM3_MIN_TOOL_SHORT_SIDE", _cfg_val("min_tool_short_side", 24))
# 滑窗阈值下限：实际=max(类阈值, 该值)。扣漏检可设 0；控误检建议 0.85
TILE_MIN_CLASS_THRESHOLD = _env_float("SAM3_TILE_MIN_THRESHOLD", _cfg_val("min_class_threshold", 0.85))
SMALL_TOOLS_FILE = Path(os.environ.get("SAM3_SMALL_TOOLS_FILE", str(DEFAULT_WHITELIST)))

# TILE batch 推理档位（与 warmup 对齐，不含 40 因 Conv2D 受限）
_TILE_BATCH_BUCKETS = [1, 4, 8, 16, 24, 32]


def load_small_tools_whitelist(path: Path | None = None) -> set[str]:
    p = path or SMALL_TOOLS_FILE
    if not p.is_file():
        print(f"[WARN] 小工具白名单不存在: {p}")
        return set()
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    items = data.get("small_tools", data if isinstance(data, list) else [])
    out = {str(x).strip().lower() for x in items if str(x).strip()}
    print(f"[INFO] 小工具白名单已加载: {p} | count={len(out)}")
    return out


SMALL_TOOLS_WHITELIST = load_small_tools_whitelist()


def is_small_tool_prompt(prompt: str, whitelist: set[str] | None = None) -> bool:
    wl = SMALL_TOOLS_WHITELIST if whitelist is None else whitelist
    return str(prompt).strip().lower() in wl


def limit_max_side(image: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return image
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image
    scale = max_side / longest
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return image.resize((nw, nh), Image.LANCZOS)


def iter_tile_boxes(width: int, height: int, tile_size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """返回 (x0, y0, x1, y1) 列表，覆盖整图且带重叠。"""
    tile = max(64, int(tile_size))
    ov = min(max(float(overlap), 0.0), 0.9)
    stride = max(1, int(round(tile * (1.0 - ov))))
    boxes: list[tuple[int, int, int, int]] = []
    if width <= tile and height <= tile:
        return [(0, 0, width, height)]

    y = 0
    while True:
        x = 0
        y1 = min(y + tile, height)
        y0 = max(0, y1 - tile) if y1 == height else y
        while True:
            x1 = min(x + tile, width)
            x0 = max(0, x1 - tile) if x1 == width else x
            boxes.append((x0, y0, x1, y1))
            if x1 >= width:
                break
            x += stride
        if y1 >= height:
            break
        y += stride

    # 去重（边缘对齐时可能重复）
    uniq = list(dict.fromkeys(boxes))
    return uniq


def _tensor_to_numpy(t):
    if isinstance(t, torch.Tensor):
        return t.detach().float().cpu().numpy()
    return t


def _masks_to_list(masks, num_boxes: int) -> list:
    """拆成与 boxes 对齐的 [H,W] 列表。SAM3 state['masks'] 常见为 [N,1,H,W]。"""
    if masks is None or num_boxes <= 0:
        return [None] * max(0, num_boxes)
    if isinstance(masks, torch.Tensor):
        masks = _tensor_to_numpy(masks)
    if isinstance(masks, (list, tuple)):
        out = []
        for m in masks:
            if isinstance(m, torch.Tensor):
                m = _tensor_to_numpy(m)
            out.append(m)
        return (out + [None] * num_boxes)[:num_boxes]

    arr = np.asarray(masks)
    if arr.ndim == 5:
        arr = np.squeeze(arr)
    if arr.ndim == 4:
        # [N, C, H, W]，C 几乎总是 1
        if arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.shape[0] == 1 and arr.shape[1] == num_boxes:
            arr = arr[0]
        else:
            arr = arr[:, 0]
    if arr.ndim == 2:
        lst = [arr]
    elif arr.ndim == 3:
        lst = [arr[i] for i in range(arr.shape[0])]
    else:
        lst = []
    if len(lst) != num_boxes:
        lst = (lst + [None] * num_boxes)[:num_boxes]
    return lst


def _box_to_xyxy_pixels(box, width: int, height: int) -> np.ndarray:
    arr = np.asarray(box, dtype=np.float32).reshape(-1)
    if arr.size < 4:
        return np.zeros(4, dtype=np.float32)
    if float(np.max(arr)) <= 1.0:
        arr = arr * np.array([width, height, width, height], dtype=np.float32)
    return arr[:4]


def infer_prompt_on_pil(
    predictor,
    pil_image: Image.Image,
    prompt: str,
    class_threshold: float,
    internal_confidence: float = 0.05,
    presence_gate_enabled: bool = True,
    presence_gate_threshold: float = 0.55,
    min_mask_area_ratio: float = 0.0,
    passes_min_mask_area=None,
    precomputed_state=None,
) -> list[dict]:
    """在单张 PIL 图上跑一个文本提示，返回 pixel 坐标检测列表。

    precomputed_state: 若传入（backbone 已 set_image 的 state），跳过 set_image，
    复用已有视觉特征，仅替换 text prompt。用于同 tile 多 prompt 共享 backbone。
    """
    w, h = pil_image.size
    if precomputed_state is not None:
        state = precomputed_state
    else:
        state = predictor.set_image(pil_image)
    predictor.reset_all_prompts(state)
    state = predictor.set_text_prompt(prompt, state)
    state = predictor.set_confidence_threshold(internal_confidence, state)

    if "boxes" not in state or len(state["boxes"]) == 0:
        return []

    boxes = state["boxes"]
    masks = state.get("out_binary_masks", None)
    if masks is None:
        masks = state.get("masks", None)
    if masks is None:
        masks = state.get("pred_masks", None)
    scores = state.get("scores")
    if isinstance(boxes, torch.Tensor):
        boxes = _tensor_to_numpy(boxes)
    if isinstance(scores, torch.Tensor):
        scores = _tensor_to_numpy(scores)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    num_boxes = len(boxes)
    masks = _masks_to_list(masks, num_boxes)
    if scores is None:
        scores = [1.0] * num_boxes
    else:
        scores = np.asarray(scores).flatten().tolist()
        if len(scores) != num_boxes:
            scores = ([1.0] * num_boxes)

    max_score = max((float(s) for s in scores), default=0.0)
    gate_thr = max(float(class_threshold), float(presence_gate_threshold))
    if presence_gate_enabled and max_score < gate_thr:
        return []

    out = []
    for box, mask, score in zip(boxes, masks, scores):
        score = float(score)
        if score < float(class_threshold):
            continue
        if passes_min_mask_area is not None and not passes_min_mask_area(mask, h, w, min_mask_area_ratio):
            continue
        box_xyxy = _box_to_xyxy_pixels(box, w, h)
        out.append(
            {
                "prompt": prompt,
                "box": box_xyxy,
                "mask": mask,
                "score": score,
                "class_thr": float(class_threshold),
            }
        )
    return out


def map_det_from_tile_to_target(
    det: dict,
    tile_box: tuple[int, int, int, int],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    min_short_side: int,
) -> dict | None:
    """把滑窗源图上的检测映射到目标推理图坐标系，并过滤过小目标。"""
    x0, y0, x1, y1 = tile_box
    box = np.asarray(det["box"], dtype=np.float32).copy()
    box[0] += x0
    box[2] += x0
    box[1] += y0
    box[3] += y0

    sx = dst_w / float(max(src_w, 1))
    sy = dst_h / float(max(src_h, 1))
    box_dst = np.array([box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy], dtype=np.float32)
    bw = float(box_dst[2] - box_dst[0])
    bh = float(box_dst[3] - box_dst[1])
    if min(bw, bh) < float(min_short_side):
        return None

    mask = det.get("mask")
    mask_dst = None
    if isinstance(mask, np.ndarray) and mask.ndim == 2:
        full = np.zeros((src_h, src_w), dtype=bool)
        mh, mw = mask.shape
        # mask 可能是 tile 尺寸
        tw, th = x1 - x0, y1 - y0
        if (mh, mw) != (th, tw):
            m_img = Image.fromarray((mask > 0.5).astype(np.uint8) * 255)
            m_img = m_img.resize((tw, th), Image.NEAREST)
            mask = np.array(m_img) > 0
        else:
            mask = mask > 0.5 if mask.dtype != bool else mask
        full[y0:y1, x0:x1] = mask
        full_img = Image.fromarray(full.astype(np.uint8) * 255)
        full_img = full_img.resize((dst_w, dst_h), Image.NEAREST)
        mask_dst = np.array(full_img) > 0

    return {
        "prompt": det["prompt"],
        "box": box_dst,
        "mask": mask_dst,
        "score": float(det["score"]),
        "class_thr": float(det.get("class_thr", 0.0)),
        "from_tile": True,
    }




def _infer_batch_on_tile(
    predictor,
    tile_state,
    prompts: list[str],
    resolve_threshold,
    global_threshold: float,
    batch_buckets: list[int] | None = None,
    presence_gate_enabled: bool = True,
    presence_gate_threshold: float = 0.55,
    min_mask_area_ratio: float = 0.0,
    passes_min_mask_area=None,
    tile_w: int = 640,
    tile_h: int = 640,
) -> list[dict]:
    """在一个 tile 上批量推理多个文本提示（backbone 已由 tile_state 提供）。
    
    返回 tile 坐标系下的 det 列表（'box' 为 xyxy 像素坐标）。
    """
    if batch_buckets is None:
        batch_buckets = _TILE_BATCH_BUCKETS
    max_bucket = max(batch_buckets)
    all_dets = []
    n_prompts = len(prompts)

    # 拆分 groups（≤ max_bucket）
    groups = []
    remaining = n_prompts
    while remaining > max_bucket:
        groups.append(max_bucket)
        remaining -= max_bucket
    groups.append(remaining)

    base = 0
    for g_size in groups:
        group_prompts = prompts[base:base + g_size]
        base += g_size
        n_real = len(group_prompts)

        # pad 到最近档位
        bucket_n = next((b for b in sorted(batch_buckets) if b >= n_real), max_bucket)
        pad_n = bucket_n - n_real
        batch_prompts = group_prompts + ["object"] * pad_n

        predictor.reset_all_prompts(tile_state)
        text_outputs = predictor.model.backbone.forward_text(
            batch_prompts, device=predictor.device)
        tile_state["backbone_out"].update(text_outputs)
        tile_state["geometric_prompt"] = predictor.model._get_dummy_prompt(
            num_prompts=bucket_n)

        find_input = FindStage(
            img_ids=torch.zeros(bucket_n, device=predictor.device, dtype=torch.long),
            text_ids=torch.tensor(list(range(bucket_n)), device=predictor.device, dtype=torch.long),
            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
            input_points=None, input_points_mask=None,
        )

        outputs = predictor.model.forward_grounding(
            backbone_out=tile_state["backbone_out"],
            find_input=find_input,
            geometric_prompt=tile_state["geometric_prompt"],
            find_target=None,
        )

        out_logits = outputs["pred_logits"]  # (B, 200, 1)
        out_boxes = outputs["pred_boxes"]    # (B, 200, 4)
        out_masks = outputs["pred_masks"]    # (B, 200, 288, 288)
        presence = outputs["presence_logit_dec"].sigmoid()  # (B, 1)

        for i in range(n_real):
            prompt = group_prompts[i]
            base_thr = float(resolve_threshold(prompt, global_threshold))
            class_thr = max(base_thr, float(TILE_MIN_CLASS_THRESHOLD))  # TILE_MIN_CLASS_THRESHOLD

            scores_i = (out_logits[i].sigmoid() * presence[i]).squeeze(-1)  # (200,)
            max_score = float(scores_i.max())
            gate_thr = max(class_thr, presence_gate_threshold)
            if presence_gate_enabled and max_score < gate_thr:
                continue

            keep = scores_i > 0.05  # CONF_THRESHOLD
            if not keep.any():
                continue

            boxes_i = out_boxes[i][keep].detach().float().cpu()
            masks_i = out_masks[i][keep].detach().float().cpu()
            scores_arr = scores_i[keep].detach().float().cpu().numpy()

            # cxcywh -> xyxy -> pixel coords (tile 坐标系)
            boxes_i = box_ops.box_cxcywh_to_xyxy(boxes_i)
            scale_fct = torch.tensor([tile_w, tile_h, tile_w, tile_h], dtype=torch.float32)
            boxes_i = boxes_i * scale_fct[None, :]

            # mask 插值到 tile 尺寸
            masks_i = torch.nn.functional.interpolate(
                masks_i.unsqueeze(1), (tile_h, tile_w),
                mode="bilinear", align_corners=False
            ).sigmoid().squeeze(1)
            masks_bool = masks_i > 0.5

            for j in range(len(scores_arr)):
                score = float(scores_arr[j])
                if score < class_thr:
                    continue
                if passes_min_mask_area is not None and not passes_min_mask_area(
                        masks_bool[j], tile_h, tile_w, min_mask_area_ratio):
                    continue
                all_dets.append({
                    "prompt": prompt,
                    "box": boxes_i[j].numpy()[:4],
                    "mask": masks_bool[j].numpy(),
                    "score": score,
                    "class_thr": class_thr,
                })

        del outputs, text_outputs, out_logits, out_boxes, out_masks, presence

    return all_dets
def refine_missing_small_tools(
    predictor,
    original_image: Image.Image,
    target_image: Image.Image,
    missing_prompts: list[str],
    resolve_threshold,
    global_threshold: float,
    empty_device_cache=None,
    presence_gate_enabled: bool = True,
    presence_gate_threshold: float = 0.55,
    min_mask_area_ratio: float = 0.0,
    passes_min_mask_area=None,
    whitelist: set[str] | None = None,
) -> tuple[list[dict], dict]:
    """
    对整图未检出的小工具提示词，在大图上做较大滑窗补检。

    返回: (detections_mapped_to_target_image, stats)
    """
    stats = {
        "enabled": False,
        "skipped_reason": "",
        "tile_source_size": None,
        "num_tiles": 0,
        "prompts": {},
    }
    if not TILE_REFINE_ENABLED:
        stats["skipped_reason"] = "TILE_REFINE disabled"
        return [], stats

    missing = []
    for p in missing_prompts:
        if is_small_tool_prompt(p, whitelist):
            missing.append(p)
    missing = list(dict.fromkeys(missing))
    if not missing:
        stats["skipped_reason"] = "no missing small-tool prompts"
        return [], stats

    ow, oh = original_image.size
    if max(ow, oh) < TILE_MIN_IMAGE_SIDE:
        stats["skipped_reason"] = f"image max side {max(ow, oh)} < {TILE_MIN_IMAGE_SIDE}"
        return [], stats

    tile_source = limit_max_side(original_image, TILE_SOURCE_MAX_SIDE)
    sw, sh = tile_source.size
    stats["enabled"] = True
    stats["tile_source_size"] = [sw, sh]
    tiles = iter_tile_boxes(sw, sh, TILE_SIZE, TILE_OVERLAP)
    stats["num_tiles"] = len(tiles)

    tw_dst, th_dst = target_image.size
    found: list[dict] = []

    print(
        f"[TILE] refine start | src={sw}x{sh} tiles={len(tiles)} "
        f"tile={TILE_SIZE} overlap={TILE_OVERLAP} prompts={missing}"
    )

    # 方案 B: 外层遍历 tile（backbone 每 tile 只跑 1 次），内层 batch 推理
    prompt_hits = {p: 0 for p in missing}
    for (x0, y0, x1, y1) in tiles:
        crop = tile_source.crop((x0, y0, x1, y1))
        tile_state = predictor.set_image(crop)  # backbone 只跑一次
        w_tile, h_tile = crop.size
        dets_all = _infer_batch_on_tile(
            predictor, tile_state, missing,
            resolve_threshold=resolve_threshold,
            global_threshold=global_threshold,
            batch_buckets=_TILE_BATCH_BUCKETS,
            presence_gate_enabled=presence_gate_enabled,
            presence_gate_threshold=presence_gate_threshold,
            min_mask_area_ratio=min_mask_area_ratio,
            passes_min_mask_area=passes_min_mask_area,
            tile_w=w_tile, tile_h=h_tile,
        )
        for det in dets_all:
            mapped = map_det_from_tile_to_target(
                det, (x0, y0, x1, y1), sw, sh, tw_dst, th_dst,
                MIN_TOOL_SHORT_SIDE_PX,
            )
            if mapped is not None:
                found.append(mapped)
                prompt_hits[det["prompt"]] += 1
        if empty_device_cache is not None:
            empty_device_cache()

    for prompt in missing:
        stats["prompts"][prompt] = {
            "hits": prompt_hits[prompt],
            "threshold": max(
                float(resolve_threshold(prompt, global_threshold)),
                float(TILE_MIN_CLASS_THRESHOLD),
            ),
            "base_threshold": float(resolve_threshold(prompt, global_threshold)),
        }
        print(f"[TILE] prompt={prompt!r} hits={prompt_hits[prompt]} "
              f"thr={max(float(resolve_threshold(prompt, global_threshold)), float(TILE_MIN_CLASS_THRESHOLD)):.2f} "
              f"(base={float(resolve_threshold(prompt, global_threshold)):.2f})")

    return found, stats
