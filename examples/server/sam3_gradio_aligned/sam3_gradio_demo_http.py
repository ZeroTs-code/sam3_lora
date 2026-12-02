#!/usr/bin/env python3
"""
SAM3 Interactive Vision Studio
基于 SAM3 的交互式图像分割与视频跟踪系统
支持多文本提示词同时分割
"""

import os
import sys
import time
import io
import numpy as np

try:
    import torch
    _TORCH = torch
except Exception:
    _TORCH = None  # HTTP 服务版不依赖 torch

import gradio as gr
from PIL import Image
import cv2
from pathlib import Path
import tempfile
import json
import requests
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.font_manager as fm


def _load_cjk_font():
    """优先用仓库内 SimHei.ttf，没有则找系统中文字体。"""
    candidates = [
        Path(__file__).resolve().parent / "SimHei.ttf",
        Path("SimHei.ttf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
    ]
    for p in candidates:
        if p.is_file():
            fp = fm.FontProperties(fname=str(p))
            plt.rcParams["font.family"] = fp.get_name()
            print(f"中文字体: {p}")
            return fp
    for f in fm.fontManager.ttflist:
        name = (f.name or "") + " " + (f.fname or "")
        if any(k in name.lower() for k in ("wqy", "noto sans cjk", "simhei", "droid sans fallback", "source han")):
            fp = fm.FontProperties(fname=f.fname)
            plt.rcParams["font.family"] = fp.get_name()
            print(f"中文字体: {f.fname}")
            return fp
    print("⚠️ 未找到中文字体，标签可能乱码")
    return fm.FontProperties()


prop = _load_cjk_font()


# prop = fm.FontProperties(fname=font_path)
# 添加当前目录到Python路径
current_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(current_dir))
# 归一(2026-09-24)：yaml 配置统一从代码目录 examples/configs 读取
# （与 grpc/tile_refine/prompt_normalizer/引擎同一来源，不再依赖挂载 infer_config）
_examples_dir = current_dir.parent.parent
_cfg_dir = _examples_dir / "configs"

# ============================================================
# HTTP 后端模式：本 Demo 不加载模型，推理统一走 sam3_infer HTTP 网关
# (gRPC server 内部完成 批量 grounding / NMS / 滑窗补检)
# ============================================================
GATEWAY_URL = os.environ.get("SAM3_GATEWAY_URL", "http://127.0.0.1:8000").rstrip("/")
HTTP_TIMEOUT = float(os.environ.get("SAM3_HTTP_TIMEOUT", "600"))
SERVICE_MODE = True  # 服务版：不支持点/框交互与视频

import yaml

# ---------- 推理后处理配置（与 sam3_gradio_inference 同源） ----------
def _load_inference_cfg() -> dict:
    """从 configs/gradio_inference.yaml 读取后处理参数（env 可覆盖）。"""
    fallback = {
        "cross_class_box_iou": 0.7,
        "min_mask_area_ratio": 0.0002,
        "multi_prompt_nms_iou": 0.7,
        "multi_prompt_max_detections": 100,
        "nms_mask_max_side": 288,
        "prompt_presence_gate": True,
        "prompt_presence_gate_threshold": 0.55,
        "max_image_side": 1920,
    }
    cfg = dict(fallback)
    cfg_path = Path(os.environ.get("SAM3_INFERENCE_CONFIG", "")) \
        or _cfg_dir / "gradio_inference.yaml"
    if cfg_path.is_file():
        try:
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if isinstance(data, dict):
                cfg.update({k: v for k, v in data.items() if v is not None})
        except Exception as e:
            print(f"[WARN] 读取推理配置失败 {cfg_path}: {e}，使用内置默认值")
    for env, key, cast in [
        ("SAM3_CROSS_CLASS_BOX_IOU", "cross_class_box_iou", float),
        ("SAM3_MIN_MASK_AREA_RATIO", "min_mask_area_ratio", float),
        ("SAM3_MULTI_PROMPT_NMS_IOU", "multi_prompt_nms_iou", float),
        ("SAM3_MULTI_PROMPT_MAX_DETECTIONS", "multi_prompt_max_detections", int),
        ("SAM3_PROMPT_PRESENCE_GATE_THRESHOLD", "prompt_presence_gate_threshold", float),
        ("SAM3_MAX_IMAGE_SIDE", "max_image_side", int),
    ]:
        if env in os.environ and str(os.environ[env]).strip() != "":
            try:
                cfg[key] = cast(os.environ[env])
            except (TypeError, ValueError):
                pass
    return cfg

_INFERENCE_CFG = _load_inference_cfg()
CROSS_CLASS_BOX_IOU = float(_INFERENCE_CFG["cross_class_box_iou"])
MIN_MASK_AREA_RATIO = float(_INFERENCE_CFG["min_mask_area_ratio"])
MULTI_PROMPT_NMS_IOU = float(_INFERENCE_CFG["multi_prompt_nms_iou"])
MULTI_PROMPT_MAX_DETECTIONS = int(_INFERENCE_CFG["multi_prompt_max_detections"])
NMS_MASK_MAX_SIDE = int(_INFERENCE_CFG["nms_mask_max_side"])
PROMPT_PRESENCE_GATE_ENABLED = bool(_INFERENCE_CFG["prompt_presence_gate"])
PROMPT_PRESENCE_GATE_THRESHOLD = float(_INFERENCE_CFG["prompt_presence_gate_threshold"])
MAX_IMAGE_SIDE = int(_INFERENCE_CFG["max_image_side"])

# ---------- 中英映射（translation.yaml + tool_name_mapping.yaml） ----------
EN2ZH: dict = {}
ZH2EN: dict = {}
CN_ALIASES: dict = {}
_MAP_SOURCES = []


def _has_cjk(text) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in str(text))


def _load_en_zh_mappings(force: bool = False):
    """加载 英文↔中文 映射与中文别名。与服务端 prompt_normalizer 同规则。"""
    global EN2ZH, ZH2EN, CN_ALIASES, _MAP_SOURCES
    if EN2ZH and not force:
        return EN2ZH, ZH2EN, CN_ALIASES
    en2zh: dict = {}
    zh2en: dict = {}
    aliases: dict = {}
    sources = []

    def put_zh_en(zh: str, en: str) -> None:
        z = str(zh).strip()
        e = str(en).strip().lower()
        if not z or not e:
            return
        if z not in zh2en:
            zh2en[z] = e
        if e not in en2zh:
            en2zh[e] = z

    # 1. translation.yaml (en -> zh)
    tp = _cfg_dir / "translation.yaml"
    if tp.is_file():
        try:
            raw = yaml.safe_load(tp.read_text(encoding="utf-8")) or {}
            for en, zh in raw.items():
                if str(en).startswith("_"):
                    continue
                put_zh_en(zh, en)
            sources.append(str(tp))
        except Exception as e:
            print(f"[WARN] translation.yaml 加载失败: {e}")

    # 2. tool_name_mapping.yaml (mappings: en->zh; cn_aliases: 别名->规范中文)
    # 归一(2026-09-24)：统一从挂载目录读取（与 prompt_normalizer/引擎一致）
    mp = _cfg_dir / "tool_name_mapping.yaml"
    if not mp.is_file():
        mp = Path(os.environ.get("SAM3_TOOL_MAPPING", str(current_dir / "tool_name_mapping.yaml")))
    if mp.is_file():
        try:
            raw = yaml.safe_load(mp.read_text(encoding="utf-8")) or {}
            mappings = raw.get("mappings") or {}
            if isinstance(mappings, dict):
                for en, zh in mappings.items():
                    if str(en).startswith("_"):
                        continue
                    put_zh_en(zh, en)
                sources.append(f"{mp} (mappings)")
            a = raw.get("cn_aliases") or {}
            if isinstance(a, dict):
                for alias, canonical in a.items():
                    al, ca = str(alias).strip(), str(canonical).strip()
                    if al and ca:
                        aliases[al] = ca
                sources.append(f"{mp} (cn_aliases)")
        except Exception as e:
            print(f"[WARN] tool_name_mapping.yaml 加载失败: {e}")

    EN2ZH, ZH2EN, CN_ALIASES, _MAP_SOURCES = en2zh, zh2en, aliases, sources
    print(f"[i18n] 映射加载: en->zh {len(EN2ZH)} 条, zh->en {len(ZH2EN)} 条, 别名 {len(CN_ALIASES)} 条 | {sources}")
    return EN2ZH, ZH2EN, CN_ALIASES


EN2ZH, ZH2EN, CN_ALIASES = _load_en_zh_mappings()


def en_to_zh(name: str) -> str:
    """英文 -> 中文显示名（查不到原样返回）。"""
    if not name:
        return name
    key = str(name).strip().lower()
    return EN2ZH.get(key, str(name))


def zh_to_en(name: str) -> str:
    """中文 -> 英文模型 prompt（别名归一后反查；查不到原样返回，不强归一）。"""
    raw = str(name).strip()
    if not raw:
        return raw
    if not _has_cjk(raw):
        return raw
    canonical = CN_ALIASES.get(raw, raw)
    return ZH2EN.get(canonical, raw)


def to_model_prompt(name: str) -> str:
    """任意输入 -> 送模型的 prompt：中文转英文（失败原样），英文原样。"""
    return zh_to_en(name)


def display_prompt(name: str) -> str:
    """任意输入 -> 对外展示名（中文优先）。"""
    if _has_cjk(name):
        return name
    return en_to_zh(name)


# 服务版：不加载模型，视频功能关闭
ENABLE_VIDEO = False
print(f"[mode] HTTP 服务版: gateway={GATEWAY_URL} | 视频功能: 关闭")

# 中英文映射文件路径（可自行修改）
TRANSLATION_FILE = _cfg_dir / "translation.yaml"
# 归一：与 gRPC 引擎统一使用 unified_k1k8.json（136 类），不再用独立 golden_image_success.json（94 类）
# 2026-09-24 方案A：gradio 前端展示层阈值 = 引擎生产阈值，避免二次过滤口径不一致
CLASS_PROB_THRESHOLDS_FILE = Path(
    os.environ.get(
        "SAM3_CLASS_THRESHOLDS_FILE",
        str(Path(__file__).resolve().parents[2] / "thresholds" / "class_thresholds_unified_k1k8.json"),
    )
)
PROMPT_CATEGORY_MAP_FILE = Path(
    os.environ.get("SAM3_PROMPT_CATEGORY_MAP_FILE", str(Path(__file__).parent / "prompt_to_category_id.json"))
)
COCO_CATEGORY_ANN_FILE = os.environ.get("SAM3_CATEGORY_ANN_FILE", "")

def load_translation():
    """加载英文->中文的映射字典，若文件不存在则返回空字典"""
    if TRANSLATION_FILE.exists():
        with open(TRANSLATION_FILE, 'r', encoding='utf-8') as f:
            translation = yaml.safe_load(f)
        return translation if translation else {}
    else:
        print(f"⚠️ 未找到翻译文件 translation.yaml，将直接使用英文标签:{TRANSLATION_FILE}")
        return {}

# 在全局加载翻译
TRANSLATION = load_translation()


def _load_json_dict(path: Path, desc: str):
    """加载 JSON dict，失败时返回空字典并打印告警。"""
    if not path.exists():
        print(f"[INFO] 未找到{desc}文件: {path}")
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            print(f"[WARN] {desc}文件不是 JSON object，已忽略: {path}")
            return {}
        return data
    except Exception as exc:
        print(f"[WARN] 读取{desc}文件失败: {path} | {exc}")
        return {}


def _load_category_name_to_id_from_coco(ann_file: str):
    """从 COCO 标注读取类名到 category_id 映射。"""
    if not ann_file:
        return {}
    p = Path(ann_file)
    if not p.exists():
        print(f"[WARN] SAM3_CATEGORY_ANN_FILE 不存在: {p}")
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            coco = json.load(f)
        cats = coco.get("categories", [])
        mapping = {}
        for c in cats:
            cid = int(c["id"])
            name = str(c["name"]).strip().lower()
            mapping[name] = cid
        print(f"[INFO] 已从 COCO 标注加载类别映射: {p} | categories={len(mapping)}")
        return mapping
    except Exception as exc:
        print(f"[WARN] 读取 COCO 类别映射失败: {p} | {exc}")
        return {}


def _normalize_prompt_key(prompt: str) -> str:
    return str(prompt).strip().lower()


def _normalize_thresholds(raw: dict):
    """标准化阈值字典，支持数字 id 键与字符串 name 键。"""
    out = {}
    for k, v in raw.items():
        try:
            thr = float(v)
        except Exception:
            continue
        if not (0.0 <= thr <= 1.0):
            continue
        k_str = str(k).strip()
        if k_str.isdigit():
            out[k_str] = thr
        else:
            out[k_str.lower()] = thr
    return out


CLASS_PROB_THRESHOLDS = _normalize_thresholds(
    _load_json_dict(CLASS_PROB_THRESHOLDS_FILE, "类别置信度阈值")
)
PROMPT_TO_CATEGORY_ID = {
    _normalize_prompt_key(k): int(v)
    for k, v in _load_json_dict(PROMPT_CATEGORY_MAP_FILE, "prompt->category_id映射").items()
    if str(v).strip().isdigit()
}
CATEGORY_NAME_TO_ID = _load_category_name_to_id_from_coco(COCO_CATEGORY_ANN_FILE)


def resolve_prompt_threshold(prompt: str, global_threshold: float) -> float:
    """
    按提示词解析阈值，优先级：
    1) prompt_to_category_id.json 映射到类别 id，再查 id 阈值
    2) COCO categories 名称匹配到类别 id，再查 id 阈值
    3) 阈值 JSON 里直接用提示词名字做键（中文先转英文再查）
    4) 回退到全局阈值滑条
    """
    # 中文输入先尝试转英文再查阈值（阈值文件键为英文）
    en_prompt = zh_to_en(prompt) if _has_cjk(prompt) else prompt
    prompt_key = _normalize_prompt_key(en_prompt)
    default_thr = float(global_threshold)

    cat_id = PROMPT_TO_CATEGORY_ID.get(prompt_key)
    if cat_id is None:
        cat_id = CATEGORY_NAME_TO_ID.get(prompt_key)
    if cat_id is not None:
        return float(CLASS_PROB_THRESHOLDS.get(str(cat_id), default_thr))

    if prompt_key in CLASS_PROB_THRESHOLDS:
        return float(CLASS_PROB_THRESHOLDS[prompt_key])

    return default_thr


def resolve_prompt_category_id(prompt: str):
    """英文 prompt → COCO category_id；无映射时返回 None。"""
    prompt_key = _normalize_prompt_key(prompt)
    cat_id = PROMPT_TO_CATEGORY_ID.get(prompt_key)
    if cat_id is None:
        cat_id = CATEGORY_NAME_TO_ID.get(prompt_key)
    return int(cat_id) if cat_id is not None else None


def empty_coco_payload(
    width: int = 0,
    height: int = 0,
    *,
    orig_width: int | None = None,
    orig_height: int | None = None,
    resized: bool = False,
) -> dict:
    ow = int(orig_width if orig_width is not None else width)
    oh = int(orig_height if orig_height is not None else height)
    return {
        "image": {
            "width": int(width),
            "height": int(height),
            "orig_width": ow,
            "orig_height": oh,
            "resized": bool(resized),
        },
        "categories": [],
        "annotations": [],
    }


def build_coco_from_detections(
    detections,
    *,
    proc_size: tuple[int, int],
    orig_size: tuple[int, int] | None = None,
    resized: bool = False,
    image_id: int = 0,
) -> dict:
    """
    将 NMS 后的检测转为 COCO 风格分割标注（坐标映射回原图像素）。
    segmentation 使用 RLE（counts 为 utf-8 字符串，便于 JSON）。
    """
    proc_w, proc_h = int(proc_size[0]), int(proc_size[1])
    orig_w, orig_h = (int(orig_size[0]), int(orig_size[1])) if orig_size else (proc_w, proc_h)
    sx = float(orig_w) / float(proc_w) if proc_w > 0 else 1.0
    sy = float(orig_h) / float(proc_h) if proc_h > 0 else 1.0
    need_scale = abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6
    out_w, out_h = (orig_w, orig_h) if need_scale else (proc_w, proc_h)

    payload = empty_coco_payload(
        out_w, out_h, orig_width=orig_w, orig_height=orig_h, resized=bool(resized or need_scale)
    )
    if not detections:
        return payload

    try:
        from pycocotools import mask as mask_util
    except ImportError:
        mask_util = None

    # 无正式映射的 prompt：本响应当场分配稳定临时 id（≥100001）
    fallback_ids: dict[str, int] = {}
    categories_by_id: dict[int, dict] = {}
    annotations = []

    for det in detections:
        prompt = str(det.get("prompt", "")).strip()
        prompt_key = _normalize_prompt_key(prompt)
        cat_id = resolve_prompt_category_id(prompt)
        if cat_id is None:
            if prompt_key not in fallback_ids:
                fallback_ids[prompt_key] = 100001 + len(fallback_ids)
            cat_id = fallback_ids[prompt_key]

        if cat_id not in categories_by_id:
            categories_by_id[cat_id] = {
                "id": int(cat_id),
                "name": prompt,
                "name_zh": TRANSLATION.get(prompt, TRANSLATION.get(prompt_key, prompt)),
                "name_en": det.get("prompt_en") or prompt_key,
            }

        box = det.get("box")
        if box is None:
            continue
        box_arr = np.asarray(box, dtype=np.float64).reshape(-1)
        if box_arr.size < 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in box_arr[:4]]
        if need_scale:
            x1, x2 = x1 * sx, x2 * sx
            y1, y2 = y1 * sy, y2 * sy
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)

        mb = det.get("_mask_bool")
        if mb is None:
            mb = _mask_to_bool_hw(det.get("mask"), proc_h, proc_w)
        if mb is not None and need_scale and mb.shape != (out_h, out_w):
            m_img = Image.fromarray(mb.astype(np.uint8) * 255)
            m_img = m_img.resize((out_w, out_h), Image.NEAREST)
            mb = np.array(m_img) > 0

        segmentation = None
        area = float(bw * bh)
        if mb is not None and mb.any() and mask_util is not None:
            rle = mask_util.encode(np.asfortranarray(mb.astype(np.uint8)))
            if isinstance(rle.get("counts"), bytes):
                rle["counts"] = rle["counts"].decode("utf-8")
            segmentation = {"size": [int(out_h), int(out_w)], "counts": rle["counts"]}
            area = float(mask_util.area(rle))
        elif mb is not None and mb.any():
            # 无 pycocotools 时退回多边形外接框四点（仍可被部分工具读取）
            ys, xs = np.where(mb)
            if len(xs) > 0:
                mx1, mx2 = float(xs.min()), float(xs.max())
                my1, my2 = float(ys.min()), float(ys.max())
                if need_scale:
                    mx1, mx2, my1, my2 = mx1 * sx, mx2 * sx, my1 * sy, my2 * sy
                segmentation = [[mx1, my1, mx2, my1, mx2, my2, mx1, my2]]
                area = float(mb.sum()) * (sx * sy if need_scale else 1.0)

        ann = {
            "id": len(annotations) + 1,
            "image_id": int(image_id),
            "category_id": int(cat_id),
            "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
            "area": round(float(area), 2),
            "iscrowd": 0,
            "score": round(float(det.get("score", 0.0)), 5),
            "prompt": prompt,
            "prompt_en": det.get("prompt_en") or prompt,
        }
        if segmentation is not None:
            ann["segmentation"] = segmentation
        annotations.append(ann)

    payload["categories"] = [categories_by_id[k] for k in sorted(categories_by_id)]
    payload["annotations"] = annotations
    return payload


def _detections_from_predictor_state(state, prompt: str, width: int, height: int) -> list:
    """单提示词路径：从 predictor state 抽出与多提示词一致的 detection 列表。"""
    if not state or "boxes" not in state or len(state["boxes"]) == 0:
        return []

    boxes = state["boxes"]
    masks = state.get("out_binary_masks")
    if masks is None:
        masks = state.get("masks")
    if masks is None:
        masks = state.get("pred_masks")
    scores = state.get("scores")

    if _TORCH is not None and isinstance(boxes, _TORCH.Tensor):
        boxes = boxes.detach().float().cpu().numpy()
    if _TORCH is not None and isinstance(scores, _TORCH.Tensor):
        scores = scores.detach().float().cpu().numpy()

    boxes = np.asarray(boxes)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    num_boxes = len(boxes)
    mask_list = _split_instance_masks(masks, num_boxes)

    if scores is None:
        score_list = [1.0] * num_boxes
    else:
        score_list = np.asarray(scores).flatten().tolist()
        if len(score_list) != num_boxes:
            score_list = [1.0] * num_boxes

    dets = []
    for box, mask, score in zip(boxes, mask_list, score_list):
        box_arr = np.asarray(box, dtype=np.float32)
        if float(np.max(box_arr)) <= 1.0:
            box_arr = box_arr * np.array([width, height, width, height], dtype=np.float32)
        mb = _mask_to_bool_hw(mask, height, width)
        dets.append(
            {
                "prompt": prompt or "",
                "box": box_arr,
                "mask": mask,
                "_mask_bool": mb,
                "score": float(score),
            }
        )
    return dets

# 初始化模型
def initialize_models(lora_config_path=None, lora_weights_path=None):
    """服务版：不加载模型。推理由 sam3_infer HTTP 网关完成。"""
    return None, None

# 全局预测器实例（服务版恒为 None，segment_image 走 HTTP）
image_predictor, video_predictor = None, None


def check_gateway() -> str:
    """检查 HTTP 网关是否可达，返回提示信息。"""
    try:
        r = requests.get(f"{GATEWAY_URL}/health", timeout=10)
        if r.status_code == 200:
            j = r.json()
            return f"✅ HTTP 网关可达: {GATEWAY_URL} (status={j.get('status', '?')})"
        return f"⚠️ HTTP 网关响应异常: HTTP {r.status_code}"
    except Exception as e:
        return f"❌ HTTP 网关不可达: {GATEWAY_URL} | {e}"

def handle_image_click(img, original_img, evt: gr.SelectData, mode, current_points, current_boxes, click_state):
    """处理图像点击事件，提供实时视觉反馈"""
    if img is None:
        return img, current_points, current_boxes, click_state, "请先上传图像"
    
    # 如果没有原始图像，就使用当前图像作为原始图像
    if original_img is None:
        original_img = img.copy()
        
    # 基于当前显示的图像进行绘制
    vis_img = img.copy()
    
    x, y = evt.index
    x, y = int(x), int(y)
    
    info_msg = ""
    
    if mode == "📍 点提示 (Point)":
        new_point = f"{x},{y}"
        if current_points:
            current_points += f";{new_point}"
        else:
            current_points = new_point
            
        # 在图像上画红色圆点
        cv2.circle(vis_img, (x, y), 6, (255, 0, 0), -1) # 红色实心圆
        cv2.circle(vis_img, (x, y), 6, (255, 255, 255), 1) # 白色描边
        
        info_msg = f"✅ 已添加点: {new_point}"
        return vis_img, current_points, current_boxes, None, info_msg
        
    elif mode == "🔲 框提示 (Box)":
        if click_state is None:
            # 第一次点击 - 画起点（蓝色）
            click_state = [x, y]
            cv2.circle(vis_img, (x, y), 6, (0, 0, 255), -1) # 蓝色实心圆
            cv2.circle(vis_img, (x, y), 6, (255, 255, 255), 1) # 白色描边
            info_msg = f"🔵 已记录起点: {x},{y}，请点击对角点完成框选"
            return vis_img, current_points, current_boxes, click_state, info_msg
        else:
            # 第二次点击 - 画框（绿色）
            x1, y1 = click_state
            x2, y2 = x, y
            
            xmin = min(x1, x2)
            ymin = min(y1, y2)
            xmax = max(x1, x2)
            ymax = max(y1, y2)
            
            # 确保框有大小
            if xmin == xmax: xmax += 1
            if ymin == ymax: ymax += 1
            
            new_box = f"{xmin},{ymin},{xmax},{ymax}"
            if current_boxes:
                current_boxes += f";{new_box}"
            else:
                current_boxes = new_box
            
            # 画绿色矩形框
            cv2.rectangle(vis_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 3)
                
            info_msg = f"✅ 已添加框: {new_box}"
            return vis_img, current_points, current_boxes, None, info_msg
    
    return vis_img, current_points, current_boxes, click_state, info_msg


def _limit_image_max_side(image: Image.Image, max_side: int) -> tuple[Image.Image, bool]:
    if max_side <= 0:
        return image, False
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image, False
    scale = max_side / longest
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return image.resize((nw, nh), Image.LANCZOS), True


def _tensor_to_numpy(t):
    """autocast/bf16 张量需先转 float32 再进 NumPy。"""
    if _TORCH is not None and isinstance(t, _TORCH.Tensor):
        return t.detach().float().cpu().numpy()
    return t


def _split_instance_masks(masks, num_boxes: int) -> list:
    """把 predictor 的 masks 拆成与 boxes 对齐的 [H,W] 列表。

    SAM3 `state['masks']` 常见形状是 [N, 1, H, W]；旧逻辑只处理了 N=1，
    多实例时掩码被全部丢掉，COCO 就只剩框。
    """
    if masks is None or num_boxes <= 0:
        return [None] * max(0, num_boxes)
    if _TORCH is not None and isinstance(masks, _TORCH.Tensor):
        masks = _tensor_to_numpy(masks)
    if isinstance(masks, (list, tuple)):
        out = []
        for m in masks:
            if _TORCH is not None and isinstance(m, _TORCH.Tensor):
                m = _tensor_to_numpy(m)
            out.append(m)
        if len(out) != num_boxes:
            out = (out + [None] * num_boxes)[:num_boxes]
        return out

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
        print(f"警告：掩码数量 ({len(lst)}) 与框数量 ({num_boxes}) 不匹配")
        lst = (lst + [None] * num_boxes)[:num_boxes]
    return lst


def _mask_to_bool_hw(mask, height, width):
    """将单张掩码转为与原图同尺寸的 bool HW；无效则返回 None。"""
    if mask is None:
        return None
    if _TORCH is not None and isinstance(mask, _TORCH.Tensor):
        mask = _tensor_to_numpy(mask)
    if mask.dtype in (np.float32, np.float64):
        mask = mask > 0.5
    else:
        mask = mask.astype(bool)
    if mask.ndim > 2:
        mask = np.squeeze(mask)
    if mask.ndim != 2:
        return None
    if mask.shape != (height, width):
        from PIL import Image as PILImage
        m = PILImage.fromarray(mask.astype(np.uint8) * 255)
        m = m.resize((width, height), PILImage.NEAREST)
        mask = np.array(m) > 0
    return mask


def _passes_min_mask_area(mask, img_h: int, img_w: int, min_area_ratio: float) -> bool:
    """掩码面积粗筛：去掉非常小的噪声区域。"""
    if min_area_ratio <= 0.0:
        return True
    mb = _mask_to_bool_hw(mask, img_h, img_w)
    if mb is None:
        return True
    area = float(mb.sum())
    return (area / float(max(1, img_h * img_w))) >= float(min_area_ratio)


VIZ_STYLE_UI_CHOICES = [
    "自适应紧凑（推荐）",
    "框内小字",
    "仅掩码着色",
    "经典框外标签",
]
VIZ_STYLE_DEFAULT_UI = "自适应紧凑（推荐）"
_VIZ_STYLE_ALIASES = {
    "自适应紧凑（推荐）": "adaptive",
    "自适应": "adaptive",
    "adaptive": "adaptive",
    "框内小字": "center",
    "center": "center",
    "仅掩码着色": "mask",
    "仅掩码": "mask",
    "mask": "mask",
    "经典框外标签": "classic",
    "classic": "classic",
}


def _normalize_viz_style(raw) -> str:
    if raw is None or str(raw).strip() == "":
        env = os.environ.get("SAM3_VIZ_STYLE", "adaptive")
        return _VIZ_STYLE_ALIASES.get(str(env).strip(), _VIZ_STYLE_ALIASES.get(str(env).strip().lower(), "adaptive"))
    key = str(raw).strip()
    if key in _VIZ_STYLE_ALIASES:
        return _VIZ_STYLE_ALIASES[key]
    return _VIZ_STYLE_ALIASES.get(key.lower(), "adaptive")


def _approx_label_rect(cx, cy, text, fontsize, img_w, img_h):
    """把 matplotlib 字号粗略换算成图像像素，用于标签避让。"""
    px_per_pt = max(float(img_w), float(img_h)) / 900.0
    width = 0.0
    for ch in str(text):
        width += (1.05 if ord(ch) > 127 else 0.52) * fontsize * px_per_pt
    height = 1.45 * fontsize * px_per_pt
    pad = 0.28 * fontsize * px_per_pt
    # 略放大，避免估算偏小导致视觉上仍叠字
    width *= 1.25
    height *= 1.35
    pad *= 1.2
    return (
        cx - width / 2.0 - pad,
        cy - height / 2.0 - pad,
        cx + width / 2.0 + pad,
        cy + height / 2.0 + pad,
    )


def _rects_overlap(a, b, gap=8.0) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 + gap < bx1 or bx2 + gap < ax1 or ay2 + gap < by1 or by2 + gap < ay1)


def _clamp_label_xy(tx, ty, text, fontsize, img_w, img_h):
    """把标签中心限制在图内，避免半截出画。"""
    rect = _approx_label_rect(tx, ty, text, fontsize, img_w, img_h)
    rw = rect[2] - rect[0]
    rh = rect[3] - rect[1]
    tx = min(max(tx, rw / 2.0 + 2.0), float(img_w) - rw / 2.0 - 2.0)
    ty = min(max(ty, rh / 2.0 + 2.0), float(img_h) - rh / 2.0 - 2.0)
    return tx, ty


def _label_anchor_candidates(x1, y1, x2, y2, img_w, img_h, occupied=None, prefer_inside=True):
    """标签候选点。大框优先框内；小框优先框外（现有错开模式）。"""
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    dy = max(16.0, min(bh * 0.28, 32.0))
    dx = max(24.0, min(bw * 0.28, 52.0))
    # 框内：中心 + 靠内上/下/左/右（仍落在框内）
    inset_y = max(10.0, min(bh * 0.22, 28.0))
    inset_x = max(14.0, min(bw * 0.22, 40.0))
    inside = [
        (cx, cy),
        (cx, y1 + inset_y),
        (cx, y2 - inset_y),
        (x1 + inset_x, cy),
        (x2 - inset_x, cy),
        (x1 + inset_x, y1 + inset_y),
        (x2 - inset_x, y1 + inset_y),
        (x1 + inset_x, y2 - inset_y),
        (x2 - inset_x, y2 - inset_y),
        (cx - dx * 0.35, cy),
        (cx + dx * 0.35, cy),
        (cx, cy - dy * 0.35),
        (cx, cy + dy * 0.35),
    ]
    # 框外：贴边上/下/左右（小框或框内放不下时用）
    outside = [
        (cx, y1 - dy),
        (cx, y2 + dy),
        (x1 + bw * 0.25, y1 - dy),
        (x1 + bw * 0.75, y1 - dy),
        (x1 + bw * 0.25, y2 + dy),
        (x1 + bw * 0.75, y2 + dy),
        (x1 - 8.0, cy),
        (x2 + 8.0, cy),
        (cx - dx, y1 - dy),
        (cx + dx, y1 - dy),
        (cx - dx, y2 + dy),
        (cx + dx, y2 + dy),
        (cx, y1 - 2.0 * dy),
        (cx, y2 + 2.0 * dy),
    ]

    occ_centers = []
    if occupied:
        for r in occupied:
            occ_centers.append(((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5))

    def _min_dist2(p):
        if not occ_centers:
            return 1e18
        return min((p[0] - ox) ** 2 + (p[1] - oy) ** 2 for ox, oy in occ_centers)

    raw = (inside + outside) if prefer_inside else (outside + inside)
    if occ_centers:
        min_sep2 = (dy * 1.0) ** 2
        far = [p for p in raw if _min_dist2(p) >= min_sep2]
        near = [p for p in raw if _min_dist2(p) < min_sep2]
        # 保持 inside/outside 相对优先级：只在同类内按距离排
        def _stable_far_first(seq):
            f = [p for p in seq if _min_dist2(p) >= min_sep2]
            n = [p for p in seq if _min_dist2(p) < min_sep2]
            f.sort(key=lambda p: -_min_dist2(p))
            return f + n

        if prefer_inside:
            raw = _stable_far_first(inside) + _stable_far_first(outside)
        else:
            raw = _stable_far_first(outside) + _stable_far_first(inside)

    seen = set()
    out = []
    for tx, ty in raw:
        key = (round(tx, 1), round(ty, 1))
        if key in seen:
            continue
        seen.add(key)
        out.append((tx, ty))
    return out


def _rect_mostly_inside_box(rect, x1, y1, x2, y2, margin=2.0) -> bool:
    return (
        rect[0] >= x1 - margin
        and rect[1] >= y1 - margin
        and rect[2] <= x2 + margin
        and rect[3] <= y2 + margin
    )


def _place_label_avoiding(
    x1, y1, x2, y2, label, fontsize, occupied, img_w, img_h, prefer_short_label=None, prefer_inside=True
):
    """为标签找一个不与已有标签重叠的位置；必要时缩短文案再试。

    返回 (tx, ty, label, rect) 或 None（实在放不下才放弃）。
    """
    variants = [label]
    if prefer_short_label and prefer_short_label != label:
        variants.append(prefer_short_label)

    for text in variants:
        for tx0, ty0 in _label_anchor_candidates(
            x1, y1, x2, y2, img_w, img_h, occupied, prefer_inside=prefer_inside
        ):
            tx, ty = _clamp_label_xy(tx0, ty0, text, fontsize, img_w, img_h)
            rect = _approx_label_rect(tx, ty, text, fontsize, img_w, img_h)
            if any(_rects_overlap(rect, prev) for prev in occupied):
                continue
            # 大框优先：尽量要求标签落在框内；框内候选耗尽后再接受框外
            if prefer_inside and not _rect_mostly_inside_box(rect, x1, y1, x2, y2):
                continue
            return tx, ty, text, rect

    # 大框若框内全冲突，再允许框外错开
    if prefer_inside:
        for text in variants:
            for tx0, ty0 in _label_anchor_candidates(
                x1, y1, x2, y2, img_w, img_h, occupied, prefer_inside=False
            ):
                tx, ty = _clamp_label_xy(tx0, ty0, text, fontsize, img_w, img_h)
                rect = _approx_label_rect(tx, ty, text, fontsize, img_w, img_h)
                if any(_rects_overlap(rect, prev) for prev in occupied):
                    continue
                return tx, ty, text, rect
    return None


def _to_rgb01(color) -> tuple[float, float, float]:
    """统一成 matplotlib/OpenCV 共用的 RGB(0~1)。"""
    c = np.asarray(color, dtype=np.float64).reshape(-1)
    if c.size < 3:
        return (0.2, 0.6, 0.9)
    return (float(c[0]), float(c[1]), float(c[2]))


def _rgb01_to_bgr255(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    r, g, b = rgb
    return (
        int(round(max(0.0, min(1.0, b)) * 255)),
        int(round(max(0.0, min(1.0, g)) * 255)),
        int(round(max(0.0, min(1.0, r)) * 255)),
    )


def _render_dets_image(image, dets_vis, text_prompts, viz_style="adaptive"):
    """把检测结果画成 PIL 图：掩码按像素取最高分着色，标签按 viz_style 绘制。"""
    style = _normalize_viz_style(viz_style)
    H, W = image.height, image.width

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(text_prompts), 1)))
    prompt_to_color = {prompt: _to_rgb01(colors[i]) for i, prompt in enumerate(text_prompts)}
    fallback_rgb = _to_rgb01(plt.cm.tab10(0.5))

    dets_sorted = sorted(dets_vis, key=lambda d: -float(d["score"]))
    best_score = np.full((H, W), -1.0, dtype=np.float32)
    best_idx = np.full((H, W), -1, dtype=np.int32)
    for i, det in enumerate(dets_sorted):
        mb = det.get("_mask_bool")
        if mb is None:
            continue
        s = float(det["score"])
        take = mb & (s > best_score)
        best_score[take] = s
        best_idx[take] = i

    overlay = np.zeros((H, W, 4), dtype=np.float32)
    for i, det in enumerate(dets_sorted):
        sel = best_idx == i
        if not np.any(sel):
            continue
        prompt = det["prompt"]
        r, g, b = prompt_to_color.get(prompt, fallback_rgb)
        overlay[sel] = [r, g, b, 0.42]

    # 像素框线：略粗于 1px、远细于上一版，保持好看
    canvas = np.array(image.convert("RGB"), dtype=np.uint8).copy()
    box_thickness = 2
    for i, det in enumerate(dets_sorted):
        mb = det.get("_mask_bool")
        has_mask = mb is not None and mb.any()
        won_pixels = has_mask and np.any(best_idx == i)
        if has_mask and not won_pixels:
            continue
        x1, y1, x2, y2 = [float(v) for v in det["box"]]
        if (x2 - x1) <= 1 or (y2 - y1) <= 1:
            continue
        prompt = det["prompt"]
        rgb = prompt_to_color.get(prompt, fallback_rgb)
        cv2.rectangle(
            canvas,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            _rgb01_to_bgr255(rgb),
            thickness=box_thickness,
            lineType=cv2.LINE_AA,
        )

    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(canvas)
    ax.axis("off")
    ax.imshow(overlay)

    # 短边小于该阈值视为小框：标签优先放框外；否则优先框内
    small_box_short = 48.0

    occupied = []
    for i, det in enumerate(dets_sorted):
        mb = det.get("_mask_bool")
        x1, y1, x2, y2 = [float(v) for v in det["box"]]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        short = min(bw, bh)
        prompt = det["prompt"]
        ch_name = TRANSLATION.get(prompt, prompt)
        rgb = prompt_to_color.get(prompt, fallback_rgb)
        score = float(det["score"])

        has_mask = mb is not None and mb.any()
        won_pixels = has_mask and np.any(best_idx == i)
        # 无掩码时仍画框；有掩码但被更高分实例抢走像素则不画框与标签，减少干扰
        if has_mask and not won_pixels:
            continue

        if style == "classic":
            fontsize, show_score = 10.0, True
        elif style == "mask":
            if short < 18:
                fontsize, show_score = 0.0, False
            elif short < 36:
                fontsize, show_score = 5.5, False
            else:
                fontsize, show_score = 7.0, True
        elif style == "center":
            if short < 16:
                fontsize, show_score = 5.0, False
            elif short < 40:
                fontsize, show_score = 6.0, False
            else:
                fontsize, show_score = 7.5, True
        else:
            # adaptive：掩码着色 + 细框；NMS/互斥后每个实例一框一掩码
            if short < 14:
                fontsize, show_score = 0.0, False
            elif short < 28:
                fontsize, show_score = 5.5, False
            elif short < 56:
                fontsize, show_score = 6.5, False
            else:
                fontsize, show_score = 8.0, True

        if fontsize <= 0:
            continue

        prefer_inside = short >= small_box_short
        # 标签底色与框线同色，略提高不透明度，避免发灰看不像同色
        label_bbox = dict(
            facecolor=rgb,
            alpha=0.92,
            edgecolor=rgb,
            linewidth=0.6,
            pad=0.18,
        )

        if style == "classic":
            label = f"{ch_name}: {score:.2f}"
            placed = _place_label_avoiding(
                x1, y1, x2, y2, label, 10.0, occupied, W, H,
                prefer_short_label=str(ch_name),
                prefer_inside=prefer_inside,
            )
            if placed is None:
                ax.text(
                    x1, max(8.0, y1 - 5), label, fontproperties=prop,
                    bbox=label_bbox,
                    fontsize=10, color="white",
                )
            else:
                tx, ty, text, rect = placed
                occupied.append(rect)
                ax.text(
                    tx, ty, text, fontproperties=prop,
                    bbox=label_bbox,
                    fontsize=10, color="white",
                    ha="center", va="center", clip_on=True, zorder=10,
                )
            continue

        label = f"{ch_name} {score:.2f}" if show_score else str(ch_name)
        placed = _place_label_avoiding(
            x1, y1, x2, y2,
            label,
            fontsize,
            occupied,
            W,
            H,
            prefer_short_label=str(ch_name) if show_score else None,
            prefer_inside=prefer_inside,
        )
        if placed is None:
            # 实在无处可放：大框落中心，小框落框外上方
            if prefer_inside:
                tx, ty = _clamp_label_xy(x1 + bw / 2.0, y1 + bh / 2.0, str(ch_name), fontsize, W, H)
            else:
                tx, ty = _clamp_label_xy(x1 + bw / 2.0, max(10.0, y1 - 14.0), str(ch_name), fontsize, W, H)
            text = str(ch_name)
            rect = _approx_label_rect(tx, ty, text, fontsize, W, H)
        else:
            tx, ty, text, rect = placed
        occupied.append(rect)

        # 仅小框/框外标签偏离中心较远时画引导线（同框色）
        box_cx, box_cy = x1 + bw / 2.0, y1 + bh / 2.0
        if (not prefer_inside) and (tx - box_cx) ** 2 + (ty - box_cy) ** 2 > 28.0 ** 2:
            ax.plot(
                [box_cx, tx], [box_cy, ty],
                color=rgb, linewidth=0.9, alpha=0.9, zorder=9, solid_capstyle="round",
            )

        ax.text(
            tx, ty, text, fontproperties=prop,
            bbox=label_bbox,
            fontsize=fontsize, color="white",
            ha="center", va="center", clip_on=True, zorder=10,
        )

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    buf.seek(0)
    result_image = Image.open(buf)
    plt.close()
    return result_image


def _http_infer(image, en_prompts: list) -> dict:
    """调用 sam3_infer HTTP /infer，返回 {"results": [...], "infer_ms": ...}。

    服务端 (gRPC) 内部完成：批量 grounding、per-class 阈值过滤、presence gate、
    mask NMS、跨类互斥、滑窗补检 (tile refine)，并返回原图坐标。
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    files = {"image": ("image.jpg", buf.getvalue(), "image/jpeg")}
    data = {"prompts": ",".join(en_prompts)}
    try:
        r = requests.post(
            f"{GATEWAY_URL}/infer", files=files, data=data, timeout=HTTP_TIMEOUT
        )
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"HTTP 网关请求失败: {e}")
    if r.status_code != 200:
        try:
            j = r.json()
            detail = j.get("detail") or j.get("message") or str(j)
        except Exception:
            detail = r.text[:300]
        raise RuntimeError(f"推理失败 (HTTP {r.status_code}): {detail}")
    payload = r.json()
    if payload.get("status") == "error" or "error" in payload:
        raise RuntimeError(f"推理错误: {payload.get('error')}")
    return payload


def _rle_to_bool_mask(rle, height: int, width: int):
    """COCO RLE (pycocotools, counts 为 str) -> bool [H,W]；失败返回 None。"""
    if not rle:
        return None
    try:
        from pycocotools import mask as mask_util
        m = mask_util.decode(rle)
        if m is None:
            return None
        m = np.asarray(m)
        if m.ndim == 3:
            m = m[:, :, 0]
        return m.astype(bool)
    except Exception:
        return None


def segment_image(
    input_image,
    text_prompt,
    confidence_threshold,
    point_prompt,
    box_prompt,
    original_image=None,
    viz_style=VIZ_STYLE_DEFAULT_UI,
    progress=gr.Progress()
):
    """图像分割功能，支持多个文本提示词同时分割；返回 (结果图, 分析报告, COCO标注JSON)。

    服务版：推理由 sam3_infer HTTP 网关完成，本函数负责 中英转换/调用/渲染/COCO/报告。
    """
    # 优先使用原始图像，如果不存在则使用输入图像
    image_to_process = original_image if original_image is not None else input_image

    if image_to_process is None:
        return None, "请上传图像", empty_coco_payload()

    if point_prompt or box_prompt:
        return (
            image_to_process,
            "⚠️ HTTP 服务版暂不支持点/框交互提示，请仅使用文本提示（推理由 sam3_infer 服务完成）",
            empty_coco_payload(),
        )

    if not text_prompt:
        return None, "请提供至少一个文本提示（支持中文/英文，多行或逗号分隔）", empty_coco_payload()

    try:
        start_time = time.time()
        progress(0.1, desc="正在处理图像...")

        # 转换图像格式
        if isinstance(image_to_process, np.ndarray):
            image = Image.fromarray(image_to_process).convert("RGB")
        else:
            image = image_to_process.convert("RGB")
        orig_size = image.size  # 服务端返回原图坐标，无需本地缩图

        def _coco_from_dets(dets):
            return build_coco_from_detections(
                dets,
                proc_size=orig_size,
                orig_size=orig_size,
                resized=False,
                image_id=0,
            )

        empty_coco = empty_coco_payload(
            orig_size[0],
            orig_size[1],
            orig_width=orig_size[0],
            orig_height=orig_size[1],
            resized=False,
        )

        # 解析文本提示（支持多行或逗号分隔，中英文均可）
        text_prompts = []
        if text_prompt:
            lines = text_prompt.strip().split('\n')
            for line in lines:
                parts = [p.strip() for p in line.split(',') if p.strip()]
                text_prompts.extend(parts)
            text_prompts = list(dict.fromkeys([p for p in text_prompts if p]))

        if not text_prompts:
            return None, "请提供至少一个文本提示", empty_coco

        # 中英转换：中文 -> 英文送模型（映射失败原样传递，不强归一）；保留显示名
        display_prompts = []
        model_prompts = []
        display_map = {}  # 英文 class -> 中文显示名（服务端返回英文）
        for p in text_prompts:
            en = to_model_prompt(p)
            zh = display_prompt(p)
            display_map.setdefault(en, zh)
            display_prompts.append(zh)
            model_prompts.append(en)
        # 按模型 prompt 去重（保留顺序）
        seen = set()
        dedup_model = []
        for p in model_prompts:
            if p not in seen:
                seen.add(p)
                dedup_model.append(p)
        model_prompts = dedup_model

        progress(0.3, desc="调用推理服务...")
        payload = _http_infer(image, model_prompts)
        infer_ms = payload.get("infer_ms")

        H, W = orig_size[1], orig_size[0]
        all_detections = []
        for item in payload.get("results", []):
            en = str(item.get("class", "")).strip()
            if not en:
                continue
            zh = item.get("class_zh") or display_map.get(en) or en_to_zh(en)
            score = float(item.get("score", 0.0))
            box = item.get("box")
            if not box or len(box) < 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
            mask = _rle_to_bool_mask(item.get("mask_rle"), H, W)
            cls_thr = resolve_prompt_threshold(en, confidence_threshold)
            all_detections.append({
                "prompt": zh,          # 对外中文显示名
                "prompt_en": en,       # 保留英文（模型原始输出）
                "box": np.array([x1, y1, x2, y2], dtype=np.float64),
                "mask": mask,
                "_mask_bool": mask,
                "score": score,
                "class_thr": cls_thr,
            })

        if not all_detections:
            return image, (
                "⚠️ 未检测到任何对象，请尝试调整提示或降低置信度阈值\n"
                "（per-class 阈值与 93MR 一致；服务端已执行滑窗补检）"
            ), empty_coco

        # 服务端已执行 mask NMS + 滑窗补检（参数与 93MR 一致），此处直接渲染
        result_image = _render_dets_image(
            image, all_detections, display_prompts, viz_style
        )

        processing_time = time.time() - start_time
        post_nms_by_prompt = {}
        for d in all_detections:
            post_nms_by_prompt[d["prompt"]] = post_nms_by_prompt.get(d["prompt"], 0) + 1
        svc_txt = f"服务端推理 {infer_ms:.0f}ms" if infer_ms else "服务端推理"
        info = (
            f"✨ 处理完成 | 总耗时: {processing_time:.2f}s（{svc_txt}）| "
            f"共 {len(all_detections)} 个实例\n"
            f"（掩码 NMS IoU={MULTI_PROMPT_NMS_IOU}，跨类框 IoU={CROSS_CLASS_BOX_IOU}；"
            f"粗筛/滑窗补检由服务端执行，阈值文件与 93MR 一致）\n"
        )
        info += "各提示词（NMS 后）：\n"
        for p in display_prompts:
            info += f"  「{p}」: {post_nms_by_prompt.get(p, 0)}\n"
        return result_image, info, _coco_from_dets(all_detections)

    except Exception as e:
        err = str(e)
        if "HTTP 网关" in err or "推理失败" in err or "推理错误" in err:
            err += " | 请确认 sam3_infer 服务 (gRPC+HTTP gateway) 已启动且配置一致"
        return None, f"❌ 处理失败: {err}", empty_coco_payload()


def convert_output_format(outputs):
    """转换模型输出格式以适配可视化函数"""
    if not outputs: return {}
    
    # 简化版的转换逻辑，复用之前的核心逻辑
    if "out_binary_masks" in outputs:
        formatted_outputs = {
            "out_boxes_xywh": [], "out_probs": [], "out_obj_ids": [], "out_binary_masks": []
        }
        
        masks = outputs["out_binary_masks"]
        if not isinstance(masks, (list, np.ndarray)): masks = [masks]
        formatted_outputs["out_binary_masks"] = list(masks)
        
        if "out_obj_ids" in outputs: formatted_outputs["out_obj_ids"] = list(outputs["out_obj_ids"])
        else: formatted_outputs["out_obj_ids"] = list(range(len(masks)))
            
        if "out_probs" in outputs: formatted_outputs["out_probs"] = list(outputs["out_probs"])
        else: formatted_outputs["out_probs"] = [1.0] * len(masks)

        if "out_boxes_xywh" in outputs:
            formatted_outputs["out_boxes_xywh"] = list(outputs["out_boxes_xywh"])
        else:
            # 计算边界框
            for mask in formatted_outputs["out_binary_masks"]:
                if isinstance(mask, np.ndarray) and mask.any():
                    rows = np.any(mask, axis=1)
                    cols = np.any(mask, axis=0)
                    if rows.any() and cols.any():
                        y_min, y_max = np.where(rows)[0][[0, -1]]
                        x_min, x_max = np.where(cols)[0][[0, -1]]
                        h, w = mask.shape
                        formatted_outputs["out_boxes_xywh"].append([x_min/w, y_min/h, (x_max-x_min)/w, (y_max-y_min)/h])
                    else: formatted_outputs["out_boxes_xywh"].append([0,0,0,0])
                else: formatted_outputs["out_boxes_xywh"].append([0,0,0,0])
        return formatted_outputs
        
    # Fallback logic omitted for brevity as it mirrors previous implementation
    # ... (保持之前的辅助逻辑)
    # 这里为了节省空间，我们假设主要路径走通，如果需要完整fallback逻辑可以参考上一版代码
    # 但为了稳健性，这里保留基本的掩码处理
    elif "masks" in outputs:
         formatted_outputs = {"out_boxes_xywh": [], "out_probs": [], "out_obj_ids": [], "out_binary_masks": []}
         masks = outputs["masks"]
         # Handle list or tensor
         if not isinstance(masks, list) and hasattr(masks, 'shape'):
             if len(masks.shape) == 4: masks = [m[0] for m in _tensor_to_numpy(masks)]
             elif len(masks.shape) == 3: masks = [m for m in _tensor_to_numpy(masks)]
         
         for i, mask in enumerate(masks):
             if hasattr(mask, 'shape') and len(mask.shape) > 2: mask = mask.squeeze()
             formatted_outputs["out_binary_masks"].append(mask)
             formatted_outputs["out_obj_ids"].append(i)
             formatted_outputs["out_probs"].append(1.0)
             # 简单box计算
             if isinstance(mask, np.ndarray) and mask.any():
                 h, w = mask.shape
                 y, x = np.where(mask)
                 formatted_outputs["out_boxes_xywh"].append([x.min()/w, y.min()/h, (x.max()-x.min())/w, (y.max()-y.min())/h])
             else: formatted_outputs["out_boxes_xywh"].append([0,0,0,0])
         return formatted_outputs
         
    return {}

def process_video(
    input_video,
    text_prompt,
    confidence_threshold,
    progress=gr.Progress()
):
    """视频处理功能（HTTP 服务版不支持，保留签名返回提示）。"""
    return None, "⚠️ HTTP 服务版不支持视频跟踪，请使用图像分割"

def create_demo():
    """创建美化后的Gradio演示界面"""
    
    # 自定义CSS
    custom_css = """
    .container { max-width: 1200px; margin: auto; padding-top: 20px; }
    h1 { text-align: center; font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; color: #2d3748; margin-bottom: 10px; }
    .description { text-align: center; font-size: 1.1em; color: #4a5568; margin-bottom: 30px; }
    .gr-button-primary { background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%); border: none; }
    .gr-box { border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
    #interaction-info { font-weight: bold; color: #2b6cb0; text-align: center; background-color: #ebf8ff; padding: 10px; border-radius: 5px; border: 1px solid #bee3f8; }
    
    /* 让Radio按钮组水平撑满 */
    .mode-radio .wrap { display: flex; width: 100%; gap: 10px; }
    .mode-radio .wrap label { flex: 1; justify-content: center; text-align: center; }
    """

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        font=[gr.themes.GoogleFont('Inter'), 'ui-sans-serif', 'system-ui', 'sans-serif']
    )

    with gr.Blocks(theme=theme, css=custom_css, title="SAM3 交互式视觉工作台") as demo:
        
        with gr.Column(elem_classes="container"):
            gr.Markdown("# 👁️ SAM3 交互式视觉工作台")
            gr.Markdown(
                "基于 SAM3 的下一代图像分割"
                + ("与视频跟踪系统" if ENABLE_VIDEO else "系统（昇腾 NPU 图像推理模式）")
                + " | 支持多文本提示词同时分割",
                elem_classes="description",
            )
            
            with gr.Tabs():
                # ================= 图像分割标签页 =================
                with gr.TabItem("🖼️ 智能图像分割", id="tab_image"):
                    with gr.Row():
                        # 左侧控制栏
                        with gr.Column(scale=1):
                            image_input = gr.Image(type="numpy", label="原始图像 (点击进行交互)", elem_id="input_image")
                            
                            # 存储原始图像状态
                            original_image_state = gr.State(None)
                            click_state = gr.State(None) 
                            
                            with gr.Group():
                                gr.Markdown("### 🎮 交互模式")
                                # 第一行：模式选择
                                interaction_mode = gr.Radio(
                                    choices=["📍 点提示 (Point)", "🔲 框提示 (Box)"],
                                    value="📍 点提示 (Point)",
                                    label="选择模式",
                                    show_label=False,
                                    elem_classes="mode-radio"
                                )
                                # 第二行：清空按钮（全宽）
                                with gr.Row():
                                    clear_prompts_btn = gr.Button("🗑️ 清空提示 (Clear Prompts)", size="sm", variant="secondary")
                                
                                interaction_info = gr.Markdown("👆 点击图像开始添加提示...", elem_id="interaction-info")
                            
                            with gr.Accordion("📝 高级提示选项", open=True):
                                text_prompt = gr.Textbox(
                                    label="📝 文本提示 (Text Prompt)",
                                    placeholder="每行一个提示词，例如:\na cat\na dog\n或用逗号分隔: cat, dog",
                                    lines=3
                                )
                                
                                with gr.Row():
                                    gr.Markdown("示例快速填充：")
                                    example_text_btn = gr.Button("🐱 猫 | 🐶 狗", size="sm")
                                    example_point_btn = gr.Button("📍 示例点", size="sm")
                                
                                with gr.Row(visible=False): # 隐藏原始坐标输入框，保持后端逻辑但减少界面干扰
                                    point_prompt = gr.Textbox(label="点坐标")
                                    box_prompt = gr.Textbox(label="框坐标")
                            
                            confidence_threshold = gr.Slider(
                                minimum=0.0, maximum=1.0, value=0.4, step=0.05,
                                label="🎯 置信度阈值 (Confidence)"
                            )
                            viz_style = gr.Radio(
                                choices=VIZ_STYLE_UI_CHOICES,
                                value=VIZ_STYLE_DEFAULT_UI,
                                label="🖌️ 结果图画法（小目标多时建议用自适应或仅掩码）",
                            )
                            
                            segment_button = gr.Button("🚀 开始分割 (Segment)", variant="primary", size="lg")
                            
                        # 右侧结果栏
                        with gr.Column(scale=1):
                            image_output = gr.Image(type="numpy", label="✨ 分割结果")
                            image_info = gr.Textbox(label="📊 分析报告", interactive=False, lines=2)
                            image_coco = gr.JSON(label="📦 COCO 分割标注")
                    
                    # 事件绑定
                    
                    # 1. 上传图片时保存原图
                    def store_original_image(img): return img, None # Reset click state
                    image_input.upload(fn=store_original_image, inputs=[image_input], outputs=[original_image_state, click_state])
                    
                    # 2. 点击图片处理
                    image_input.select(
                        fn=handle_image_click,
                        inputs=[image_input, original_image_state, interaction_mode, point_prompt, box_prompt, click_state],
                        outputs=[image_input, point_prompt, box_prompt, click_state, interaction_info]
                    )
                    
                    # 3. 清空提示
                    def clear_prompts(orig_img):
                        if orig_img is None: return None, "", "", None, "请先上传图像"
                        return orig_img, "", "", None, "♻️ 提示已清空，图像已重置"
                    clear_prompts_btn.click(
                        fn=clear_prompts,
                        inputs=[original_image_state],
                        outputs=[image_input, point_prompt, box_prompt, click_state, interaction_info]
                    )
                    
                    # 4. 分割按钮
                    segment_button.click(
                        fn=segment_image,
                        inputs=[image_input, text_prompt, confidence_threshold, point_prompt, box_prompt, original_image_state, viz_style],
                        outputs=[image_output, image_info, image_coco],
                        api_name="segment_image",
                    )
                    
                    # 5. 示例按钮
                    example_text_btn.click(fn=lambda: "cat\ndog\nperson", outputs=[text_prompt])
                    example_point_btn.click(fn=lambda: "100,100", outputs=[point_prompt])

                if ENABLE_VIDEO:
                    # ================= 视频跟踪标签页 =================
                    with gr.TabItem("🎬 视频目标跟踪", id="tab_video"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                video_input = gr.Video(label="📂 上传视频文件")

                                with gr.Group():
                                    video_text_prompt = gr.Textbox(
                                        label="📝 跟踪目标描述",
                                        placeholder="例如：'a person running' (目前仅支持第一帧文本提示)",
                                        lines=2,
                                    )
                                    video_confidence_threshold = gr.Slider(
                                        minimum=0.0,
                                        maximum=1.0,
                                        value=0.5,
                                        step=0.05,
                                        label="🎯 跟踪置信度",
                                    )

                                process_button = gr.Button(
                                    "▶️ 开始跟踪处理", variant="primary", size="lg"
                                )

                            with gr.Column(scale=1):
                                video_output = gr.Video(label="✨ 跟踪结果")
                                video_info = gr.Textbox(label="📊 处理报告", interactive=False)

                        process_button.click(
                            fn=process_video,
                            inputs=[
                                video_input,
                                video_text_prompt,
                                video_confidence_threshold,
                            ],
                            outputs=[video_output, video_info],
                        )
        
        # 页脚
        gr.Markdown("""
        ---
        <div style="text-align: center; color: #718096; font-size: 0.9em;">
            Powered by <strong>SAM3</strong> | 支持多文本提示词分割 | 2025 SAM3 Interactive Studio
        </div>
        """)
    
    return demo

def main():
    """主函数：HTTP 服务版，直接启动 Gradio（不加载模型）。"""
    print(check_gateway())
    print("🚀 正在启动 SAM3 交互式视觉工作台（HTTP 服务版）...")
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("SAM3_GRADIO_PORT", "6006")),
        share=False,
        debug=True,
        allowed_paths=[str(current_dir)]
    )

if __name__ == "__main__":
    main()
