# -*- coding: utf-8 -*-
"""
统一推理引擎（合并版）。

合并 V10（分档批处理 + 结构化 trace）与 v8（自加载配置 + 中文映射 +
白名单 + use_base_model + 滑窗参数覆盖）特性。

配置方式（V8 口径）：引擎 __init__ 自行从文件加载后处理参数
  gradio_inference.yaml  → max_image_side / nms_iou / gate / min_mask_area ...
  class_thresholds.json  → per-class 阈值
  small_tools_whitelist  → 滑窗白名单
  translation / tool_name_mapping → 中英 prompt 映射

推理方式（V10 口径）：
  主路径 = 分档批处理 forward_text + forward_grounding（PAD_PROMPT="object" 填充）
  回退   = 逐 prompt 串行 set_text_prompt

返回值：3 元组 (kept_detections, tile_stats, trace)

构造模式（双模式）：
  A) predictor=None → 自动 _build_predictor（eval 单实例）
  B) predictor 注入 → 跳过模型构建（gRPC server 多实例共享权重）
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image as PILImage

# ============================================================
# sys.path 引导（V8 口径：env > 本地探测 > 容器默认）
# ============================================================
_HERE = Path(__file__).resolve().parent          # examples/infer
_EXAMPLES = _HERE.parent                          # examples
_ROOT = _EXAMPLES.parent                           # sam3 根

_SAM3_PKG_DIR = ""

def _ensure_sys_path():
    global _SAM3_PKG_DIR
    for p in (_HERE, _EXAMPLES):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    sam3_pkg = os.environ.get("SAM3_PKG_PATH", "").strip()
    if not sam3_pkg:
        # ① 本包根：examples 父目录下直接含 sam3/ 核心包
        #    （容器 /root/sam3、服务器部署目录、本地开发树均命中）
        if (_ROOT / "sam3" / "model_builder.py").is_file():
            sam3_pkg = str(_ROOT)
    if not sam3_pkg:
        # ② 容器 / 服务器默认布局：候选目录下含 sam3/ 核心包
        for cand in ("/root/sam3/sam3", "/root/sam3"):
            if Path(cand).is_dir() and (Path(cand) / "sam3" / "model_builder.py").is_file():
                sam3_pkg = cand
                break
    if not sam3_pkg:
        # ③ 自包根向上探测 server_code/sam3（本机开发用）
        probe = _ROOT
        for _ in range(4):
            cand = probe / "server_code" / "sam3"
            if cand.is_dir():
                sam3_pkg = str(cand)
                break
            probe = probe.parent
    if sam3_pkg and sam3_pkg not in sys.path:
        sys.path.insert(0, sam3_pkg)
    _SAM3_PKG_DIR = sam3_pkg

_ensure_sys_path()

# ============================================================
# 模块导入
# ============================================================
from npu_utils import (  # noqa: E402
    empty_device_cache,
    inference_autocast,
    resolve_device,
    setup_npu_environment,
)
from lora_layers import LoRAConfig, apply_lora_to_model, load_lora_weights  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402
from sam3.model.data_misc import FindStage  # noqa: E402
from sam3.model import box_ops  # noqa: E402
import sam3_gradio_inference as _gi  # noqa: E402
import sam3_tile_refine as _tr  # noqa: E402
from zh_en_prompt_map import build_zh_to_en, lookup_en  # noqa: E402

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

log = logging.getLogger("sam3_engine")

# ============================================================
# 默认路径（V8 口径：env > 本地 > 容器）
# ============================================================
DEFAULT_BASE_CHECKPOINT = (
    os.environ.get("SAM3_CHECKPOINT_PATH", "").strip()
    or "/root/sam3_config/models/sam3.pt"
)
DEFAULT_LORA_WEIGHTS = (
    os.environ.get("SAM3_LORA_WEIGHTS", "").strip()
    or "/root/sam3_config/models/lora_best_weights.pt"
)


def _default_bpe_path() -> str:
    env = os.environ.get("SAM3_BPE_PATH", "").strip()
    if env:
        return env
    local = _ROOT / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    if local.is_file():
        return str(local)
    if _SAM3_PKG_DIR:
        return str(Path(_SAM3_PKG_DIR) / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz")
    return str(Path("/root/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"))


DEFAULT_BPE_PATH = _default_bpe_path()
DEFAULT_CLASS_THRESHOLDS = str(_EXAMPLES / "thresholds" / "class_thresholds_unified_k1k8.json")
DEFAULT_INFERENCE_CONFIG = str(_EXAMPLES / "configs" / "gradio_inference.yaml")
DEFAULT_SMALL_TOOLS_WHITELIST = str(_EXAMPLES / "configs" / "small_tools_whitelist.yaml")
DEFAULT_TRANSLATION = str(_EXAMPLES / "configs" / "translation.yaml")
DEFAULT_TOOL_MAPPING = str(_EXAMPLES / "configs" / "tool_name_mapping.yaml")
DEFAULT_TILE_MIN_THRESHOLD = 0.55

PAD_PROMPT = "object"


# ============================================================
# 辅助函数
# ============================================================
def norm_class_name(name) -> str:
    """类名归一化：strip + lower + 合并连续空白。"""
    return " ".join(str(name).strip().lower().split())


def _limit_max_side(image, max_side: int):
    """LANCZOS 等比缩图，最长边不超过 max_side。"""
    if max_side <= 0:
        return image
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return image.resize((nw, nh), PILImage.LANCZOS)


def _passes_min_mask_area(mask, height: int, width: int, min_ratio: float) -> bool:
    """最小掩码面积占比过滤。mask=None 时视为通过。"""
    if min_ratio <= 0.0:
        return True
    if mask is None:
        return True
    m = mask
    if isinstance(m, torch.Tensor):
        m = m.detach().cpu().numpy()
    m = np.asarray(m)
    if m.dtype in (np.float32, np.float64, np.float16):
        m = m > 0.5
    else:
        m = m.astype(bool)
    if m.ndim > 2:
        m = np.squeeze(m)
    if m.ndim != 2:
        return True
    total = float(height * width)
    if total <= 0:
        return True
    return (float(m.sum()) / total) >= float(min_ratio)


def _tensor_to_numpy(t):
    if isinstance(t, torch.Tensor):
        return t.detach().float().cpu().numpy()
    return t


def _box_to_xyxy_pixels(box, width: int, height: int) -> np.ndarray:
    """将相对坐标 box 转换为绝对像素 xyxy。"""
    arr = np.asarray(box, dtype=np.float32).reshape(-1)
    if arr.size < 4:
        return np.zeros(4, dtype=np.float32)
    if float(np.max(arr)) <= 1.0:
        arr = arr * np.array([width, height, width, height], dtype=np.float32)
    return arr[:4]


def _encode_mask_rle(mask, image_shape: Optional[tuple] = None) -> Optional[dict]:
    """将二进制 mask 编码为 COCO RLE dict。

    Args:
        mask: HW bool / uint8 / float tensor/ndarray
        image_shape: (orig_h, orig_w) — 目标尺寸
    Returns:
        {"size": [h, w], "counts": "<rle_string>"} 或 None
    """
    if mask is None:
        return None
    try:
        from pycocotools import mask as mask_utils
    except ImportError:
        return None

    m = mask
    if isinstance(m, torch.Tensor):
        m = m.detach().cpu().numpy()
    m = np.asarray(m)
    if m.dtype in (np.float32, np.float64, np.float16):
        m = m > 0.5
    else:
        m = m.astype(bool)
    if m.ndim > 2:
        m = np.squeeze(m)
    if m.ndim != 2:
        return None

    if image_shape is not None and m.shape != (image_shape[0], image_shape[1]):
        m_pil = PILImage.fromarray(m.astype(np.uint8) * 255)
        m_pil = m_pil.resize((image_shape[1], image_shape[0]), PILImage.NEAREST)
        m = (np.array(m_pil) > 0).astype(np.uint8)

    fortran = np.asfortranarray(m.astype(np.uint8))
    rle = mask_utils.encode(fortran)
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


# ============================================================
# 引擎类
# ============================================================
class Sam3InferenceEngine:
    """统一推理引擎。

    配置自加载（V8 口径）：__init__ 从 YAML / JSON 文件读取后处理参数。
    双构造模式：
      A) predictor=None → 自动 _build_predictor（eval 单实例）
      B) predictor 注入 → 跳过模型构建（gRPC server 多实例）
    """

    def __init__(
        self,
        predictor=None,
        *,
        device: Optional[str] = None,
        # 模型构建参数（predictor=None 时用）
        base_checkpoint: str = DEFAULT_BASE_CHECKPOINT,
        bpe_path: str = DEFAULT_BPE_PATH,
        lora_config: Optional[str] = None,
        lora_weights: Optional[str] = None,
        use_base_model: bool = False,
        # 配置文件路径（V8 口径）
        class_thresholds_file: Optional[str] = None,
        inference_config_file: Optional[str] = None,
        small_tools_whitelist_file: Optional[str] = None,
        translation_file: Optional[str] = None,
        tool_mapping_file: Optional[str] = None,
        # 滑窗参数覆盖
        tile_min_threshold: Optional[float] = DEFAULT_TILE_MIN_THRESHOLD,
        tile_size: Optional[int] = None,
        tile_overlap: Optional[float] = None,
        tile_min_image_side: Optional[int] = None,
        tile_source_max_side: Optional[int] = None,
        min_tool_short_side: Optional[int] = None,
        tile_refine_enabled: Optional[bool] = None,
        # 批处理
        available_buckets: Optional[list[int]] = None,
        verbose: bool = False,
    ):
        # ---- 设备 ----
        self.device = setup_npu_environment() if (device is None) else resolve_device(device)
        if device is not None:
            if self.device == "npu" or str(self.device).startswith("npu"):
                setup_npu_environment()

        # ---- 后处理配置（V8 口径：引擎自加载）----
        self.config = _gi.load_inference_config(
            inference_config_file or DEFAULT_INFERENCE_CONFIG)
        self.max_image_side = int(self.config.get("max_image_side", 1920))
        self.presence_gate_enabled = bool(self.config.get("prompt_presence_gate", True))
        self.presence_gate_threshold = float(self.config.get("prompt_presence_gate_threshold", 0.55))
        self.min_mask_area_ratio = float(self.config.get("min_mask_area_ratio", 0.0002))
        self.nms_iou = float(self.config.get("multi_prompt_nms_iou", 0.7))
        self.max_detections = int(self.config.get("multi_prompt_max_detections", 100))
        self.cross_class_box_iou = float(self.config.get("cross_class_box_iou", 0.7))
        self.nms_mask_max_side = int(self.config.get("nms_mask_max_side", 288))
        self.conf_threshold = 0.05
        self.global_threshold = 0.05

        # ---- 按类阈值（键归一化 strip+lower；同时保留原始键备查）----
        self.class_thresholds: dict[str, float] = {}
        self.class_thresholds_raw: dict[str, float] = {}
        thr_file = (
            class_thresholds_file
            or os.environ.get("SAM3_CLASS_THRESHOLDS_FILE", "")
            or DEFAULT_CLASS_THRESHOLDS
        )
        if thr_file and Path(thr_file).is_file():
            with open(thr_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for k, v in raw.items():
                if str(k).startswith("_"):
                    continue
                self.class_thresholds_raw[str(k)] = float(v)
                self.class_thresholds[norm_class_name(k)] = float(v)
            log.info("按类阈值已加载: %s (%d 类)", thr_file, len(self.class_thresholds))
        else:
            log.warning("按类阈值文件不存在: %s（将全部用 global_threshold）", thr_file)

        # ---- 滑窗参数覆盖（对齐 v8 覆盖模块级全局的做法）----
        if tile_refine_enabled is not None:
            _tr.TILE_REFINE_ENABLED = bool(tile_refine_enabled)
        if tile_min_threshold is not None:
            _tr.TILE_MIN_CLASS_THRESHOLD = float(tile_min_threshold)
        if tile_size is not None:
            _tr.TILE_SIZE = int(tile_size)
        if tile_overlap is not None:
            _tr.TILE_OVERLAP = float(tile_overlap)
        if tile_min_image_side is not None:
            _tr.TILE_MIN_IMAGE_SIDE = int(tile_min_image_side)
        if tile_source_max_side is not None:
            _tr.TILE_SOURCE_MAX_SIDE = int(tile_source_max_side)
        if min_tool_short_side is not None:
            _tr.MIN_TOOL_SHORT_SIDE_PX = int(min_tool_short_side)

        # ---- 小工具白名单 ----
        wl_file = small_tools_whitelist_file or DEFAULT_SMALL_TOOLS_WHITELIST
        self.small_tools_whitelist = _tr.load_small_tools_whitelist(Path(wl_file))

        # ---- 中文 → 英文 prompt 映射 ----
        self.zh_to_en: dict[str, str] = {}
        try:
            _map = build_zh_to_en(
                Path(translation_file or DEFAULT_TRANSLATION),
                Path(tool_mapping_file or DEFAULT_TOOL_MAPPING),
            )
            self.zh_to_en = _map.get("zh_to_en", {})
            if self.zh_to_en:
                log.info("中文映射已加载: %d 条", len(self.zh_to_en))
        except Exception as e:  # pragma: no cover
            log.warning("中文映射加载失败: %s", e)

        # ---- 批处理档位 ----
        self.available_buckets = available_buckets or [1, 4, 8, 16, 24, 32, 40]

        self.verbose = verbose

        # ---- predictor（双构造模式）----
        self.predictor = predictor
        if self.predictor is None:
            self.predictor = self._build_predictor(
                base_checkpoint, bpe_path, lora_config, lora_weights, use_base_model)

        self._infer_count = 0

    # ------------------------------------------------------------
    # 自建 predictor（eval 单实例用）
    # ------------------------------------------------------------
    def _build_predictor(self, base_checkpoint, bpe_path,
                         lora_config, lora_weights, use_base_model):
        """从配置构建模型 + LoRA。eval 单实例用。"""
        if not Path(base_checkpoint).is_file():
            raise FileNotFoundError(f"模型文件不存在: {base_checkpoint}")
        if not Path(bpe_path).is_file():
            raise FileNotFoundError(f"BPE 文件不存在: {bpe_path}")

        log.info("构建基础模型: %s", base_checkpoint)
        model = build_sam3_image_model(
            checkpoint_path=str(base_checkpoint),
            bpe_path=str(bpe_path),
            device=self.device,
            load_from_HF=False,
            compile=False,
            enable_segmentation=True,
        )

        if not use_base_model:
            # LoRA 配置：优先独立 YAML 文件（v8 口径），回退 gradio_inference.yaml 的 lora 段
            if lora_config and Path(lora_config).is_file():
                with open(lora_config, encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                lc = cfg["lora"]
                _rank = lc["rank"]
                _alpha = lc["alpha"]
                _dropout = 0.0
                _target = lc["target_modules"]
                _vis = lc["apply_to_vision_encoder"]
                _text = lc["apply_to_text_encoder"]
                _geo = lc.get("apply_to_geometry_encoder", False)
                _enc = lc["apply_to_detr_encoder"]
                _dec = lc["apply_to_detr_decoder"]
                _mask = lc.get("apply_to_mask_decoder", False)
            else:
                lc = self.config.get("lora", {})
                _rank = int(lc.get("rank", 32))
                _alpha = int(lc.get("alpha", 64))
                _dropout = float(lc.get("dropout", 0.1))
                _target = lc.get("target_modules", [
                    "q_proj", "k_proj", "v_proj", "out_proj", "qkv", "proj",
                    "fc1", "fc2", "c_fc", "c_proj", "linear1", "linear2",
                ])
                _vis = bool(lc.get("apply_to_vision_encoder", True))
                _text = bool(lc.get("apply_to_text_encoder", True))
                _geo = bool(lc.get("apply_to_geometry_encoder", True))
                _enc = bool(lc.get("apply_to_detr_encoder", True))
                _dec = bool(lc.get("apply_to_detr_decoder", True))
                _mask = bool(lc.get("apply_to_mask_decoder", True))

            _lw = lora_weights or DEFAULT_LORA_WEIGHTS
            if not _lw or not Path(_lw).is_file():
                raise FileNotFoundError(f"LoRA 权重不存在: {_lw}")

            log.info("注入 LoRA (rank=%d, alpha=%d): %s", _rank, _alpha, _lw)
            lora_config_obj = LoRAConfig(
                rank=_rank, alpha=_alpha, dropout=_dropout,
                target_modules=_target,
                apply_to_vision_encoder=_vis,
                apply_to_text_encoder=_text,
                apply_to_geometry_encoder=_geo,
                apply_to_detr_encoder=_enc,
                apply_to_detr_decoder=_dec,
                apply_to_mask_decoder=_mask,
            )
            model = apply_lora_to_model(model, lora_config_obj)
            load_lora_weights(model, _lw)
            model = model.to(self.device)
        else:
            log.info("使用原始 SAM3（无 LoRA）")

        model.eval()
        predictor = Sam3Processor(model, device=self.device)
        log.info("predictor built (LoRA rank=%s)", _rank if not use_base_model else "N/A")
        return predictor

    # ------------------------------------------------------------
    # 阈值解析（V8 口径：中文映射二次查找）
    # ------------------------------------------------------------
    def resolve_threshold(self, prompt: str, global_threshold: Optional[float] = None) -> float:
        """返回 prompt 对应的类阈值（兜底 global_threshold）。"""
        key = norm_class_name(prompt)
        if key in self.class_thresholds:
            return float(self.class_thresholds[key])
        en = lookup_en(prompt, self.zh_to_en)
        if en and norm_class_name(en) in self.class_thresholds:
            return float(self.class_thresholds[norm_class_name(en)])
        return float(global_threshold if global_threshold is not None else self.global_threshold)

    def to_english_prompt(self, prompt: str) -> str:
        """中文 prompt → 英文；英文原样（strip+lower）。"""
        en = lookup_en(prompt, self.zh_to_en)
        return en if en else norm_class_name(prompt)

    # ------------------------------------------------------------
    # 显存清理（V8 口径：gc.collect）
    # ------------------------------------------------------------
    def _empty_cache(self):
        empty_device_cache(self.device)
        gc.collect()

    def _empty_cache_noarg(self) -> None:
        """供 sam3_tile_refine 回调（无参方式调用）。"""
        empty_device_cache(self.device)

    # ------------------------------------------------------------
    # 核心推理
    # ------------------------------------------------------------
    def infer_image(
        self,
        image,
        prompts: list[str],
        *,
        global_threshold: Optional[float] = None,
        internal_confidence: Optional[float] = None,
        use_mask_nms: bool = True,
        allow_maskless_boxes: bool = False,
        tile_refine: bool = True,
        map_to_english: bool = True,
    ) -> tuple[list[dict], dict, dict]:
        """核心推理管线。

        Args:
            image: PIL Image / 文件路径
            prompts: 中文/英文 prompt 列表
            global_threshold: 兜底阈值（覆盖 self.global_threshold）
            internal_confidence: 模型侧低阈值（覆盖 self.conf_threshold）
            use_mask_nms: True=掩码 NMS；False=框 NMS
            allow_maskless_boxes: True=保留无 mask 框
            tile_refine: True=滑窗补检
            map_to_english: 中文 prompt 是否转英文

        Returns:
            kept_detections: [{"prompt", "box"(xyxy像素), "mask"(bool HW), "score", "class_thr"}, ...]
            tile_stats: {"enabled", "skipped_reason"/"num_tiles", "per_prompt_hits"}
            trace: 全量诊断信息
        """
        if not prompts:
            return [], {}, {"mode": "none", "prompts": []}

        if isinstance(image, (str, Path)):
            pil = PILImage.open(image).convert("RGB")
        else:
            pil = image
        orig_w, orig_h = pil.size

        # ---- ① 缩图 ----
        resized = _limit_max_side(pil, self.max_image_side)
        rw, rh = resized.size

        # ---- ② 提示词归一化 / 中文映射去重 ----
        work_prompts: list[str] = []
        dropped_map: list[str] = []
        for p in prompts:
            ep = self.to_english_prompt(p) if map_to_english else norm_class_name(p)
            if ep and ep not in work_prompts:
                work_prompts.append(ep)
            elif not ep:
                dropped_map.append(str(p))

        global_thr = global_threshold if global_threshold is not None else self.global_threshold
        conf_thr = internal_confidence if internal_confidence is not None else self.conf_threshold
        n_prompts = len(work_prompts)

        trace = {
            "mode": "batch",
            "prompts": work_prompts,
            "resized_size": (rw, rh),
            "per_prompt": {},
            "primary_dets": 0,
            "missing_before_tile": [],
            "nms_before": 0,
            "nms_after": 0,
        }
        tile_stats: dict = {
            "enabled": tile_refine,
            "skipped_reason": None,
            "num_tiles": 0,
            "per_prompt_hits": {},
        }

        all_dets: list[dict] = []
        found_prompts: set[str] = set()
        predictor = self.predictor

        if self.verbose:
            log.info("[INFER] resize %dx%d -> %dx%d | prompts_in=%d mapped=%d dropped=%s",
                     orig_w, orig_h, rw, rh, len(prompts), n_prompts, dropped_map or 0)

        # ---- ③ 推理（批处理主路径 / 串行回退）----
        with torch.inference_mode(), inference_autocast(self.device):
            state = predictor.set_image(resized)
            predictor.set_confidence_threshold(conf_thr, state)

            buckets = self.available_buckets
            if n_prompts > 0 and buckets:
                # ---- 批处理主路径（V10 口径）----
                max_bucket = max(buckets)
                groups = []
                remaining = n_prompts
                while remaining > max_bucket:
                    groups.append(max_bucket)
                    remaining -= max_bucket
                groups.append(remaining)

                base = 0
                for gi, g_size in enumerate(groups):
                    group_prompts = work_prompts[base:base + g_size]
                    base += g_size
                    n_real = len(group_prompts)
                    bucket_n = next((b for b in buckets if b >= n_real), max_bucket)
                    pad_n = bucket_n - n_real
                    batch_prompts = group_prompts + [PAD_PROMPT] * pad_n
                    if self.verbose:
                        log.info("  [BATCH] group%d N=%d pad->%d prompts=%s",
                                 gi, n_real, bucket_n, group_prompts)

                    predictor.reset_all_prompts(state)
                    text_outputs = predictor.model.backbone.forward_text(
                        batch_prompts, device=predictor.device)
                    state["backbone_out"].update(text_outputs)
                    state["geometric_prompt"] = predictor.model._get_dummy_prompt(
                        num_prompts=bucket_n)

                    find_input = FindStage(
                        img_ids=torch.zeros(bucket_n, device=predictor.device, dtype=torch.long),
                        text_ids=torch.tensor(list(range(bucket_n)),
                                              device=predictor.device, dtype=torch.long),
                        input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                        input_points=None, input_points_mask=None,
                    )
                    outputs = predictor.model.forward_grounding(
                        backbone_out=state["backbone_out"],
                        find_input=find_input,
                        geometric_prompt=state["geometric_prompt"],
                        find_target=None,
                    )

                    out_logits = outputs["pred_logits"]   # (B,200,1)
                    out_boxes = outputs["pred_boxes"]     # (B,200,4)
                    out_masks = outputs["pred_masks"]     # (B,200,288,288)
                    presence = outputs["presence_logit_dec"].sigmoid()  # (B,1)

                    for i in range(n_real):
                        prompt = group_prompts[i]
                        class_thr = self.resolve_threshold(prompt, global_thr)
                        scores_i = (out_logits[i].sigmoid() * presence[i]).squeeze(-1)  # (200,)

                        per_trace = {
                            "raw_boxes": 200,
                            "max_score": float(scores_i.max()),
                            "gate_thr": max(class_thr, self.presence_gate_threshold),
                            "kept": 0,
                            "thr_below": 0,
                            "area_below": 0,
                        }

                        # 存在性门控
                        max_score = float(scores_i.max())
                        gate_thr = max(float(class_thr), float(self.presence_gate_threshold))
                        if self.presence_gate_enabled and max_score < gate_thr:
                            if self.verbose:
                                log.info("  ③ prompt=%r thr=%.2f raw=200 max=%.3f gate=DROP",
                                         prompt, class_thr, max_score)
                            trace["per_prompt"][prompt] = per_trace
                            continue

                        keep = scores_i > self.conf_threshold
                        if not keep.any():
                            trace["per_prompt"][prompt] = per_trace
                            continue

                        boxes_i = out_boxes[i][keep].detach().float().cpu()
                        masks_i = out_masks[i][keep].detach().float().cpu()
                        scores_arr = scores_i[keep].detach().float().cpu().numpy()

                        # cxcywh→xyxy→像素
                        boxes_xy = box_ops.box_cxcywh_to_xyxy(boxes_i)
                        scale_fct = torch.tensor([rw, rh, rw, rh], dtype=torch.float32)
                        boxes_xy = boxes_xy * scale_fct[None, :]

                        # mask 插值到 resized 尺寸
                        masks_i_fp = torch.nn.functional.interpolate(
                            masks_i.unsqueeze(1), (rh, rw),
                            mode="bilinear", align_corners=False
                        ).sigmoid().squeeze(1)
                        masks_bool = masks_i_fp > 0.5

                        thr_below = 0
                        area_below = 0
                        for j in range(len(scores_arr)):
                            score = float(scores_arr[j])
                            if score < float(class_thr):
                                thr_below += 1
                                continue
                            if not _passes_min_mask_area(
                                    masks_bool[j], rh, rw, self.min_mask_area_ratio):
                                area_below += 1
                                continue
                            all_dets.append({
                                "prompt": prompt,
                                "box": boxes_xy[j].numpy()[:4],
                                "mask": masks_bool[j].numpy(),
                                "score": score,
                                "class_thr": float(class_thr),
                            })
                            found_prompts.add(prompt)

                        per_trace["kept"] = len(all_dets)
                        per_trace["thr_below"] = thr_below
                        per_trace["area_below"] = area_below
                        trace["per_prompt"][prompt] = per_trace

                        if self.verbose:
                            log.info("  ③ prompt=%r thr=%.2f raw=%d max=%.3f gate=pass "
                                     "kept=%d (thr_below=%d area_below=%d)",
                                     prompt, class_thr, 200, max_score,
                                     per_trace["kept"], thr_below, area_below)

                    del outputs, text_outputs, out_logits, out_boxes, out_masks, presence
            else:
                # ---- 串行回退 ----
                trace["mode"] = "serial"
                for prompt in work_prompts:
                    class_thr = self.resolve_threshold(prompt, global_thr)
                    predictor.reset_all_prompts(state)
                    state = predictor.set_text_prompt(prompt, state)
                    state = predictor.set_confidence_threshold(conf_thr, state)
                    dets, per_trace = self._collect_prompt_detections(
                        state, prompt, class_thr, rw, rh)
                    trace["per_prompt"][prompt] = per_trace
                    if self.verbose:
                        gate = "DROP" if per_trace.get("gate_dropped") else "pass"
                        log.info("  ③ prompt=%r thr=%.2f raw=%d max=%.3f gate=%s kept=%d "
                                 "(thr_below=%d area_below=%d)",
                                 prompt, class_thr, per_trace.get("raw_boxes", 0),
                                 per_trace.get("max_score", 0.0), gate,
                                 per_trace.get("kept", 0),
                                 per_trace.get("thr_below", 0),
                                 per_trace.get("area_below", 0))
                    if dets:
                        all_dets.extend(dets)
                        found_prompts.add(prompt)

            del state

        trace["primary_dets"] = len(all_dets)

        # ---- ④ tile refine（滑窗补检）----
        missing = [p for p in work_prompts if p not in found_prompts]
        trace["missing_before_tile"] = list(missing)

        if tile_refine and missing and _tr.TILE_REFINE_ENABLED:
            tile_t0 = time.time()
            try:
                tile_found, tile_result = _tr.refine_missing_small_tools(
                    predictor, pil, resized, missing,
                    resolve_threshold=lambda pr, gt: self.resolve_threshold(pr, float(gt)),
                    global_threshold=global_thr,
                    empty_device_cache=self._empty_cache_noarg,
                    presence_gate_enabled=self.presence_gate_enabled,
                    presence_gate_threshold=self.presence_gate_threshold,
                    min_mask_area_ratio=self.min_mask_area_ratio,
                    passes_min_mask_area=_passes_min_mask_area,
                    whitelist=self.small_tools_whitelist,
                )
                tile_stats["enabled"] = True
                tile_stats["num_tiles"] = tile_result.get("num_tiles", 0) if isinstance(tile_result, dict) else 0
                tile_stats["elapsed_ms"] = (time.time() - tile_t0) * 1000
                if tile_found:
                    all_dets.extend(tile_found)
                    for d in tile_found:
                        found_prompts.add(d["prompt"])
                    log.info("  [TILE] rescued %d detections", len(tile_found))
            except Exception as e:
                tile_stats["skipped_reason"] = f"{type(e).__name__}: {e}"
                log.warning("  [TILE] failed: %s", e)
        elif not tile_refine:
            tile_stats["skipped_reason"] = "tile_refine=False"
        elif not _tr.TILE_REFINE_ENABLED:
            tile_stats["skipped_reason"] = "TILE_REFINE_ENABLED=False"

        # ---- ⑤ NMS ----
        trace["nms_before"] = len(all_dets)
        if all_dets:
            kept = _gi.nms_filter_multiprompt_detections(
                all_dets,
                prob_threshold=global_thr,
                nms_iou=self.nms_iou,
                max_dets=self.max_detections,
                height=rh,
                width=rw,
                nms_max_side=self.nms_mask_max_side,
                cross_class_box_iou=self.cross_class_box_iou,
                allow_maskless_boxes=allow_maskless_boxes,
                use_mask_nms=use_mask_nms,
                quiet=not self.verbose,
            )
        else:
            kept = []
        trace["nms_after"] = len(kept)

        if self.verbose:
            log.info("[INFER] ④ primary=%d missing=%d tile_enabled=%s | ⑤ nms %d -> %d",
                     trace["primary_dets"], len(missing),
                     tile_stats.get("enabled"), trace["nms_before"], trace["nms_after"])

        self._empty_cache()
        self._infer_count += 1

        return kept, tile_stats, trace

    # ------------------------------------------------------------
    # 串行回退（逐 prompt 推理 + 后处理）
    # ------------------------------------------------------------
    def _collect_prompt_detections(
        self, state, prompt: str, class_thr: float, width: int, height: int
    ) -> tuple[list[dict], dict]:
        """串行 per-prompt 推理并收集结果。返回 (dets, per_trace)。"""
        boxes = state.get("boxes", [])
        scores = state.get("scores", [])
        masks = state.get("out_binary_masks", None)
        if masks is None:
            masks = state.get("masks", None)
        if masks is None:
            masks = state.get("pred_masks", None)

        if isinstance(boxes, torch.Tensor):
            boxes = _tensor_to_numpy(boxes)
        if isinstance(scores, torch.Tensor):
            scores = _tensor_to_numpy(scores)
        boxes = np.asarray(boxes)

        if boxes.size == 0:
            return [], {
                "raw_boxes": 0, "max_score": 0.0,
                "gate_thr": max(float(class_thr), float(self.presence_gate_threshold)),
                "gate_dropped": False, "kept": 0, "thr_below": 0, "area_below": 0,
            }
        if boxes.ndim == 1:
            boxes = boxes.reshape(1, -1)
        num_boxes = len(boxes)

        masks_list = _tr._masks_to_list(masks, num_boxes)
        if scores is None or not hasattr(scores, "size") or scores.size == 0:
            scores_list = [1.0] * num_boxes
        else:
            scores_list = np.asarray(scores).flatten().tolist()
            if len(scores_list) != num_boxes:
                scores_list = [1.0] * num_boxes

        per_trace = {
            "raw_boxes": num_boxes,
            "max_score": max(scores_list) if scores_list else 0.0,
            "gate_thr": max(float(class_thr), float(self.presence_gate_threshold)),
            "gate_dropped": False,
            "kept": 0,
            "thr_below": 0,
            "area_below": 0,
        }

        # 存在性门控
        max_score = float(max(scores_list)) if scores_list else 0.0
        gate_thr = max(float(class_thr), float(self.presence_gate_threshold))
        if self.presence_gate_enabled and max_score < gate_thr:
            per_trace["gate_dropped"] = True
            return [], per_trace

        out: list[dict] = []
        thr_below = 0
        area_below = 0
        for box, mask, score in zip(boxes, masks_list, scores_list):
            score = float(score)
            if score < float(class_thr):
                thr_below += 1
                continue
            if not _passes_min_mask_area(mask, height, width, self.min_mask_area_ratio):
                area_below += 1
                continue
            box_arr = _box_to_xyxy_pixels(box, width, height)
            out.append({
                "prompt": prompt,
                "box": box_arr,
                "mask": mask,
                "score": score,
                "class_thr": float(class_thr),
            })

        per_trace["kept"] = len(out)
        per_trace["thr_below"] = thr_below
        per_trace["area_below"] = area_below
        return out, per_trace

    # ------------------------------------------------------------
    # 对外 API（原图坐标 + RLE/uint8 mask）
    # ------------------------------------------------------------
    def infer_image_api(
        self,
        image,
        prompts: list[str],
        *,
        global_threshold: Optional[float] = None,
        return_masks: bool = True,
        mask_format: str = "rle",
        use_mask_nms: bool = True,
        allow_maskless_boxes: bool = False,
        tile_refine: bool = True,
        map_to_english: bool = True,
    ) -> list[dict]:
        """对外 API 推理。

        返回原图坐标检测结果，支持 RLE / uint8 mask 编码。

        Args:
            mask_format: "rle"（COCO RLE）/"uint8"（二进制 bytes）
        Returns:
            [{class, score, box(原图像素xyxy), mask_rle|mask_uint8}, ...]
        """
        if isinstance(image, (str, Path)):
            pil = PILImage.open(image).convert("RGB")
        else:
            pil = image
        orig_w, orig_h = pil.size

        kept, _, _ = self.infer_image(
            pil, prompts,
            global_threshold=global_threshold,
            use_mask_nms=use_mask_nms,
            allow_maskless_boxes=allow_maskless_boxes,
            tile_refine=tile_refine,
            map_to_english=map_to_english,
        )

        resized = _limit_max_side(pil, self.max_image_side)
        rw, rh = resized.size
        sx = orig_w / float(max(rw, 1))
        sy = orig_h / float(max(rh, 1))

        results: list[dict] = []
        for det in kept:
            box = np.asarray(det["box"], dtype=np.float64).reshape(-1)[:4]
            box_orig = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
            item = {
                "class": det["prompt"],
                "score": round(float(det["score"]), 4),
                "box": [round(float(x), 2) for x in box_orig],
            }
            if return_masks:
                m = det.get("mask")
                if m is not None:
                    if mask_format == "rle":
                        item["mask_rle"] = _encode_mask_rle(m, (orig_h, orig_w))
                    else:
                        m_arr = m
                        if isinstance(m_arr, torch.Tensor):
                            m_arr = m_arr.detach().cpu().numpy()
                        m_arr = np.asarray(m_arr)
                        if m_arr.dtype in (np.float32, np.float64, np.float16):
                            m_arr = m_arr > 0.5
                        m_arr = m_arr.astype(bool)
                        if m_arr.ndim > 2:
                            m_arr = np.squeeze(m_arr)
                        if m_arr.ndim == 2:
                            m_img = PILImage.fromarray(m_arr.astype(np.uint8) * 255)
                            m_img = m_img.resize((orig_w, orig_h), PILImage.NEAREST)
                            m_bin = (np.array(m_img) > 0).astype(np.uint8) * 255
                            item["mask_uint8"] = {
                                "data": m_bin.tobytes(),
                                "width": orig_w,
                                "height": orig_h,
                            }
            results.append(item)
        results.sort(key=lambda d: -d["score"])
        return results

    # ------------------------------------------------------------
    # 工具：按 prompt 计数
    # ------------------------------------------------------------
    @staticmethod
    def count_by_prompt(detections: list[dict]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in detections:
            p = d.get("prompt", "")
            counts[p] = counts.get(p, 0) + 1
        return counts


# ============================================================
# 向后兼容别名（V8 模块级函数名）
# ============================================================
_limit_image_max_side = _limit_max_side
