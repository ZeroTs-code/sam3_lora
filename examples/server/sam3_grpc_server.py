#!/usr/bin/env python3
"""
SAM3 gRPC Inference Server v6.0
- Sam3Processor predictor API (set_image → set_confidence_threshold → 按 prompt 推理)
- LoRA 手动加载匹配 checkpoint
- per-class 阈值 + nms_iou 由引擎自加载（gradio_inference.yaml / class_thresholds.json）
- Detect 返回 mask (bool → uint8 0/255)
- 错误码 ErrorInfo: code/reason/detail
- 详细日志: 请求信息 + traceback
- v4.0: 批量 Prompt 推理（Chunked Batch）
  一次 forward_text(prompts) + 一次 forward_grounding(batch=N)
- v5.0: 分档 warmup + padding 批处理
  WARMUP_BUCKETS=[1,4,8,16,24]，N≤24 时 pad 到最近档位批量推理，
  N>24 时拆成多组（如 32→24+8）。warmup OOM 档位自动降级。
  NUM_INSTANCES 默认改为 1（单卡单实例）。
- v6.0: 统一推理引擎（sam3_inference_engine.py，V10 5 特性）
  trace / tile_stats / RLE mask / NMS 参数化 / 引擎复用；
  warmup 只热一个 shape（set_image 内部 transform 恒压 1008×1008）。
"""
import os, sys, time, json, threading, io, base64, traceback, queue as queue_mod
from pathlib import Path
from concurrent import futures
from typing import Optional, Dict, List

import numpy as np
from PIL import Image as PILImage

import grpc

_SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SERVER_DIR, "generated"))
from generated import sam3_pb2, sam3_pb2_grpc

# 归一化：sam3_gradio_inference / sam3_tile_refine 保留在 examples/infer/，
# npu_utils / lora_layers 保留在 examples/（本文件同级的 ../infer 与 ../）
_EXAMPLES_DIR = os.path.dirname(_SERVER_DIR)
_INFER_DIR = os.path.join(_EXAMPLES_DIR, "infer")
_SAM3_ROOT = os.path.dirname(_EXAMPLES_DIR)  # 容器 /root/sam3（相对：examples 上一级）
for _d in (_EXAMPLES_DIR, _INFER_DIR, _SAM3_ROOT):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import torch
import torch_npu
# ---- v10 后处理管线导入 ----
import sys as _sys_opt
_opt_dir = _SERVER_DIR  # 当前 server 目录（相对路径）
if _opt_dir not in _sys_opt.path:
    _sys_opt.path.insert(0, _opt_dir)
from sam3_gradio_inference import load_inference_config as _load_infer_cfg
# ---- v6.0: 统一推理引擎（V10 特性 ①②③④⑤）----
from inference_engine import Sam3InferenceEngine as CoreInferenceEngine

# ---- v6.1: 中英 prompt 归一化（业务逻辑下沉，网关纯转发）----
from prompt_normalizer import normalize_prompts, load_mappings

# ---- v6.2: 业务输出字段（class_zh 中文回填 + RLE mask 编码）----
# 与网关同源：从 prompt_normalizer 反查构建 en→zh 映射，避免网关再做业务转换
_GRPC_EN2ZH: Dict[str, str] = {}
try:
    _ZH2EN, _ALIASES, _ = load_mappings()
    for _zh, _en in _ZH2EN.items():
        _GRPC_EN2ZH.setdefault(str(_en).strip().lower(), str(_zh))
except Exception as _e:
    print(f"[sam3_grpc] en->zh 映射加载失败: {_e}", flush=True)


def _grpc_en_to_zh(en: str) -> str:
    """英文 prompt → 中文显示名（查不到回退英文原文）。"""
    return _GRPC_EN2ZH.get(str(en).strip().lower(), str(en))


def _grpc_mask_to_rle(data: bytes, width: int, height: int):
    """uint8 二值 mask bytes → COCO RLE dict（counts 解码为 str）。
    与网关原 _mask_to_rle 逻辑一致，编码失败返回 None。
    """
    if not data or width <= 0 or height <= 0:
        return None
    try:
        from pycocotools import mask as mask_utils
    except ImportError:
        return None
    try:
        arr = np.frombuffer(data, dtype=np.uint8).reshape(height, width)
        fortran = np.asfortranarray((arr > 0).astype(np.uint8))
        rle = mask_utils.encode(fortran)
        rle["counts"] = rle["counts"].decode("utf-8")
        return rle
    except Exception:
        return None

# ---- v4.0: 批量 prompt 推理导入（warmup 用）----
from sam3.model.data_misc import FindStage

# ---- 配置加载（仅模型构建用 LoRA 段；后处理参数由引擎自加载）----
# 归一(2026-09-24)：LoRA 配置与引擎/tile_refine/prompt_normalizer 同源 = examples/configs
_SERVER_ROOT = Path(__file__).resolve().parent.parent  # examples/
_V10_CFG = _load_infer_cfg(os.environ.get("SAM3_INFERENCE_CONFIG", str(_SERVER_ROOT / "configs" / "gradio_inference.yaml")))
# ---- v6.0: NMS 参数化 + 详细诊断日志 ----
# SAM3_USE_MASK_NMS=0 → 框 NMS 快路径（调参用）；SAM3_ALLOW_MASKLESS_BOXES=1 → 保留无 mask 框
USE_MASK_NMS = os.environ.get("SAM3_USE_MASK_NMS", "1").strip().lower() not in ("0", "false", "no", "off")
ALLOW_MASKLESS_BOXES = os.environ.get("SAM3_ALLOW_MASKLESS_BOXES", "0").strip().lower() not in ("0", "false", "no", "off")
# SAM3_VERBOSE_INFER=1 → 逐 prompt 打印 raw/max/gate/kept/thr_below/area_below
VERBOSE_INFER = os.environ.get("SAM3_VERBOSE_INFER", "0").strip().lower() not in ("0", "false", "no", "off")
# ---- v5.0: 分档 warmup + padding 批处理 ----
# 预热档位（显存上限约 n=32, 40 会 OOM）
WARMUP_BUCKETS = [1, 4, 8, 16, 24, 32]
# 注意：set_image 内部 transform 含 v2.Resize(size=(1008, 1008))，
# 所以不同 PIL 尺寸最终 backbone 输入恒为 1008×1008。
# 只热一个 shape 就够了，不需要跑多个尺寸。
WARMUP_SHAPES = [(1008, 1008)]

PAD_PROMPT = "object"   # padding 用的 dummy prompt


# ============================================================
# 错误码定义
# ============================================================
class ErrCode:
    OK = 0
    MODEL_NOT_READY = 2001      # 模型未加载完成
    IMAGE_DECODE = 1001          # 图片解码失败
    IMAGE_EMPTY = 1002           # 图片内容为空
    PROMPT_EMPTY = 1003          # prompt 列表为空
    PROMPT_MAPPING = 1004       # 中英映射失败
    INFERENCE_FAILED = 2002      # 模型前向推理异常
    INTERNAL = 2101              # 内部未知错误

ERR_REASONS = {
    0: "ok",
    2001: "model not ready",
    1001: "image decode failed",
    1002: "image is empty",
    1003: "no valid prompts",
    1004: "prompt mapping failed",
    2002: "inference failed",
    2101: "internal error",
}

# ============================================================
# 配置
# 所有外部配置统一从挂载目录 /root/sam3_config 读取
# (宿主 宿主挂载目录 → 容器 /root/sam3_config)
# ============================================================
CONFIG_DIR = "/root/sam3_config"

CHECKPOINT = os.environ.get("SAM3_CHECKPOINT", f"{CONFIG_DIR}/models/sam3.pt")
LORA_WEIGHTS = os.environ.get("SAM3_LORA_WEIGHTS", f"{CONFIG_DIR}/models/lora_best_weights.pt")
BPE_PATH = "/root/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"

# config.yaml 读取 (npu_device / grpc_port / http_port)
def _load_config_yaml() -> dict:
    cfg_path = os.environ.get("SAM3_CONFIG_FILE", f"{CONFIG_DIR}/config/config.yaml")
    cfg = {}
    if os.path.exists(cfg_path):
        try:
            import yaml
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f) or {}
        except Exception as e:
            log(f"[WARN] Failed to load config.yaml: {e}")
    return cfg

_CFG = _load_config_yaml()

# NPU 设备: 物理卡由 ASCEND_RT_VISIBLE_DEVICES 映射 (启动脚本设置),
# 代码内设备号始终用 0; 若未设映射则用 config.yaml 的 npu_device
if os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
    DEVICE_ID = 0
else:
    DEVICE_ID = int(os.environ.get("SAM3_DEVICE_ID", str(_CFG.get("npu_device", 0))))
GRPC_PORT = os.environ.get("SAM3_GRPC_PORT", str(_CFG.get("grpc_port", "50051")))
# ---- 多实例配置 ----
NUM_INSTANCES = int(os.environ.get("SAM3_NUM_INSTANCES", "1"))  # 默认1(单卡单实例), 环境变量控制
# gRPC 线程池大一些：允许很多请求进来入队,
# 实际推理并行度由 NUM_INSTANCES 个 worker 线程控制
MAX_WORKERS = max(32, NUM_INSTANCES * 4)

torch.npu.set_device(DEVICE_ID)
device = torch.device(f"npu:{DEVICE_ID}")

# ============================================================
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ============================================================
# 推理引擎
# ============================================================
class SAM3InferenceEngine:
    def __init__(self):
        self.predictors = []           # 多实例 predictor 列表
        self.num_instances = NUM_INSTANCES
        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        self._tls = threading.local()  # 线程本地: worker→predictor 1:1 映射
        self.loaded = False
        self.start_time = time.time()
        self.lock = threading.Lock()
        self.total_requests = 0
        self.error_requests = 0
        # ---- 请求队列 + worker 线程（一次最多 num_instances 个推理并行）----
        self.req_queue = queue_mod.Queue()
        self._workers = []
        self._stop_workers = False

    def _load_predictors(self):
        """加载共享模型 + N 个 predictor（共享权重，独立状态）。"""
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        from lora_layers import LoRAConfig, apply_lora_to_model, load_lora_weights

        log("  [1/3] Building model (shared)...")
        model = build_sam3_image_model(
            checkpoint_path=CHECKPOINT,
            bpe_path=BPE_PATH,
            device=device.type,
            load_from_HF=False,
            compile=False,
            enable_segmentation=True,
        )

        log("  [2/3] Applying LoRA...")
        # ---- V10 对齐：LoRA 参数从 YAML 读取（gradio_inference.yaml lora: 段）----
        _lora_cfg = _V10_CFG.get("lora", {})
        lora_config = LoRAConfig(
            rank=int(_lora_cfg.get("rank", 32)),
            alpha=int(_lora_cfg.get("alpha", 64)),
            dropout=float(_lora_cfg.get("dropout", 0.1)),
            target_modules=_lora_cfg.get("target_modules", [
                "q_proj", "k_proj", "v_proj", "out_proj", "qkv", "proj",
                "fc1", "fc2", "c_fc", "c_proj", "linear1", "linear2",
            ]),
            apply_to_vision_encoder=bool(_lora_cfg.get("apply_to_vision_encoder", True)),
            apply_to_text_encoder=bool(_lora_cfg.get("apply_to_text_encoder", True)),
            apply_to_geometry_encoder=bool(_lora_cfg.get("apply_to_geometry_encoder", True)),
            apply_to_detr_encoder=bool(_lora_cfg.get("apply_to_detr_encoder", True)),
            apply_to_detr_decoder=bool(_lora_cfg.get("apply_to_detr_decoder", True)),
            apply_to_mask_decoder=bool(_lora_cfg.get("apply_to_mask_decoder", True)),
        )
        model = apply_lora_to_model(model, lora_config)
        load_lora_weights(model, LORA_WEIGHTS)
        model = model.to(device)
        model.eval()

        log(f"  [3/3] Creating {self.num_instances} predictors (shared model)...")
        for i in range(self.num_instances):
            predictor = Sam3Processor(model, device=device.type)
            self.predictors.append(predictor)
            log(f"    predictor[{i}] ready")

        # 兼容旧代码（warmup 等用 self.predictor）
        self.predictor = self.predictors[0]

    def _init_core_engines(self):
        """warmup 后创建 core engines（引擎自加载后处理配置）。"""
        self.core_engines = []
        # 归一(2026-09-24)：引擎配置统一走引擎默认 = examples/configs（与挂载目录
        # infer_config 内容一致，已同步）；不显式传参，避免双份配置漂移。
        for i, predictor in enumerate(self.predictors):
            core = CoreInferenceEngine(
                predictor=predictor,
                available_buckets=getattr(self, "available_buckets", None),
                verbose=VERBOSE_INFER,
            )
            self.core_engines.append(core)
            log(f"    core_engine[{i}] ready" + (" (verbose)" if VERBOSE_INFER else ""))

        # ---- 完整推理链路 warmup (Phase 5) ----
        # 手工 predictor API 模拟覆盖不到引擎后处理 (mask interpolate / einsum /
        # 解码循环 / NMS)，首次真实请求仍承担 ~5s 编译。这里直接用核心引擎跑
        # 完整 infer_image，把主检测→后处理→mask→NMS 全链路编译成本挪到启动期。
        # tile_refine=False: tile 路径已由 Phase 3 (640x640) 覆盖，warmup 不再跑滑窗。
        warmup_prompts = ["钢直尺", "活口扳手"]
        for wi, (w, h, label) in enumerate(
                [(1008, 1008, "1008x1008")]):
            try:
                dummy = PILImage.new("RGB", (w, h), (128, 128, 128))
                for i, core in enumerate(self.core_engines):
                    _kept, _ts, _tr_ = core.infer_image(
                        dummy, warmup_prompts,
                        global_threshold=0.5,
                        internal_confidence=0.5,
                        use_mask_nms=True,
                        allow_maskless_boxes=False,
                        tile_refine=False,
                        map_to_english=True,
                    )
                    del _kept, _ts, _tr_
                    torch.npu.synchronize()
                log(f"  Warmup full-infer {label} ({w}x{h}) OK")
            except Exception as e:
                log(f"  [WARN] Warmup full-infer {label} failed: {e}")


    def load(self):
        log("=" * 60)
        log("SAM3 gRPC Inference Server v6.0 (统一推理引擎)")
        log(f"  checkpoint: {CHECKPOINT}")
        log(f"  lora: {LORA_WEIGHTS}")
        log(f"  use_mask_nms: {USE_MASK_NMS}  allow_maskless: {ALLOW_MASKLESS_BOXES}")
        log(f"  verbose_infer: {VERBOSE_INFER}")
        log("=" * 60)
        self._load_predictors()
        self.loaded = True
        self._warmup()
        self._init_core_engines()
        log(f"SAM3 Engine ready on NPU ({self.num_instances} instances)")

    def _warmup(self):
        log("Warming up...")
        # Phase 1: 单 prompt 基本路径（每个 predictor 至少一次 set_image + grounding）
        for i, predictor in enumerate(self.predictors):
            dummy = PILImage.new("RGB", WARMUP_SHAPES[0], (128, 128, 128))
            state = predictor.set_image(dummy)
            predictor.set_confidence_threshold(0.99, state)
            predictor.reset_all_prompts(state)
            state = predictor.set_text_prompt("object", state)
            _ = state.get("boxes", [])
            log(f"  Warmup predictor[{i}] single-prompt OK")

        # Phase 2: 分档批量 warmup（编译各档位算子，避免运行期冷启动）
        # 档位 OOM 时移除该档（service 可降级运行）；档位 1 失败直接退出
        # 注意：set_image 内部 transform 会统一 resize 到 1008×1008，
        # 所以不同 PIL 尺寸的 backbone 计算图相同，热完一个 shape 就够。
        self.available_buckets = list(WARMUP_BUCKETS)
        for i, predictor in enumerate(self.predictors):
            dummy = PILImage.new("RGB", WARMUP_SHAPES[0], (128, 128, 128))
            state = predictor.set_image(dummy)
            predictor.set_confidence_threshold(0.5, state)
            predictor.reset_all_prompts(state)
            for n in WARMUP_BUCKETS:
                try:
                    text_out = predictor.model.backbone.forward_text(
                        ["object"] * n, device=predictor.device)
                    state["backbone_out"].update(text_out)
                    gp = predictor.model._get_dummy_prompt(num_prompts=n)
                    fs = FindStage(
                        img_ids=torch.zeros(n, device=predictor.device, dtype=torch.long),
                        text_ids=list(range(n)),
                        input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                        input_points=None, input_points_mask=None,
                    )
                    _out = predictor.model.forward_grounding(
                        backbone_out=state["backbone_out"],
                        find_input=fs, geometric_prompt=gp, find_target=None)
                    del _out, text_out, gp, fs
                    torch.npu.synchronize()
                    log(f"  Warmup predictor[{i}] bucket n={n} OK")
                except Exception as e:
                    log(f"  [WARN] Warmup predictor[{i}] bucket n={n} failed: {e}")
                    if n in self.available_buckets:
                        self.available_buckets.remove(n)
                    if n == 1:
                        raise RuntimeError(
                            f"Warmup failed at minimum bucket n=1: {e}. "
                            f"Model cannot run on this device.") from e
        log(f"  Available buckets after warmup: {self.available_buckets}")

        # Phase 3: tile_refine warmup（预编译 640x640 tile 推理路径，避免首次调用冷启动）
        try:
            import sam3_tile_refine as _tr
            if _tr.TILE_REFINE_ENABLED:
                dummy_tile = PILImage.new("RGB", (640, 640), (128, 128, 128))
                for i, predictor in enumerate(self.predictors):
                    state = predictor.set_image(dummy_tile)
                    predictor.set_confidence_threshold(0.99, state)
                    predictor.reset_all_prompts(state)
                    state = predictor.set_text_prompt("object", state)
                    _ = state.get("boxes", [])
                    del state
                    torch.npu.synchronize()
                log("  Warmup tile_refine (640x640) OK")
        except Exception as e:
            log(f"  [WARN] Warmup tile_refine failed: {e} (tile refine will cold-start on first call)")



    def _get_predictor(self):
        """1:1 映射: 每个 worker 线程固定一个 predictor。
        线程第一次调用时分配, 之后同一线程永远用同一个实例。
        (队列模式下由 start_workers 直接固定分配, 此函数保留兼容)
        """
        _tls = self._tls
        if not hasattr(_tls, "predictor_idx"):
            with self._rr_lock:
                _tls.predictor_idx = self._rr_idx
                self._rr_idx = (self._rr_idx + 1) % self.num_instances
            log(f"  [thread {threading.get_ident()}] → predictor[{_tls.predictor_idx}]")
        return self.predictors[_tls.predictor_idx], _tls.predictor_idx

    # ------------------------------------------------------------
    # 队列模式: 请求收进队列, N 个 worker 各自取一个, 推理完回响应再取下个
    # ------------------------------------------------------------
    def start_workers(self):
        """启动 num_instances 个推理 worker，每个 worker 独占一个 predictor。
        队列里同时最多 num_instances 个请求在跑，其余排队等待。
        """
        for i in range(self.num_instances):
            t = threading.Thread(
                target=self._worker_loop, args=(i,),
                name=f"infer-worker-{i}", daemon=True,
            )
            t.start()
            self._workers.append(t)
            log(f"  worker[{i}] started → predictor[{i}] (dedicated)")

    def _worker_loop(self, worker_idx: int):
        """worker 主循环: 取请求 → 用自己独占的 predictor 推理 → 回响应。"""
        # 多 worker 线程各自固定设备上下文，避免跨线程 NPU 设备状态串扰
        torch.npu.set_device(DEVICE_ID)
        predictor = self.predictors[worker_idx]
        while not self._stop_workers:
            item = self.req_queue.get()
            if item is None:
                break
            req_id, image, prompts, resp_q = item
            log(f"  [W{worker_idx}] take R{req_id}")
            try:
                dets, w, h, ms = self.infer(image, prompts, predictor=predictor)
                resp_q.put(("ok", dets, w, h, ms))
            except Exception as e:
                log(f"  [W{worker_idx}] R{req_id} error: {type(e).__name__}: {e}")
                resp_q.put(("error", e))
            finally:
                self.req_queue.task_done()

    def submit(self, req_id: int, image: bytes, prompts: list):
        """入队并阻塞等待该请求的推理结果。
        返回 (detections, orig_w, orig_h, infer_ms)；异常时抛出。
        """
        resp_q = queue_mod.Queue(1)
        self.req_queue.put((req_id, image, prompts, resp_q))
        resp = resp_q.get()
        if resp[0] == "error":
            raise resp[1]
        return resp[1], resp[2], resp[3], resp[4]

    def infer(self, image_bytes: bytes, prompts: list, predictor=None):
        """检测（委托 core engine）。返回 (detections_list, orig_w, orig_h, infer_ms)
        predictor=None 时按线程 1:1 自动分配。
        """
        if not self.loaded:
            raise RuntimeError("model not ready")

        if predictor is None:
            predictor, pred_idx = self._get_predictor()
        else:
            pred_idx = self.predictors.index(predictor) if predictor in self.predictors else 0
        core = self.core_engines[pred_idx]

        try:
            pil_image = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            raise ValueError(f"image decode failed: {e}") from e
        if pil_image.size[0] == 0 or pil_image.size[1] == 0:
            raise ValueError("image is empty: zero dimensions")

        orig_w, orig_h = pil_image.size

        # ---- 中英 prompt 归一化（业务逻辑：中文→英文；无法映射则报错）----
        en_prompts, map_errors = normalize_prompts(prompts)
        if map_errors:
            detail = "; ".join(f"'{e['input']}': {e['error']}" for e in map_errors)
            raise ValueError(f"prompt mapping failed: {detail}")
        if not en_prompts:
            raise ValueError("no valid prompts after normalization")
        prompts = en_prompts

        t0 = time.time()

        # ---- 委托 core engine 推理 ----
        kept, tile_stats, trace = core.infer_image(
            pil_image, prompts,
            use_mask_nms=USE_MASK_NMS,
            allow_maskless_boxes=ALLOW_MASKLESS_BOXES,
            tile_refine=True,
        )

        # ---- 转 gRPC 输出（原图坐标 + uint8 mask bytes）----
        # 缩图尺寸用于坐标映射（从引擎 trace 获取，避免重复计算）
        rw, rh = trace.get("resized_size", (orig_w, orig_h))
        sx = float(orig_w) / float(max(rw, 1))
        sy = float(orig_h) / float(max(rh, 1))

        detections = []
        for d in kept:
            box = d["box"]
            x1 = float(box[0]) * sx
            y1 = float(box[1]) * sy
            x2 = float(box[2]) * sx
            y2 = float(box[3]) * sy

            mask_data = None
            mask_w, mask_h = 0, 0
            mask_rle = None
            m = d.get("mask")
            if m is not None:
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
                    mask_h, mask_w = m_bin.shape
                    mask_data = m_bin.tobytes()
                    mask_rle = _grpc_mask_to_rle(mask_data, mask_w, mask_h)

            detections.append({
                "prompt": d["prompt"],
                "label": 0,
                "score": float(d["score"]),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "mask_data": mask_data,
                "mask_w": mask_w,
                "mask_h": mask_h,
                "class_zh": _grpc_en_to_zh(d["prompt"]),
                "mask_rle": mask_rle,
            })

        infer_time = time.time() - t0

        # ---- 日志：tile_stats + verbose trace ----
        primary = trace.get("primary_dets", 0)
        if tile_stats.get("enabled"):
            rescued = len(kept) - primary
            log(f"  [TILE] rescued={max(0, rescued)} "
                f"missing={len(trace.get('missing_before_tile', []))} "
                f"tiles={tile_stats.get('num_tiles', 0)}")
        if VERBOSE_INFER:
            kept_prompts = sorted({str(d["prompt"]) for d in detections})
            log(f"  [TRACE] primary={primary} kept={len(kept)} "
                f"prompts={kept_prompts} "
                f"nms={trace.get('nms_before', 0)}->{trace.get('nms_after', 0)}")

        return detections, orig_w, orig_h, infer_time * 1000
    def _make_error(self, code: int, detail: str = "",
                    exc: Optional[BaseException] = None) -> sam3_pb2.ErrorInfo:
        """构造 ErrorInfo proto message。"""
        reason = ERR_REASONS.get(code, "unknown error")
        # detail 优先取传入的，取摘要 traceback
        if not detail and exc is not None:
            detail = f"{type(exc).__name__}: {exc}"
        return sam3_pb2.ErrorInfo(code=code, reason=reason, detail=detail)

    def _build_resp(self, code: int, detections: list = None,
                    w: int = 0, h: int = 0, ms: float = 0,
                    detail: str = "", exc: Optional[BaseException] = None
                    ) -> sam3_pb2.DetectResponse:
        """统一构造 DetectResponse（含错误码）。
        注意：detections 参数仅用于记录数量，实际 Detection 由调用方手动 add。
        """
        err = self._make_error(code, detail, exc)
        return sam3_pb2.DetectResponse(
            status="ok" if code == 0 else "error",
            message=err.reason if code != 0 else "",
            error=err,
            detections=[],
            image_width=w, image_height=h, infer_ms=ms,
        )


# ============================================================
class SAM3Servicer(sam3_pb2_grpc.SAM3ServiceServicer):
    def __init__(self, engine: SAM3InferenceEngine):
        self.engine = engine

    def Detect(self, request, context):
        self.engine.total_requests += 1
        req_id = self.engine.total_requests
        t_req = time.time()

        # ---- 请求日志 ----
        img_len = len(request.image) if request.image else 0
        prompt_list = list(request.prompts)
        log(f"[R{req_id}] Detect: image={img_len}B prompts={prompt_list}")

        # ---- 前置校验 ----
        if not self.engine.loaded:
            self.engine.error_requests += 1
            log(f"[R{req_id}] ERR: model not ready")
            resp = self.engine._build_resp(ErrCode.MODEL_NOT_READY)
            resp.error.detail = "model not loaded yet, engine.load() may still be running"
            return resp

        if not request.image or len(request.image) == 0:
            self.engine.error_requests += 1
            log(f"[R{req_id}] ERR: empty image")
            return self.engine._build_resp(ErrCode.IMAGE_EMPTY, detail="request image is empty")

        if not prompt_list:
            self.engine.error_requests += 1
            log(f"[R{req_id}] ERR: empty prompts")
            return self.engine._build_resp(ErrCode.PROMPT_EMPTY, detail="request prompts list is empty")

        # ---- 推理（入队, 由 worker 线程执行, 一次最多 num_instances 个并行）----
        try:
            dets, w, h, ms = self.engine.submit(req_id, request.image, prompt_list)
        except ValueError as e:
            self.engine.error_requests += 1
            err_str = str(e)
            log(f"[R{req_id}] ERR: {err_str}")
            if "image decode" in err_str:
                code = ErrCode.IMAGE_DECODE
            elif "image is empty" in err_str:
                code = ErrCode.IMAGE_EMPTY
            elif "prompt mapping" in err_str or "no valid prompts" in err_str:
                code = ErrCode.PROMPT_MAPPING
            else:
                code = ErrCode.INTERNAL
            return self.engine._build_resp(code, detail=err_str)

        except RuntimeError as e:
            self.engine.error_requests += 1
            tb = traceback.format_exc()
            log(f"[R{req_id}] ERR(Runtime): {e}")
            for line in tb.split("\n")[-8:]:  # 记录最后 8 行（含关键 traceback）
                if line.strip():
                    log(f"  | {line.strip()}")
            return self.engine._build_resp(ErrCode.INFERENCE_FAILED,
                                            detail=f"{type(e).__name__}: {e}", exc=e)

        except Exception as e:
            self.engine.error_requests += 1
            tb = traceback.format_exc()
            log(f"[R{req_id}] ERR(Unknown): {e}")
            for line in tb.split("\n")[-8:]:
                if line.strip():
                    log(f"  | {line.strip()}")
            return self.engine._build_resp(ErrCode.INTERNAL,
                                            detail=f"{type(e).__name__}: {e}", exc=e)

        # ---- 成功 ----
        log(f"[R{req_id}] OK: n={len(dets)} {w}x{h} {ms:.0f}ms")
        resp = self.engine._build_resp(ErrCode.OK, dets, w, h, ms)
        for d in dets:
            det = resp.detections.add(
                prompt=d["prompt"], label=d["label"],
                score=d["score"],
                x1=d["x1"], y1=d["y1"], x2=d["x2"], y2=d["y2"],
            )
            if d.get("mask_data") is not None:
                det.mask_data = d["mask_data"]
                det.mask_width = d["mask_w"]
                det.mask_height = d["mask_h"]
            # ---- v6.2: 业务输出字段（中文回填 + RLE mask）----
            if d.get("class_zh"):
                det.class_zh = d["class_zh"]
            rle = d.get("mask_rle")
            if rle is not None and rle.get("counts"):
                det.mask_rle = str(rle["counts"])
                det.mask_rle_h = int(rle.get("size", [0, 0])[0] or 0)
                det.mask_rle_w = int(rle.get("size", [0, 0])[1] or 0)
        return resp

    def Segment(self, request, context):
        return sam3_pb2.SegmentResponse(
            status="error",
            message="Segment not yet implemented",
            error=sam3_pb2.ErrorInfo(code=2101, reason="not implemented", detail=""),
        )

    def Health(self, request, context):
        return sam3_pb2.HealthResponse(
            status="ok" if self.engine.loaded else "loading",
            model=CHECKPOINT,
            lora=LORA_WEIGHTS,
            device_id=DEVICE_ID,
            uptime_s=int(time.time() - self.engine.start_time),
            total_requests=self.engine.total_requests,
            error_requests=self.engine.error_requests,
        )


def serve():
    engine = SAM3InferenceEngine()
    engine.load()
    engine.start_workers()

    log(f"INSTANCES: {engine.num_instances}")

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=MAX_WORKERS),
        maximum_concurrent_rpcs=None,  # 不限制并发 RPC 数（由内部 worker 队列控制推理并行度）
        options=[
            ("grpc.max_send_message_length", -1),
            ("grpc.max_receive_message_length", -1),
        ],
    )
    sam3_pb2_grpc.add_SAM3ServiceServicer_to_server(
        SAM3Servicer(engine), server
    )
    server.add_insecure_port(f"0.0.0.0:{GRPC_PORT}")
    server.start()
    log(f"gRPC server listening on 0.0.0.0:{GRPC_PORT}")
    server.wait_for_termination()


if __name__ == "__main__":
    serve()