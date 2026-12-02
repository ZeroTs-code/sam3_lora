
#!/usr/bin/env python3
"""
SAM3 LoRA Training Script — NPU (Ascend) 版本
================================================
本文件是 GPU 版 train_sam3_lora_native.py 的**逐行移植**，训练配置与操作逻辑
与 GPU 保持一致（负采样口径、_LOSS_MATCHER 配比、forbid_loss、优化器/调度器、
best 模型选择、早停等全部同源）。

与 GPU 版**仅有两处** NPU 特有差异：
  1. mixed_precision 固定 fp32：NPU 上 CANN 的 bf16 算子会溢出成 NaN，
     因此 autocast 分支只在 device.type == "cuda" 时生效，NPU 自动走 FP32。
  2. 分 trunk 防 OOM：单图 query 总数超过 training.max_queries_per_trunk 时，
     把该图的 query 列表切成多个 trunk（每个 trunk 一个虚拟 datapoint）。
     图像与标注仍完整加载，负采样口径与 GPU 完全一致（同一种子、同一候选池），
     只是"整图一次喂入"变成"分批喂入"。16 类数据下不会触发拆分。

其余为设备/路径适配（不改变训练语义）：
  - 环境变量 LD_LIBRARY_PATH / ASCEND_OPP_BUILT_IN / ASCEND_RT_VISIBLE_DEVICES
  - import torch_npu + transfer_to_npu；DDP 后端 hccl；torch.npu.empty_cache()
  - 路径：sam3 包 /root/sam3，权重 /root/sam3_config/models/sam3.pt，数据 /workspace/data/...

用法（工作目录 = 仓库根 /root/sam3）:
  流水线并行 PP（本目录主打用法，单进程多卡）:
    python3.11 examples/training_pp/train_sam3_lora_npu.py \
      --config examples/configs/full_lora_npu_pp.yaml
    # 物理卡取 YAML pipeline.physical_devices（默认 [2,3]），脚本在 import torch_npu
    # 之前自动写 ASCEND_RT_VISIBLE_DEVICES；临时覆盖用 --pipeline-devices 2,3。
    # PP 与 torchrun/DDP 互斥：WORLD_SIZE>1 时直接报错退出。

  单卡 NPU（不用 PP，把 pipeline.enabled 设为 false 即可）:
    python3.11 examples/training_pp/train_sam3_lora_npu.py \
      --config examples/configs/full_lora_npu.yaml --device 2

  多卡 NPU（方式一：--device 多值，脚本内部自动转 torchrun 子进程）:
    python3.11 examples/training_pp/train_sam3_lora_npu.py \
      --config examples/configs/full_lora_npu.yaml --device 0 1 2 3

  多卡 NPU（方式二：直接 torchrun，ASCEND_RT_VISIBLE_DEVICES 必须给全所有卡）:
    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
      examples/training_pp/train_sam3_lora_npu.py \
      --config examples/configs/full_lora_npu.yaml

  多卡一致性（training.ddp_keep_effective_batch，默认 true）:
    grad_accum 自动 ÷ world_size（2卡 8→4、4卡 8→2），有效 batch / optimizer step 数 /
    warmup+cosine 调度轴与单卡完全一致，仅数据并行加速；各 rank 以 seed+rank 播种，
    DistributedSampler(seed=training.seed, drop_last=True) 无重复样本、各 rank batch 数对称。

  从已有 LoRA 权重继续训练:
    python3.11 examples/training_pp/train_sam3_lora_npu.py \
      --config examples/configs/full_lora_npu_pp.yaml \
      --resume-lora /workspace/data/train_logs/lora_out_pp_example/best_lora_weights.pt \
      --data-dir /workspace/data/custom_dataset/dataset_continue
"""

# ============================================================================
# NPU 环境设置（必须在 import torch 之前）
# ============================================================================
import os
import sys

os.environ["LD_LIBRARY_PATH"] = (
    "/usr/local/python3.11.13/lib:"
    "/usr/local/Ascend/ascend-toolkit/latest/hccl/lib64:"
    "/usr/local/Ascend/driver/lib64/driver:"
    + os.environ.get("LD_LIBRARY_PATH", "")
)
os.environ["PATH"] = "/usr/local/python3.11.13/bin:" + os.environ.get("PATH", "")
os.environ["ASCEND_OPP_BUILT_IN"] = (
    "/usr/local/Ascend/ascend-toolkit/latest/opp/built-in"
)
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

# 提前解析 --device，在 import torch_npu 之前设置 ASCEND_RT_VISIBLE_DEVICES
_is_torchrun = any(
    k in os.environ for k in ("LOCAL_RANK", "WORLD_SIZE", "GROUP_RANK")
)


def _argv_value(argv, flag):
    """取 `--flag value` / `--flag=value` 的值（未出现则 None）。"""
    for _i, _a in enumerate(argv):
        if _a == flag and _i + 1 < len(argv):
            return argv[_i + 1]
        if _a.startswith(flag + "="):
            return _a.split("=", 1)[1]
    return None


def _pp_visible_devices(argv):
    """流水线并行(PP)需要同时可见的物理卡号（逗号分隔）；未启用 PP 返回 None。

    PP 是**单进程多卡**：SAM3Pipeline 会把子模块 .to('npu:X')，X 必须都在
    ASCEND_RT_VISIBLE_DEVICES 里，否则越界。该环境变量只在 import torch_npu
    之前设置才生效，所以这里在文件头就解析 CLI / YAML。
    优先级：--pipeline-devices > YAML pipeline.{enabled,devices}。
    """
    raw = _argv_value(argv, "--pipeline-devices")
    if raw is None:
        cfg_path = _argv_value(argv, "--config")
        if cfg_path and os.path.isfile(cfg_path):
            try:
                import yaml as _yaml
                with open(cfg_path, "r") as _f:
                    _pc = ((_yaml.safe_load(_f) or {}).get("pipeline") or {})
                if _pc.get("enabled") and _pc.get("devices"):
                    # physical_devices 优先（物理卡号 → ASCEND_RT_VISIBLE_DEVICES）；
                    # 回退 devices（逻辑索引，仅当从卡 0 起连续时与物理卡号一致）
                    _pd = _pc.get("physical_devices") or _pc["devices"]
                    raw = ",".join(str(d).split(":")[-1] for d in _pd)
            except Exception:
                raw = None
    if not raw:
        return None
    ids = [x.strip() for x in str(raw).split(",") if x.strip() != ""]
    return ",".join(ids) if ids else None


if not _is_torchrun:
    _pp_vis = _pp_visible_devices(sys.argv)
    if _pp_vis:
        # PP：可见卡 = 全部 stage 卡（逻辑卡号 == 物理卡号）
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = _pp_vis
        print(f"[Pipeline] ASCEND_RT_VISIBLE_DEVICES={_pp_vis}（流水线并行，单进程多卡）")
    else:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = _argv_value(sys.argv, "--device") or "2"

# ============================================================================
# 标准库导入
# ============================================================================
import argparse
import yaml
import json
import gc
import math
import random
import contextlib
import time
from pathlib import Path
import numpy as np
from PIL import Image as PILImage

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.optim import AdamW
from tqdm import tqdm

# NPU 适配：导入 torch_npu 并启用 transfer_to_npu
import torch_npu  # noqa: F401
from torch_npu.contrib import transfer_to_npu  # noqa: F401

# Distributed training imports
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# ============================================================================
# sys.path bootstrap：sam3 包 + lora_layers/neg_query_sampling/forbid_loss
# ============================================================================
_SCRIPT_DIR = Path(__file__).resolve().parent       # examples/training_pp
_EXAMPLES_DIR = _SCRIPT_DIR.parent                  # examples（共用 lora_layers）
_PROJECT_ROOT = _EXAMPLES_DIR.parent                # 包根
_CONFIGS_DIR = _EXAMPLES_DIR / "configs"
_SAM3_PKG = os.environ.get("SAM3_PKG_PATH", "").strip()

if _SAM3_PKG and Path(_SAM3_PKG).is_dir():
    sys.path.insert(0, _SAM3_PKG)
elif Path("/root/sam3").is_dir():
    sys.path.insert(0, "/root/sam3")
elif (_PROJECT_ROOT.parent / "server_code" / "sam3").is_dir():
    sys.path.insert(0, str(_PROJECT_ROOT.parent / "server_code" / "sam3"))

# lora_layers.py 在 examples/ 目录下（推理/训练共用）
sys.path.insert(0, str(_EXAMPLES_DIR))
# neg_query_sampling.py / forbid_loss.py 与本脚本同目录
sys.path.insert(0, str(_SCRIPT_DIR))

# SAM3 Imports
from sam3.model_builder import build_sam3_image_model
from sam3.model.model_misc import SAM3Output
from sam3.train.loss.loss_fns import IABCEMdetr, Boxes, Masks, CORE_LOSS_KEY
from sam3.train.loss.sam3_loss import Sam3LossWrapper
from sam3.train.matcher import BinaryHungarianMatcherV2, BinaryOneToManyMatcher
from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import Datapoint, Image, Object, FindQueryLoaded, InferenceMetadata
from sam3.model.box_ops import box_xywh_to_xyxy
from lora_layers import (
    LoRAConfig,
    apply_lora_to_model,
    load_lora_weights,
    save_lora_weights,
    count_parameters,
)

# 流水线并行（PP）：单进程多卡，把 SAM3 子模块按 stage 分到不同 NPU。
# 同目录 sam3_pipeline.py（_SCRIPT_DIR 已在 sys.path 首位），import 失败不影响普通训练。
try:
    from sam3_pipeline import SAM3Pipeline
    _SAM3_PIPELINE_AVAILABLE = True
except ImportError as _pp_import_err:  # pragma: no cover
    SAM3Pipeline = None
    _SAM3_PIPELINE_AVAILABLE = False
    _pp_import_err_msg = str(_pp_import_err)
else:
    _pp_import_err_msg = ""

from torchvision.transforms import v2
import pycocotools.mask as mask_utils  # Required for RLE mask decoding in COCO dataset
from sam3.train.masks_ops import rle_encode  # For encoding masks to RLE format

# Note: Evaluation modules (mAP, cgF1, NMS) are in validate_sam3_lora.py
# Training only computes validation loss, following SAM3's approach

# ============================================================================
# NPU 侧路径常量（替代 GPU 的 autodl 路径）
# ============================================================================
WORK_ROOT = Path("/root/sam3")
BPE_PATH = WORK_ROOT / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
BASE_CHECKPOINT = "/root/sam3_config/models/sam3.pt"   # 容器内 models 只读挂载点


def _resolve_sam3_checkpoint_path(config: dict) -> str:
    """Base SAM3 .pt path: config model.checkpoint_path > env SAM3_CHECKPOINT_PATH > ./sam3.pt > NPU default."""
    model_cfg = config.get("model") or {}
    p = model_cfg.get("checkpoint_path")
    if p:
        return os.path.expanduser(str(p))
    env_p = os.environ.get("SAM3_CHECKPOINT_PATH")
    if env_p:
        return env_p
    local = _SCRIPT_DIR / "sam3.pt"
    if local.is_file():
        return str(local)
    return BASE_CHECKPOINT


# ============================================================================
# Distributed Training Utilities
# ============================================================================

def setup_distributed():
    """Initialize distributed training environment."""
    if not dist.is_initialized():
        # NPU 使用 hccl 通信后端（GPU 为 nccl）
        dist.init_process_group(backend="hccl")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(local_rank)

    # 一致性校验：torchrun 直接启动时 --device 仍是默认 [1 个值]，
    # ASCEND_RT_VISIBLE_DEVICES 必须由启动命令给全（如 0,1,2,3），
    # 否则 local_rank 会越界或所有 rank 挤到同一张卡上。
    ws = dist.get_world_size()
    _vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    _n_vis = len([x for x in _vis.split(",") if x.strip() != ""]) if _vis else 0
    if _n_vis and _n_vis != ws:
        print(
            f"[WARN][rank{dist.get_rank()}] ASCEND_RT_VISIBLE_DEVICES={_vis!r} "
            f"({_n_vis} 张) 与 world_size={ws} 不一致，请检查启动命令。"
        )
    if local_rank >= ws:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} >= world_size={ws}: "
            f"可见设备数与进程数不匹配（ASCEND_RT_VISIBLE_DEVICES={_vis!r}）"
        )
    return local_rank


def _empty_cache(device):
    """按设备类型释放缓存（GPU: torch.cuda.empty_cache / NPU: torch.npu.empty_cache）。"""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "npu":
        torch.npu.empty_cache()


def _mem_snapshot(device, tag, step=-1):
    """打印显存使用快照（移植自 v8，用于对比内存泄漏/尖峰）。仅主进程输出。

    显式按 device 取数并在日志里标出卡号：流水线并行(PP)下 self.device 是末 stage
    的卡，而"当前设备"仍是 npu:0，不传 device 会把 stage0 的显存当成 loss 卡的。
    取数失败（旧版 torch_npu 不接受 device 参数）时回退到无参调用。
    """
    if not is_main_process():
        return

    def _q(fn):
        try:
            return fn(device) / 1024 / 1024
        except Exception:
            return fn() / 1024 / 1024

    try:
        if device.type == "npu":
            try:
                torch.npu.synchronize(device)
            except Exception:
                torch.npu.synchronize()
            _api = torch.npu
        else:
            torch.cuda.synchronize()
            _api = torch.cuda
        allocated = _q(_api.memory_allocated)
        reserved = _q(_api.memory_reserved)
        max_alloc = _q(_api.max_memory_allocated)
        max_reserved = _q(_api.max_memory_reserved)
        print(
            f"  [MEM] {tag} (step={step}, dev={device}) | "
            f"alloc={allocated:.1f}MB reserved={reserved:.1f}MB "
            f"max_alloc={max_alloc:.1f}MB max_reserved={max_reserved:.1f}MB",
            flush=True,
        )
    except Exception:
        pass


# ==================== OOM 取证：飞行记录 ====================
# 设置环境变量 SAM3_OOM_TRACE_DIR 后，每个 rank 独立写一份逐步 trace（立即 flush）。
# OOM 崩溃时，文件最后几行即为"崩溃步正在处理的图片 / query 数 / mask 规模 /
# 预估尖峰 / 显存水位"——用运行时事实定位，不靠事后猜测。
# 不设置该环境变量时零开销（只判断一次）。
_OOM_TRACE_DIR = os.environ.get("SAM3_OOM_TRACE_DIR", "").strip()
_trace_file = None


def _oom_trace(msg: str):
    """写一条 trace 记录到当前 rank 的文件（行缓冲，崩溃不丢）。未配置目录则空操作。"""
    global _trace_file
    if not _OOM_TRACE_DIR:
        return
    try:
        if _trace_file is None:
            os.makedirs(_OOM_TRACE_DIR, exist_ok=True)
            rank = get_rank() if dist.is_available() and dist.is_initialized() else int(
                os.environ.get("RANK", "0")
            )
            _trace_file = open(
                os.path.join(_OOM_TRACE_DIR, f"oom_trace_rank{rank}.log"),
                "a",
                buffering=1,  # 行缓冲
            )
        _trace_file.write(f"[{time.strftime('%F %T')}] {msg}\n")
    except Exception:
        pass


def _mask_spike_gib(src_masks, target_hw):
    """预估 loss_fns 整批 interpolate 的显存尖峰（GiB），不实际分配。"""
    try:
        n = src_masks.shape[0]
        th, tw = int(target_hw[0]), int(target_hw[1])
        # fp32 上采样输出 + 展平副本，两处峰值
        return n * th * tw * 4 / (1024 ** 3)
    except Exception:
        return -1.0


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    """Check if this is the main process (rank 0)."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def get_world_size():
    """Get the number of processes."""
    if not dist.is_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    """Get the rank of current process."""
    if not dist.is_initialized():
        return 0
    return dist.get_rank()


def print_rank0(*args, **kwargs):
    """Print only on rank 0."""
    if is_main_process():
        print(*args, **kwargs)


# =============================================================================
# Loss & Hungarian matcher — T1 配比（2026-08-25）
# 原 SAM3：cost_class=2, bbox 5/2, ce&presence 20/20, mask 200/10, o2m α/thr 0.3/0.4, o2m_w=2
# 旧翻车配比曾把 ce/presence 拧到 40、pos_weight=14、o2m_w=3，易全局假阳暴涨。
# T1：回调 CE/presence/pos_weight/o2m；T2 另加 forbid_loss（见 forbid_loss.py）。
# =============================================================================
_LOSS_MATCHER = dict(
    cost_class=3.5,
    cost_bbox=6.0,
    cost_giou=4.0,
    loss_bbox=8.0,
    loss_giou=5.0,
    pos_weight=8.0,
    loss_ce=25.0,
    # presence 有效的前提：每图有 object_ids=[] 的负类 query（见 include_negatives）
    presence_loss=20.0,
    loss_mask=35.0,
    loss_dice=6.0,
    o2m_alpha=0.35,
    o2m_threshold=0.35,
    o2m_weight=2.0,
)

# NPU 侧：负采样配置文件放在 examples/configs/（GPU 侧与训练脚本同目录）
_DEFAULT_HARD_NEG_GROUPS = _CONFIGS_DIR / "hard_negative_groups.yaml"
_DEFAULT_ALWAYS_PRIORITY = _CONFIGS_DIR / "always_priority_negatives.yaml"
_DEFAULT_EXCLUDE_FROM_NEG = _CONFIGS_DIR / "exclude_from_negatives.yaml"


class COCOSegmentDataset(Dataset):
    """Dataset class for COCO format segmentation data"""
    def __init__(
        self,
        data_dir,
        split="train",
        image_resolution=1008,
        *,
        include_negatives: bool = True,
        num_negatives_per_image: int = 3,
        hard_negative_boost: float = 5.0,
        always_priority_boost: float = 1.0,
        long_list_target_queries: int = 0,
        max_queries_per_image: int = 48,
        hard_negative_groups_path: str | Path | None = None,
        always_priority_path: str | Path | None = None,
        exclude_from_negatives_path: str | Path | None = None,
        force_confuse_peers: bool = True,
        max_queries_per_trunk: int = 0,
    ):
        """
        Args:
            data_dir: Root directory containing train/valid/test folders
            split: One of 'train', 'valid', 'test'
            image_resolution: Square resize for training (default 1008). Use 896/768/672 if CUDA OOM;
                multiples of 16 are safest for ViT-style backbones.
            include_negatives: Align official SAM3 include_negatives — sample absent classes
                as FindQuery with object_ids_output=[] so presence_loss sees "not present".
            num_negatives_per_image: K absent-class queries per image (T1 default 3; 0 disables).
            hard_negative_boost: Weight multiplier for confuse-pairs (wrenches, discs, …).
            always_priority_boost: Global always-priority fill weight (1.0 = off).
            long_list_target_queries: If >0, pad negatives so total queries ≈ this (prod sim).
            max_queries_per_image: Cap total FindQueries (positives always retained first).
            hard_negative_groups_path: YAML with confuse groups; default sibling file.
            always_priority_path: YAML list of always-boosted absent classes; default sibling.
            exclude_from_negatives_path: YAML list of classes never sampled as negatives.
            force_confuse_peers: T1 — force absent confuse peers into K before random fill.
            max_queries_per_trunk: 【NPU 专有】单 trunk 最大 query 数；0 表示不拆分。
                大于 0 且整图 query 总数超过该值时，把 query 列表切成多个 trunk，
                每个 trunk 变成一个虚拟 datapoint（图像/标注仍完整加载）。
                负采样口径与 GPU 完全一致：同一种子、同一候选池、同一顺序。
        """
        from neg_query_sampling import (
            build_file_present_classes,
            build_hard_neg_peer_map,
            load_always_priority_negatives,
            load_exclude_from_negatives,
            load_hard_negative_groups,
            norm_class_name,
            resolve_neg_query_count,
            sample_negative_class_names,
        )

        self.data_dir = Path(data_dir)
        self.split = split
        self.split_dir = self.data_dir / split
        self.include_negatives = bool(include_negatives)
        self.num_negatives_per_image = int(num_negatives_per_image)
        self.hard_negative_boost = float(hard_negative_boost)
        self.always_priority_boost = float(always_priority_boost)
        self.long_list_target_queries = int(long_list_target_queries or 0)
        self.max_queries_per_image = int(max_queries_per_image or 48)
        self.force_confuse_peers = bool(force_confuse_peers)
        self._norm_class_name = norm_class_name
        # 【NPU 专有】分 trunk 防 OOM
        self.max_queries_per_trunk = int(max_queries_per_trunk or 0)
        self._resolve_neg_query_count = resolve_neg_query_count
        self._sample_negative_class_names = sample_negative_class_names
        # 负采样种子分量：与 GPU 的 random.Random((img_id*1000003) ^ abs(hash(split))) 同源
        self._split_hash = abs(hash(self.split))

        # Load COCO annotations
        ann_file = self.split_dir / "_annotations.coco.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"COCO annotation file not found: {ann_file}")

        with open(ann_file, 'r') as f:
            self.coco_data = json.load(f)

        # Build index: image_id -> image info
        self.images = {img['id']: img for img in self.coco_data['images']}
        self.image_ids = sorted(list(self.images.keys()))

        # Build index: image_id -> list of annotations
        self.img_to_anns = {}
        for ann in self.coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)

        # Load categories (preserve original display name; normalize for matching)
        self.categories = {cat['id']: cat['name'] for cat in self.coco_data['categories']}
        self._all_class_names = {
            norm_class_name(n) for n in self.categories.values() if str(n).strip()
        }
        # map normalized -> a canonical query text from COCO (first seen)
        self._canon_class_name: dict[str, str] = {}
        for n in self.categories.values():
            key = norm_class_name(n)
            if key and key not in self._canon_class_name:
                self._canon_class_name[key] = str(n).strip()

        groups_path = hard_negative_groups_path or _DEFAULT_HARD_NEG_GROUPS
        groups = load_hard_negative_groups(groups_path)
        self._hard_neg_peers = build_hard_neg_peer_map(groups)
        prio_path = always_priority_path or _DEFAULT_ALWAYS_PRIORITY
        self._always_priority = load_always_priority_negatives(prio_path)
        excl_path = exclude_from_negatives_path or _DEFAULT_EXCLUDE_FROM_NEG
        self._exclude_from_negatives = load_exclude_from_negatives(excl_path)
        self._file_present_classes = build_file_present_classes(
            images_by_id=self.images,
            img_to_anns=self.img_to_anns,
            categories=self.categories,
        )
        from collections import Counter

        _file_shard_counts = Counter(str(i.get("file_name") or "") for i in self.images.values())
        self._n_sharded_files = sum(1 for c in _file_shard_counts.values() if c > 1)

        print(f"Loaded COCO dataset: {split} split")
        print(f"  Images: {len(self.image_ids)}")
        print(f"  Annotations: {len(self.coco_data['annotations'])}")
        print(f"  Categories: {self.categories}")
        print(
            f"  include_negatives={self.include_negatives} "
            f"num_negatives_per_image={self.num_negatives_per_image} "
            f"hard_neg_boost={self.hard_negative_boost} "
            f"always_prio_boost={self.always_priority_boost} "
            f"always_prio_n={len(self._always_priority)} "
            f"exclude_neg_n={len(self._exclude_from_negatives)} "
            f"force_confuse_peers={self.force_confuse_peers} "
            f"long_list_target={self.long_list_target_queries} "
            f"max_queries={self.max_queries_per_image} "
            f"hard_groups={len(groups)} path={groups_path} "
            f"always_prio_path={prio_path} "
            f"exclude_neg_path={excl_path} "
            f"sharded_files={self._n_sharded_files}"
        )

        self.resolution = int(image_resolution)
        self.transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        # 【NPU 专有】__init__ 期确定性规划 trunk（不改变 GPU 的采样口径）
        self._trunk_defs: dict = {}
        self._virtual_index: list = []
        self._plan_trunks()

    # ------------------------------------------------------------------
    # 【NPU 专有】分 trunk 防 OOM
    #   - 采样口径（候选池/权重/种子/顺序）与 GPU 完全一致，只是把
    #     "整图一次喂入" 拆成 "同图多 trunk 分批喂入"。
    #   - max_queries_per_trunk <= 0 或整图 query 数未超限时退化为单 trunk，
    #     此时 __len__ / __getitem__ 行为与 GPU 版逐条等价。
    # ------------------------------------------------------------------
    def _image_query_plan(self, img_id):
        """复算该图的 (正类 key 顺序, 负类 key 顺序)，与 GPU __getitem__ 同源。"""
        annotations = self.img_to_anns.get(img_id, [])
        pos_keys = []
        seen = set()
        for ann in annotations:
            if ann.get("bbox", None) is None:
                continue
            key = self._norm_class_name(
                self.categories.get(ann.get("category_id", 0), "object")
            )
            if key not in seen:
                seen.add(key)
                pos_keys.append(key)

        n_pos = len(pos_keys)
        neg_keys: list = []
        if self.include_negatives and self._all_class_names:
            img_info = self.images[img_id]
            file_name = str(img_info.get("file_name") or "").strip()
            present_for_neg = self._file_present_classes.get(file_name) or seen
            n_absent = len(
                self._all_class_names - present_for_neg - self._exclude_from_negatives
            )
            n_neg = self._resolve_neg_query_count(
                n_positive=n_pos,
                num_negatives_per_image=self.num_negatives_per_image,
                long_list_target_queries=self.long_list_target_queries,
                max_queries_per_image=self.max_queries_per_image,
                n_absent=n_absent,
            )
            # Empty image with negatives: ensure at least one absent-class query
            if n_pos == 0 and n_absent > 0:
                n_neg = max(n_neg, 1)
                n_neg = min(n_neg, n_absent, self.max_queries_per_image)
            if n_neg > 0:
                rng = random.Random((int(img_id) * 1000003) ^ self._split_hash)
                neg_keys = self._sample_negative_class_names(
                    all_class_names=self._all_class_names,
                    present_class_names=present_for_neg,
                    num_negatives=n_neg,
                    hard_neg_peers=self._hard_neg_peers,
                    hard_negative_boost=self.hard_negative_boost,
                    always_priority=self._always_priority,
                    always_priority_boost=self.always_priority_boost,
                    exclude_from_negatives=self._exclude_from_negatives,
                    rng=rng,
                    force_confuse_peers=self.force_confuse_peers,
                )
        return pos_keys, neg_keys

    def _plan_trunks(self):
        cap = self.max_queries_per_trunk
        n_split_imgs = 0
        for img_id in self.image_ids:
            pos_keys, neg_keys = self._image_query_plan(img_id)
            n_total = len(pos_keys) + len(neg_keys)
            if cap <= 0 or n_total <= cap:
                trunks = [{"pos": pos_keys, "neg": neg_keys}]
            else:
                n_split_imgs += 1
                n_chunks = -(-n_total // cap)          # ceil
                pos_cap = -(-len(pos_keys) // n_chunks)  # ceil
                chunks = [{"pos": [], "neg": []} for _ in range(n_chunks)]
                # 正类切连续片，保证每图正类不重复、不丢失
                pi = 0
                for c in range(n_chunks):
                    for _ in range(min(pos_cap, len(pos_keys) - pi)):
                        chunks[c]["pos"].append(pos_keys[pi])
                        pi += 1
                # 负类均衡填充：每次优先填入"当前 query 数最少"的 trunk，
                # 让负类补偿正类的差异，使各 trunk 的总 query 数尽量均衡
                # （正类已按连续片均分，spread<=1；这里保证负类反向补差）。
                ni = 0
                while ni < len(neg_keys):
                    best = -1
                    best_cnt = None
                    for c in range(n_chunks):
                        cnt = len(chunks[c]["pos"]) + len(chunks[c]["neg"])
                        if cnt >= cap:
                            continue
                        if best_cnt is None or cnt < best_cnt:
                            best = c
                            best_cnt = cnt
                    if best < 0:
                        break
                    chunks[best]["neg"].append(neg_keys[ni])
                    ni += 1
                trunks = [t for t in chunks if t["pos"] or t["neg"]]
                if not trunks:
                    trunks = [{"pos": [], "neg": []}]
            self._trunk_defs[img_id] = trunks
            for ci in range(len(trunks)):
                self._virtual_index.append((img_id, ci))

        if cap > 0:
            print(
                f"  [NPU trunk] max_queries_per_trunk={cap} "
                f"virtual_datapoints={len(self._virtual_index)} "
                f"(images={len(self.image_ids)}, split_images={n_split_imgs})"
            )
            # OOM 取证：query 数分布校验（运行时事实，不靠代码推断）
            try:
                q_counts = [
                    len(t["pos"]) + len(t["neg"])
                    for tlists in self._trunk_defs.values()
                    for t in tlists
                ]
                if q_counts:
                    over = sum(1 for q in q_counts if q > cap)
                    hist = {}
                    for q in q_counts:
                        hist[q] = hist.get(q, 0) + 1
                    top = sorted(hist.items())[-8:]
                    print(
                        f"  [NPU trunk][query-audit] trunks={len(q_counts)} "
                        f"min={min(q_counts)} max={max(q_counts)} "
                        f"mean={sum(q_counts)/len(q_counts):.1f} over_cap(>{cap})={over}"
                    )
                    print(f"  [NPU trunk][query-audit] hist(tail)={top}")
            except Exception as _e:
                print(f"  [NPU trunk][query-audit] skipped: {_e}")

    def __len__(self):
        # 【NPU 专有】虚拟 datapoint 数；未触发拆分时 == len(self.image_ids)
        return len(self._virtual_index)

    def __getitem__(self, idx):
        # 【NPU 专有】idx 为虚拟 datapoint 下标 → (真实图像 id, trunk 序号)
        img_id, trunk_idx = self._virtual_index[idx]
        trunk = self._trunk_defs[img_id][trunk_idx]
        trunk_pos = set(trunk["pos"])
        trunk_neg = list(trunk["neg"])
        img_info = self.images[img_id]

        # Load image
        img_path = self.split_dir / img_info['file_name']
        with PILImage.open(img_path) as im:
            pil_image = im.convert("RGB")
        orig_w, orig_h = pil_image.size

        # Resize image
        pil_image = pil_image.resize((self.resolution, self.resolution), PILImage.BILINEAR)

        # Transform to tensor
        image_tensor = self.transform(pil_image)

        # Get annotations for this image
        annotations = self.img_to_anns.get(img_id, [])

        objects = []
        object_class_names = []

        # Scale factors
        scale_w = self.resolution / orig_w
        scale_h = self.resolution / orig_h

        for i, ann in enumerate(annotations):
            # Get bbox - format is [x, y, width, height] in COCO format
            bbox_coco = ann.get("bbox", None)
            if bbox_coco is None:
                continue

            # Get class name from category_id
            category_id = ann.get("category_id", 0)
            class_name = self.categories.get(category_id, "object")
            object_class_names.append(class_name)

            # Convert from COCO [x, y, w, h] to normalized [cx, cy, w, h] (CxCyWH)
            # SAM3 internally expects boxes in CxCyWH format normalized to [0, 1]
            x, y, w, h = bbox_coco
            cx = x + w / 2.0
            cy = y + h / 2.0

            # Scale to resolution and normalize to [0, 1]
            box_tensor = torch.tensor([
                cx * scale_w / self.resolution,
                cy * scale_h / self.resolution,
                w * scale_w / self.resolution,
                h * scale_h / self.resolution,
            ], dtype=torch.float32)

            # Handle segmentation mask (polygon or RLE format)
            segment = None
            segmentation = ann.get("segmentation", None)

            if segmentation:
                try:
                    # Check if it's RLE format (dict) or polygon format (list)
                    if isinstance(segmentation, dict):
                        # RLE format: {"counts": "...", "size": [h, w]}
                        mask_np = mask_utils.decode(segmentation)
                    elif isinstance(segmentation, list):
                        # Polygon format: [[x1, y1, x2, y2, ...], ...]
                        # Convert polygon to RLE, then decode
                        rles = mask_utils.frPyObjects(segmentation, orig_h, orig_w)
                        rle = mask_utils.merge(rles)
                        mask_np = mask_utils.decode(rle)
                    else:
                        print(f"Warning: Unknown segmentation format: {type(segmentation)}")
                        segment = None
                        continue

                    # Resize mask to model resolution
                    mask_t = torch.from_numpy(mask_np).float().unsqueeze(0).unsqueeze(0)
                    mask_t = torch.nn.functional.interpolate(
                        mask_t,
                        size=(self.resolution, self.resolution),
                        mode="nearest"
                    )
                    segment = mask_t.squeeze() > 0.5  # [1008, 1008] boolean tensor

                except Exception as e:
                    print(f"Warning: Error processing mask for image {img_id}, ann {i}: {e}")
                    segment = None

            obj = Object(
                bbox=box_tensor,
                area=(box_tensor[2] * box_tensor[3]).item(),
                object_id=i,
                segment=segment
            )
            objects.append(obj)

        image_obj = Image(
            data=image_tensor,
            objects=objects,
            size=(self.resolution, self.resolution)
        )

        # Construct Queries - one per unique category (positives), then optional negatives
        # Official SAM3 include_negatives: absent class → object_ids_output=[]
        # 【NPU 专有】正/负类清单来自 __init__ 期规划的当前 trunk；采样口径与 GPU 一致。
        from collections import defaultdict

        class_to_object_ids = defaultdict(list)
        for obj, class_name in zip(objects, object_class_names):
            class_to_object_ids[self._norm_class_name(class_name)].append(obj.object_id)

        def _make_query(query_text: str, obj_ids: list) -> FindQueryLoaded:
            return FindQueryLoaded(
                query_text=query_text,
                image_id=0,
                object_ids_output=obj_ids,
                is_exhaustive=True,
                query_processing_order=0,
                inference_metadata=InferenceMetadata(
                    coco_image_id=img_id,
                    original_image_id=img_id,
                    original_category_id=0,
                    original_size=(orig_h, orig_w),
                    object_id=-1,
                    frame_index=-1,
                ),
            )

        queries = []
        present_shard = set(class_to_object_ids.keys())
        if present_shard:
            for query_key, obj_ids in class_to_object_ids.items():
                if query_key not in trunk_pos:
                    continue
                qtext = self._canon_class_name.get(query_key, query_key)
                queries.append(_make_query(qtext, obj_ids))

        if self.include_negatives and self._all_class_names and trunk_neg:
            file_name = str(img_info.get("file_name") or "").strip()
            present_for_neg = self._file_present_classes.get(file_name) or present_shard
            # object_id → bbox for forbid regions (peer GT boxes)
            obj_by_id = {obj.object_id: obj for obj in objects}
            for neg in trunk_neg:
                qtext = self._canon_class_name.get(neg, neg)
                q = _make_query(qtext, [])
                # T2: boxes of present confuse-peers become forbid regions for this query
                peer_present = (self._hard_neg_peers.get(neg) or set()) & set(present_for_neg)
                forbid = []
                if peer_present:
                    for cname, obj_ids in class_to_object_ids.items():
                        if cname not in peer_present:
                            continue
                        for oid in obj_ids:
                            obj = obj_by_id.get(oid)
                            if obj is not None and obj.bbox is not None:
                                forbid.append(obj.bbox)
                if forbid:
                    q.forbid_boxes_cxcywh = torch.stack(forbid, dim=0).detach().clone()
                queries.append(q)

        if not queries:
            # Fallback when categories empty / negatives off and image has no anns
            queries.append(_make_query("object", []))

        # OOM 取证：数据加载期飞行记录（未配置 SAM3_OOM_TRACE_DIR 时零开销）
        # 记录：虚拟 idx / 真实 img_id / 文件名 / trunk 序号 / query 数(正+负) / 标注数 / 分辨率
        _oom_trace(
            f"[DATA] vidx={idx} img_id={img_id} file={img_info.get('file_name','?')} "
            f"trunk={trunk_idx}/{len(self._trunk_defs[img_id])} "
            f"q_total={len(queries)} q_pos={len(trunk_pos)} q_neg={len(trunk_neg)} "
            f"anns={len(annotations)} objs={len(objects)} res={self.resolution}"
        )

        return Datapoint(
            find_queries=queries,
            images=[image_obj],
            raw_images=[pil_image]
        )


def merge_overlapping_masks(binary_masks, scores, boxes, iou_threshold=0.3):
    """
    Merge overlapping masks that likely represent the same object.

    Args:
        binary_masks: Binary masks [N, H, W]
        scores: Confidence scores [N]
        boxes: Bounding boxes [N, 4]
        iou_threshold: IoU threshold for merging (default: 0.3)

    Returns:
        Tuple of (merged_masks, merged_scores, merged_boxes)
    """
    if len(binary_masks) == 0:
        return binary_masks, scores, boxes

    # Sort by score (highest first)
    sorted_indices = torch.argsort(scores, descending=True)
    binary_masks = binary_masks[sorted_indices]
    scores = scores[sorted_indices]
    boxes = boxes[sorted_indices]

    merged_masks = []
    merged_scores = []
    merged_boxes = []
    used = torch.zeros(len(binary_masks), dtype=torch.bool)

    for i in range(len(binary_masks)):
        if used[i]:
            continue

        current_mask = binary_masks[i].clone()
        current_score = scores[i].item()
        current_box = boxes[i]
        used[i] = True

        # Find overlapping masks and merge them
        for j in range(i + 1, len(binary_masks)):
            if used[j]:
                continue

            # Compute IoU
            intersection = (current_mask & binary_masks[j]).sum().item()
            union = (current_mask | binary_masks[j]).sum().item()
            iou = intersection / union if union > 0 else 0

            # If overlaps significantly, merge it
            if iou > iou_threshold:
                current_mask = current_mask | binary_masks[j]
                current_score = max(current_score, scores[j].item())
                used[j] = True

        merged_masks.append(current_mask)
        merged_scores.append(current_score)
        merged_boxes.append(current_box)

    if len(merged_masks) > 0:
        merged_masks = torch.stack(merged_masks)
        merged_scores = torch.tensor(merged_scores, device=scores.device)
        merged_boxes = torch.stack(merged_boxes)
    else:
        merged_masks = binary_masks[:0]
        merged_scores = scores[:0]
        merged_boxes = boxes[:0]

    return merged_masks, merged_scores, merged_boxes


def convert_predictions_to_coco_format(predictions_list, image_ids, resolution=288, score_threshold=0.0, merge_overlaps=True, iou_threshold=0.3, debug=False):
    """
    Convert model predictions to COCO format for evaluation.

    OPTIMIZATION: Keep masks at native model output resolution (288×288)
    GT is downsampled to match, so no upsampling needed!

    Args:
        predictions_list: List of prediction dictionaries from the model
        image_ids: List of image IDs corresponding to predictions
        resolution: Mask resolution for evaluation (default: 288, model's native output)
        score_threshold: Minimum score threshold for predictions
        merge_overlaps: Whether to merge overlapping predictions (default: True)
        iou_threshold: IoU threshold for merging overlaps (default: 0.3)
        debug: Print debug information

    Returns:
        List of prediction dictionaries in COCO format
    """
    coco_predictions = []
    pred_id = 0

    for img_id, preds in zip(image_ids, predictions_list):
        if preds is None or len(preds.get('pred_logits', [])) == 0:
            continue

        # Extract predictions
        logits = preds['pred_logits']  # [num_queries, 1]
        boxes = preds['pred_boxes']    # [num_queries, 4]
        masks = preds['pred_masks']    # [num_queries, H, W]

        scores = torch.sigmoid(logits).squeeze(-1)  # [num_queries]

        # Filter by score threshold
        valid_mask = scores > score_threshold
        num_before = len(scores)
        scores = scores[valid_mask]
        boxes = boxes[valid_mask]
        masks = masks[valid_mask]

        if debug and img_id == image_ids[0]:  # Debug first image only
            print(f"  Image {img_id}: {num_before} queries -> {len(scores)} after filtering (threshold={score_threshold})")

        # Convert masks to binary (apply sigmoid first, then threshold)
        binary_masks = (torch.sigmoid(masks) > 0.5).cpu()

        # Merge overlapping predictions to avoid over-segmentation penalty
        if merge_overlaps and len(binary_masks) > 0:
            num_before_merge = len(binary_masks)
            binary_masks, scores, boxes = merge_overlapping_masks(
                binary_masks, scores.cpu(), boxes.cpu(), iou_threshold=iou_threshold
            )
            if debug and img_id == image_ids[0]:
                print(f"  Merged {num_before_merge} predictions -> {len(binary_masks)} (IoU threshold={iou_threshold})")

        # Encode masks to RLE (at native resolution - much faster!)
        if len(binary_masks) > 0:
            # Check if masks have content
            mask_areas = binary_masks.flatten(1).sum(1)

            if debug and img_id == image_ids[0]:
                print(f"  Mask shape: {binary_masks.shape}")
                print(f"  Mask areas: min={mask_areas.min():.0f}, max={mask_areas.max():.0f}, mean={mask_areas.float().mean():.0f}")

            rles = rle_encode(binary_masks)

            for idx, (rle, score, box) in enumerate(zip(rles, scores.cpu().tolist(), boxes.cpu().tolist())):
                # Convert box from normalized [cx, cy, w, h] to [x, y, w, h] in pixel coordinates
                cx, cy, w, h = box
                x = (cx - w/2) * resolution
                y = (cy - h/2) * resolution
                w = w * resolution
                h = h * resolution

                coco_predictions.append({
                    'image_id': int(img_id),
                    'category_id': 1,  # Single category for instance segmentation
                    'segmentation': rle,
                    'bbox': [float(x), float(y), float(w), float(h)],
                    'score': float(score),
                    'id': pred_id
                })
                pred_id += 1

    return coco_predictions


def create_coco_gt_from_dataset(dataset, image_ids=None, mask_resolution=288):
    """
    Create COCO ground truth dictionary from SimpleSAM3Dataset.

    OPTIMIZATION: Downsample GT masks to match prediction resolution (288×288)
    instead of upsampling predictions to 1008×1008. Much faster!

    Args:
        dataset: SimpleSAM3Dataset instance
        image_ids: Optional list of specific image IDs to include
        mask_resolution: Resolution to downsample masks to (default: 288 to match model output)

    Returns:
        Dictionary in COCO format
    """
    coco_gt = {
        'info': {
            'description': 'SAM3 LoRA Validation Dataset',
            'version': '1.0',
            'year': 2024
        },
        'images': [],
        'annotations': [],
        'categories': [{'id': 1, 'name': 'object'}]
    }

    ann_id = 0
    indices = range(len(dataset)) if image_ids is None else image_ids

    # Scale factor for boxes (masks will be at mask_resolution, boxes scaled accordingly)
    scale_factor = mask_resolution / dataset.resolution

    for idx in indices:
        # Add image entry at mask resolution
        coco_gt['images'].append({
            'id': int(idx),
            'width': mask_resolution,
            'height': mask_resolution,
            'is_instance_exhaustive': True  # Required for cgF1 evaluation
        })

        # Get datapoint
        datapoint = dataset[idx]

        # Add annotations
        for obj in datapoint.images[0].objects:
            # Convert normalized CxCyWH box to COCO [x, y, w, h] at mask_resolution
            cx, cy, bw, bh = (obj.bbox * mask_resolution).tolist()
            x, y, w, h = cx - bw / 2, cy - bh / 2, bw, bh

            ann = {
                'id': ann_id,
                'image_id': int(idx),
                'category_id': 1,
                'bbox': [x, y, w, h],
                'area': w * h,
                'iscrowd': 0,
                'ignore': 0
            }

            # Add segmentation if available - downsample to mask_resolution
            if obj.segment is not None:
                # Downsample mask from 1008×1008 to mask_resolution×mask_resolution
                mask_tensor = obj.segment.unsqueeze(0).unsqueeze(0).float()
                downsampled_mask = torch.nn.functional.interpolate(
                    mask_tensor,
                    size=(mask_resolution, mask_resolution),
                    mode='bilinear',
                    align_corners=False
                ) > 0.5

                mask_np = downsampled_mask.squeeze().cpu().numpy().astype(np.uint8)
                rle = mask_utils.encode(np.asfortranarray(mask_np))
                rle['counts'] = rle['counts'].decode('utf-8')
                ann['segmentation'] = rle

            coco_gt['annotations'].append(ann)
            ann_id += 1

    return coco_gt


def convert_predictions_to_coco_format_original_res(predictions_list, image_ids, dataset, model_resolution=288, score_threshold=0.0, merge_overlaps=True, iou_threshold=0.3, debug=False):
    """
    Convert model predictions to COCO format at ORIGINAL image resolution.

    This matches the inference approach (infer_sam.py) where:
    1. Masks are upsampled from 288x288 to original image size
    2. Boxes are scaled to original image size
    3. Evaluation happens at original resolution

    Args:
        predictions_list: List of predictions per image
        image_ids: List of image IDs (indices into dataset)
        dataset: Dataset to get original image sizes
        model_resolution: Model output resolution (default: 288)
        score_threshold: Confidence threshold
        merge_overlaps: Whether to merge overlapping predictions
        iou_threshold: IoU threshold for merging
        debug: Print debug info
    """
    coco_predictions = []
    pred_id = 0

    if debug:
        print(f"\n[DEBUG] Converting {len(predictions_list)} predictions to COCO format (ORIGINAL RESOLUTION)...")
        if merge_overlaps:
            print(f"[DEBUG] Overlapping segment merging ENABLED (IoU threshold={iou_threshold})")

    for img_id, preds in zip(image_ids, predictions_list):
        if preds is None or len(preds.get('pred_logits', [])) == 0:
            continue

        # Get original image size from dataset
        datapoint = dataset[img_id]
        orig_h, orig_w = datapoint.find_queries[0].inference_metadata.original_size

        logits = preds['pred_logits']
        boxes = preds['pred_boxes']
        masks = preds['pred_masks']  # [N, 288, 288]

        scores = torch.sigmoid(logits).squeeze(-1)

        # Filter by score threshold
        valid_mask = scores > score_threshold
        num_before = len(scores)
        scores = scores[valid_mask]
        boxes = boxes[valid_mask]
        masks = masks[valid_mask]

        if debug and img_id == image_ids[0]:
            print(f"[DEBUG] Image {img_id}: {num_before} queries -> {len(scores)} after filtering (threshold={score_threshold})")
            if len(scores) > 0:
                print(f"[DEBUG]   Original size: {orig_w}x{orig_h}")
                print(f"[DEBUG]   Filtered scores: min={scores.min():.4f}, max={scores.max():.4f}, mean={scores.mean():.4f}")

        if len(masks) == 0:
            continue

        # Upsample masks from 288x288 to original resolution (like infer_sam.py)
        # Process on GPU then immediately move to CPU to save memory
        masks_sigmoid = torch.sigmoid(masks)  # [N, 288, 288]
        masks_upsampled = torch.nn.functional.interpolate(
            masks_sigmoid.unsqueeze(1).float(),  # [N, 1, 288, 288]
            size=(orig_h, orig_w),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)  # [N, orig_h, orig_w]

        binary_masks = (masks_upsampled > 0.5).cpu()

        # Free GPU memory immediately after upsampling
        del masks_sigmoid, masks_upsampled
        torch.cuda.empty_cache()

        # Merge overlapping predictions
        if merge_overlaps and len(binary_masks) > 0:
            num_before_merge = len(binary_masks)
            binary_masks, scores, boxes = merge_overlapping_masks(
                binary_masks, scores.cpu(), boxes.cpu(), iou_threshold=iou_threshold
            )
            if debug and img_id == image_ids[0]:
                print(f"[DEBUG]   Merged {num_before_merge} predictions -> {len(binary_masks)} (IoU threshold={iou_threshold})")

        if len(binary_masks) > 0:
            mask_areas = binary_masks.flatten(1).sum(1)

            if debug and img_id == image_ids[0]:
                print(f"[DEBUG]   Upsampled mask shape: {binary_masks.shape}")
                print(f"[DEBUG]   Mask areas: min={mask_areas.min():.0f}, max={mask_areas.max():.0f}, mean={mask_areas.float().mean():.0f}")

            rles = rle_encode(binary_masks)

            for idx, (rle, score, box) in enumerate(zip(rles, scores.cpu().tolist(), boxes.cpu().tolist())):
                # Convert box from normalized [0,1] to original image coordinates
                cx, cy, w_norm, h_norm = box
                x = (cx - w_norm/2) * orig_w
                y = (cy - h_norm/2) * orig_h
                w = w_norm * orig_w
                h = h_norm * orig_h

                # Clamp coordinates to image bounds
                x = max(0, min(x, orig_w))
                y = max(0, min(y, orig_h))
                w = max(0, min(w, orig_w - x))
                h = max(0, min(h, orig_h - y))

                # Skip if box is too small after clamping
                if w < 1 or h < 1:
                    continue

                pred_dict = {
                    'image_id': int(img_id),
                    'category_id': 1,
                    'segmentation': rle,
                    'bbox': [float(x), float(y), float(w), float(h)],
                    'score': float(score),
                    'id': pred_id
                }

                if debug and img_id == image_ids[0] and idx == 0:
                    print(f"[DEBUG]   First prediction bbox (at {orig_w}x{orig_h}): {pred_dict['bbox']}")

                coco_predictions.append(pred_dict)
                pred_id += 1

    return coco_predictions


def create_coco_gt_from_dataset_original_res(dataset, image_ids=None, debug=False):
    """
    Create COCO ground truth dictionary from dataset at ORIGINAL resolution.

    This matches the inference approach (infer_sam.py) where GT is kept
    at original image size for evaluation.

    Args:
        dataset: Dataset with images and annotations
        image_ids: List of image IDs to include (None = all)
        debug: Print debug info
    """
    if debug:
        print(f"\n[DEBUG] Creating COCO ground truth (ORIGINAL RESOLUTION)...")

    coco_gt = {
        'info': {
            'description': 'SAM3 LoRA Validation Dataset',
            'version': '1.0',
            'year': 2024
        },
        'images': [],
        'annotations': [],
        'categories': [{'id': 1, 'name': 'object'}]
    }

    ann_id = 0
    indices = range(len(dataset)) if image_ids is None else image_ids

    for idx in indices:
        datapoint = dataset[idx]

        # Get original image size
        orig_h, orig_w = datapoint.find_queries[0].inference_metadata.original_size

        coco_gt['images'].append({
            'id': int(idx),
            'width': orig_w,
            'height': orig_h,
            'is_instance_exhaustive': True
        })

        for obj in datapoint.images[0].objects:
            # Convert normalized CxCyWH box to COCO [x, y, w, h] at original size
            cx, cy, bw, bh = obj.bbox.tolist()
            w = bw * orig_w
            h = bh * orig_h
            x = cx * orig_w - w / 2
            y = cy * orig_h - h / 2

            ann = {
                'id': ann_id,
                'image_id': int(idx),
                'category_id': 1,
                'bbox': [x, y, w, h],
                'area': w * h,
                'iscrowd': 0,
                'ignore': 0
            }

            if obj.segment is not None:
                # Upsample mask from 1008x1008 to original size
                mask_tensor = obj.segment.unsqueeze(0).unsqueeze(0).float()
                upsampled_mask = torch.nn.functional.interpolate(
                    mask_tensor,
                    size=(orig_h, orig_w),
                    mode='bilinear',
                    align_corners=False
                ) > 0.5

                mask_np = upsampled_mask.squeeze().cpu().numpy().astype(np.uint8)
                rle = mask_utils.encode(np.asfortranarray(mask_np))
                rle['counts'] = rle['counts'].decode('utf-8')
                ann['segmentation'] = rle

            coco_gt['annotations'].append(ann)
            ann_id += 1

    if debug:
        print(f"[DEBUG] Created {len(coco_gt['images'])} images, {len(coco_gt['annotations'])} annotations")
        if len(coco_gt['annotations']) > 0:
            sample_gt = coco_gt['annotations'][0]
            sample_img = coco_gt['images'][0]
            print(f"[DEBUG] Sample GT: image_id={sample_gt['image_id']}, bbox={sample_gt['bbox']}, image_size={sample_img['width']}x{sample_img['height']}")

    return coco_gt


class SAM3TrainerNative:
    def __init__(
        self,
        config_path,
        multi_gpu=False,
        resume_lora_path=None,
        data_dir_override=None,
        pipeline_devices_override=None,
    ):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.resume_lora_path = resume_lora_path
        self.data_dir_override = data_dir_override
        self.pipeline_devices_override = pipeline_devices_override

        # Multi-NPU setup
        self.multi_gpu = multi_gpu
        self.local_rank = 0
        self.world_size = 1

        if self.multi_gpu:
            self.local_rank = setup_distributed()
            self.world_size = get_world_size()
            if self.world_size <= 1:
                # 直接 torchrun --nproc_per_node=1（或环境变量残留）会走到这里：
                # 单进程无需 DDP 包装，按单卡路径训练。
                print_rank0(
                    "[WARN] multi_gpu=True 但 world_size=1，回退单卡模式（不包 DDP）"
                )
                self.multi_gpu = False
                self.world_size = 1
                self.local_rank = 0
                self.device = torch.device("npu:0")
            else:
                self.device = torch.device(f"npu:{self.local_rank}")
                print_rank0(f"Multi-NPU training enabled with {self.world_size} NPUs")

                # ---- 多卡一致性：全局种子 ----
                # 消费 training.seed（历史版本不消费；单卡路径仍不设置，保持旧行为不变）。
                # LoRA A/B 初始权重：DDP 构造时会把 rank0 参数广播到所有 rank，天然一致；
                # 此处播种主要为可复现，并让 dropout 等 per-rank 随机流由 seed+rank 派生。
                # 注意：各 rank 的 dropout mask 必须不同——若完全相同，rank 间梯度相关性
                # 上升，等效于缩小 batch，反而破坏"多卡 == 更大 batch 的单卡"的等价性。
                _seed_cfg = (self.config.get("training") or {}).get("seed", None)
                _seed = int(_seed_cfg) if _seed_cfg is not None else 42
                if _seed_cfg is None:
                    print_rank0("[WARN] training.seed 未配置，多卡一致性播种使用默认 42")
                random.seed(_seed + get_rank())
                np.random.seed((_seed + get_rank()) % (2 ** 32))
                torch.manual_seed(_seed + get_rank())
                if hasattr(torch, "npu") and hasattr(torch.npu, "manual_seed_all"):
                    torch.npu.manual_seed_all(_seed + get_rank())
                print_rank0(
                    f"[DDP] seed={_seed} (rank r 使用 seed+{get_rank()}; "
                    f"负采样为确定性 RNG(img_id)，与 rank 无关，各卡口径一致)"
                )
        else:
            # NPU 适配：ASCEND_RT_VISIBLE_DEVICES 已在文件头按 --device 设置。
            # 被限制为单卡时，物理卡会重映射为逻辑卡 0。
            env_vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
            print_rank0(f"ASCEND_RT_VISIBLE_DEVICES={env_vis or 'NOT SET'}")
            self.device = torch.device("npu:0")
            print_rank0(f"Using single NPU: {self.device}")

        # Build Model
        sam3_ckpt = _resolve_sam3_checkpoint_path(self.config)
        print_rank0("Building SAM3 model...")
        print_rank0(f"  Base checkpoint: {sam3_ckpt}")
        self.model = build_sam3_image_model(
            device=self.device.type,
            compile=False,
            load_from_HF=False,
            checkpoint_path=sam3_ckpt,
            bpe_path=str(BPE_PATH),
            eval_mode=False
        )

        # Apply LoRA
        print_rank0("Applying LoRA...")
        lora_cfg = self.config["lora"]
        lora_config = LoRAConfig(
            rank=lora_cfg["rank"],
            alpha=lora_cfg["alpha"],
            dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            apply_to_vision_encoder=lora_cfg["apply_to_vision_encoder"],
            apply_to_text_encoder=lora_cfg["apply_to_text_encoder"],
            apply_to_geometry_encoder=lora_cfg["apply_to_geometry_encoder"],
            apply_to_detr_encoder=lora_cfg["apply_to_detr_encoder"],
            apply_to_detr_decoder=lora_cfg["apply_to_detr_decoder"],
            apply_to_mask_decoder=lora_cfg["apply_to_mask_decoder"],
        )
        self.model = apply_lora_to_model(self.model, lora_config)

        if self.resume_lora_path:
            rp = Path(self.resume_lora_path).expanduser()
            if not rp.is_file():
                raise FileNotFoundError(f"resume LoRA checkpoint not found: {rp}")
            print_rank0(f"Resuming LoRA from {rp} (same lora rank/target_modules as when saved)")
            # cloud lora_utils.load_lora_weights 无 map_location 参数
            load_lora_weights(self.model, str(rp))
        else:
            print_rank0("LoRA initialized from scratch (random A/B)")

        stats = count_parameters(self.model)
        print_rank0(f"Trainable params: {stats['trainable_parameters']:,} ({stats['trainable_percentage']:.2f}%)")

        self.model.to(self.device)

        # ===== Pipeline Parallelism（PP）配置解析 =====
        # PP 是单进程多卡：SAM3Pipeline 把子模块按 stage 搬到不同 NPU，
        # stage 边界用 .to() 传张量、反向由自定义 autograd Function 把梯度搬回源卡。
        # 与 DDP（多进程各占一卡）互斥。
        _pp_cfg = dict(self.config.get("pipeline") or {})
        if self.pipeline_devices_override:
            # 来自 --pipeline-devices：main 已把物理卡号换算成逻辑索引 0..N-1
            # （物理卡号由文件头写入 ASCEND_RT_VISIBLE_DEVICES）。
            _pp_cfg["devices"] = list(self.pipeline_devices_override)
            _pp_cfg["enabled"] = True
        self.pipeline_devices = _pp_cfg.get("devices") or None
        self.use_pipeline = bool(_pp_cfg.get("enabled", False)) and bool(self.pipeline_devices)
        self.pipeline = None
        _pp_skip_seg = bool(_pp_cfg.get("skip_seg", False))
        _pp_free_bb = bool(_pp_cfg.get("free_backbone_after_encoder", False))
        # backbone 上挂了 LoRA 时必须带梯度跑 backbone，否则 vision LoRA 收不到梯度
        _pp_bb_grad = bool(lora_cfg.get("apply_to_vision_encoder", False))

        if self.use_pipeline:
            if self.multi_gpu:
                raise ValueError(
                    "pipeline.enabled=true 与多进程 DDP 互斥：PP 在单进程内把子模块切到多张卡，"
                    "请改用 python 直接启动（不要 torchrun），卡号由 pipeline.devices 或 "
                    "--pipeline-devices 指定。"
                )
            if not _SAM3_PIPELINE_AVAILABLE:
                raise ImportError(
                    f"启用了流水线并行但 sam3_pipeline 导入失败：{_pp_import_err_msg}"
                )
            self.pipeline_devices = [
                d if str(d).startswith("npu:") else f"npu:{d}"
                for d in self.pipeline_devices
            ]
            if len(self.pipeline_devices) not in (1, 2, 4):
                raise ValueError(
                    f"pipeline.devices 只支持 1/2/4 张卡，当前 {self.pipeline_devices}"
                )
            # decoder / matching / loss 都在最后一个 stage 的卡上算 → self.device 跟到该卡
            self.device = torch.device(self.pipeline_devices[-1])
            print_rank0(
                f"[Pipeline] devices={self.pipeline_devices} skip_seg={_pp_skip_seg} "
                f"free_backbone_after_encoder={_pp_free_bb} backbone_has_grad={_pp_bb_grad} "
                f"| input->{self.pipeline_devices[0]} loss->{self.pipeline_devices[-1]}"
            )

        # Wrap model: Pipeline > DDP > single
        if self.use_pipeline:
            self.pipeline = SAM3Pipeline(
                self.model,
                devices=self.pipeline_devices,
                skip_seg=_pp_skip_seg,
                free_backbone_after_encoder=_pp_free_bb,
                backbone_has_grad=_pp_bb_grad,
            )
            # 裸模型：保存 LoRA 权重（save_lora_weights 按 named_modules 取名字，
            # 传 pipeline 会多出 "model." 前缀，与 load_lora_weights 不兼容）、
            # 以及 back_convert 等自定义方法都走它。
            self._unwrapped_model = self.model
            self.model = self.pipeline
            print_rank0(
                f"[Pipeline] wrapped {len(self.pipeline_devices)} stages（单进程多卡，未使用 DDP）"
            )
        elif self.multi_gpu:
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                # LoRA 挂在多个条件执行分支上（text/geometry/detr/mask decoder、o2m、
                # forbid_loss 等），某些 iteration 部分可训练适配器不参与 loss，
                # 必须开启 find_unused_parameters，否则 reducer 报
                # "Expected to have finished reduction in the prior iteration"。
                find_unused_parameters=True
            )
            print_rank0(f"Model wrapped with DistributedDataParallel")
            self._unwrapped_model = self.model.module
        else:
            # Store reference to unwrapped model for accessing custom methods
            self._unwrapped_model = self.model

        # 前向输入落卡：PP 时输入进 stage0（backbone 所在卡），其余情况进 self.device
        self._input_device = (
            torch.device(self.pipeline_devices[0]) if self.use_pipeline else self.device
        )

        # Optimizer
        self.optimizer = AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=float(self.config["training"]["learning_rate"]),
            weight_decay=self.config["training"]["weight_decay"]
        )
        
        L = _LOSS_MATCHER
        print_rank0(
            "Loss/matcher from train_sam3_lora_native._LOSS_MATCHER "
            f"(ce={L['loss_ce']}, presence={L['presence_loss']}, "
            f"pos_w={L['pos_weight']}, mask={L['loss_mask']}, o2m_w={L['o2m_weight']})"
        )
        self.matcher = BinaryHungarianMatcherV2(
            cost_class=L["cost_class"],
            cost_bbox=L["cost_bbox"],
            cost_giou=L["cost_giou"],
            focal=True,
        )
        loss_fns = [
            Boxes(
                weight_dict={
                    "loss_bbox": L["loss_bbox"],
                    "loss_giou": L["loss_giou"],
                }
            ),
            IABCEMdetr(
                pos_weight=L["pos_weight"],
                weight_dict={
                    "loss_ce": L["loss_ce"],
                    "presence_loss": L["presence_loss"],
                },
                pos_focal=False,
                alpha=0.25,
                gamma=2,
                use_presence=True,
                pad_n_queries=200,
            ),
            Masks(
                weight_dict={
                    "loss_mask": L["loss_mask"],
                    "loss_dice": L["loss_dice"],
                },
                focal_alpha=0.25,
                focal_gamma=2.0,
                compute_aux=False,
            ),
        ]
        o2m_matcher = BinaryOneToManyMatcher(
            alpha=L["o2m_alpha"],
            threshold=L["o2m_threshold"],
            topk=4,
        )

        self.loss_wrapper = Sam3LossWrapper(
            loss_fns_find=loss_fns,
            matcher=self.matcher,
            o2m_matcher=o2m_matcher,
            o2m_weight=L["o2m_weight"],
            use_o2m_matcher_on_o2m_aux=False,
            normalization="local",  # Use local normalization (no distributed training)
            normalize_by_valid_object_num=False,
        )
        
    def train(self):
        # Get data directory from config (should point to directory containing train/valid folders)
        raw = self.data_dir_override or self.config["training"]["data_dir"]
        data_dir = str(Path(str(raw).strip()).expanduser().resolve())
        print_rank0(f"Using data_dir: {data_dir}")
        if self.data_dir_override:
            print_rank0("(data_dir from --data-dir CLI override)")
        train_json = Path(data_dir) / "train" / "_annotations.coco.json"
        if not train_json.is_file():
            print_rank0(
                f"ERROR: expected COCO train annotations at {train_json}. "
                "--data-dir must be the parent folder that contains train/ and (optionally) valid/, "
                "not the train folder itself."
            )
            raise FileNotFoundError(f"Missing {train_json}")

        # Load datasets using COCO format
        tcfg = self.config.get("training") or {}
        img_res = int(tcfg.get("image_resolution", 1008))
        if img_res % 16 != 0:
            print_rank0(f"Warning: image_resolution={img_res} is not a multiple of 16; consider 1008, 896, 768, …")
        print_rank0(f"Dataset image_resolution={img_res} (lower reduces VRAM; validate with same setting for fair metrics)")

        val_loss_train_forward = bool(tcfg.get("val_loss_use_train_forward", True))

        from neg_query_sampling import parse_negatives_config

        neg_cfg = parse_negatives_config(tcfg)
        groups_path = neg_cfg.get("hard_negative_groups") or _DEFAULT_HARD_NEG_GROUPS
        groups_path = Path(groups_path)
        if not groups_path.is_file():
            print_rank0(f"Warning: hard_negative_groups not found at {groups_path}; trying {_DEFAULT_HARD_NEG_GROUPS}")
            groups_path = _DEFAULT_HARD_NEG_GROUPS
        prio_path = neg_cfg.get("always_priority_negatives") or _DEFAULT_ALWAYS_PRIORITY
        prio_path = Path(prio_path)
        if not prio_path.is_file():
            print_rank0(f"Warning: always_priority_negatives not found at {prio_path}; trying {_DEFAULT_ALWAYS_PRIORITY}")
            prio_path = _DEFAULT_ALWAYS_PRIORITY
        excl_path = neg_cfg.get("exclude_from_negatives") or _DEFAULT_EXCLUDE_FROM_NEG
        excl_path = Path(excl_path)
        if not excl_path.is_file():
            print_rank0(
                f"Warning: exclude_from_negatives not found at {excl_path}; "
                f"trying {_DEFAULT_EXCLUDE_FROM_NEG}"
            )
            excl_path = _DEFAULT_EXCLUDE_FROM_NEG
        train_neg = bool(neg_cfg["include_negatives"])
        val_neg = bool(neg_cfg["include_negatives_on_val"])
        print_rank0(
            f"Negatives: train={train_neg} val={val_neg} "
            f"K={neg_cfg['num_negatives_per_image']} hard_boost={neg_cfg['hard_negative_boost']} "
            f"prio_boost={neg_cfg['always_priority_boost']} "
            f"force_confuse={neg_cfg['force_confuse_peers']} "
            f"forbid_w={neg_cfg['forbid_loss_weight']} "
            f"long_list={neg_cfg['long_list_target_queries']} max_q={neg_cfg['max_queries_per_image']} "
            f"groups={groups_path} always_prio={prio_path} exclude_neg={excl_path}"
        )
        self._forbid_loss_weight = float(neg_cfg["forbid_loss_weight"])
        self._forbid_iou_threshold = float(neg_cfg["forbid_iou_threshold"])
        self._forbid_score_threshold = float(neg_cfg["forbid_score_threshold"])

        # 【NPU 专有】分 trunk 防 OOM。max_queries_per_trunk 是 NPU 专用键，
        # 故意不放进 parse_negatives_config，以保持 neg_query_sampling.py 与 GPU 字节级一致。
        # 未配置或 <=0 → 0（不拆分），此时数据集行为与 GPU 版逐条等价。
        max_queries_per_trunk = int(tcfg.get("max_queries_per_trunk", 0) or 0)
        if max_queries_per_trunk < 0:
            max_queries_per_trunk = 0
        print_rank0(
            f"[NPU trunk] max_queries_per_trunk="
            f"{max_queries_per_trunk if max_queries_per_trunk > 0 else 'disabled'}"
        )

        def _ds_kwargs(include_neg: bool) -> dict:
            return dict(
                image_resolution=img_res,
                include_negatives=include_neg,
                num_negatives_per_image=neg_cfg["num_negatives_per_image"],
                hard_negative_boost=neg_cfg["hard_negative_boost"],
                always_priority_boost=neg_cfg["always_priority_boost"],
                long_list_target_queries=neg_cfg["long_list_target_queries"],
                max_queries_per_image=neg_cfg["max_queries_per_image"],
                hard_negative_groups_path=groups_path,
                always_priority_path=prio_path,
                exclude_from_negatives_path=excl_path,
                force_confuse_peers=bool(neg_cfg["force_confuse_peers"]),
                max_queries_per_trunk=max_queries_per_trunk,
            )

        print_rank0(f"\nLoading training data from {data_dir}...")
        train_ds = COCOSegmentDataset(data_dir=data_dir, split="train", **_ds_kwargs(train_neg))

        # Check if validation data exists
        has_validation = False
        val_ds = None

        try:
            print_rank0(f"\nLoading validation data from {data_dir}...")
            val_ds = COCOSegmentDataset(data_dir=data_dir, split="valid", **_ds_kwargs(val_neg))
            if len(val_ds) > 0:
                has_validation = True
                print_rank0(f"Found validation data: {len(val_ds)} images")
            else:
                print_rank0(f"Validation dataset is empty.")
                val_ds = None
        except Exception as e:
            print_rank0(f"Could not load validation data: {e}")
            val_ds = None

        if not has_validation:
            val_ds = None

        def collate_fn(batch):
            return collate_fn_api(batch, dict_key="input", with_seg_masks=True)

        # Create samplers for distributed training
        train_sampler = None
        val_sampler = None

        if self.multi_gpu:
            # drop_last=True 的一致性含义：
            #   DistributedSampler 默认会把数据集补齐到 world_size 整数倍，
            #   尾部样本被重复喂入（单卡不存在重复）。drop_last 改为丢弃尾部
            #   不足一轮的样本（每 epoch 最多丢 world_size-1 张，<0.5%），
            #   保证：① 无样本重复计数；② 各 rank batch 数严格相等，
            #   grad_accum 尾窗、val all_reduce(AVG) 口径完全对称。
            train_sampler = DistributedSampler(
                train_ds,
                num_replicas=self.world_size,
                rank=get_rank(),
                shuffle=True,
                seed=int((self.config.get("training") or {}).get("seed", 42)),
                drop_last=True,
            )
            if has_validation:
                val_sampler = DistributedSampler(
                    val_ds,
                    num_replicas=self.world_size,
                    rank=get_rank(),
                    shuffle=False,
                    drop_last=True,
                )

        train_loader = DataLoader(
            train_ds,
            batch_size=self.config["training"]["batch_size"],
            shuffle=(train_sampler is None),  # Only shuffle if not using sampler
            sampler=train_sampler,
            collate_fn=collate_fn,
            num_workers=self.config["training"].get("num_workers", 0),
            pin_memory=True
        )

        if has_validation:
            val_loader = DataLoader(
                val_ds,
                batch_size=self.config["training"]["batch_size"],
                shuffle=False,
                sampler=val_sampler,
                collate_fn=collate_fn,
                num_workers=self.config["training"].get("num_workers", 0),
                pin_memory=True
            )
        else:
            val_loader = None

        self.model.train()

        # Weights from a standard SAM config roughly
        weight_dict = {
            "loss_ce": 2.0,
            "loss_bbox": 5.0,
            "loss_giou": 2.0,
            "loss_mask": 5.0,
            "loss_dice": 5.0
        }

        epochs = self.config["training"]["num_epochs"]
        best_val_loss = float('inf')
        best_val_loss_smoothed = float('inf')
        print_rank0(f"Starting training for {epochs} epochs...")

        if has_validation:
            print_rank0(f"Training samples: {len(train_ds)}, Validation samples: {len(val_ds)}")
            if val_loss_train_forward:
                print_rank0(
                    "Val loss: train mode + no_grad (same SAM3 path as train; scale matches train loss). "
                    "LoRA dropout active on val — curve may be slightly noisy."
                )
            else:
                print_rank0(
                    "Val loss: eval mode (legacy; NOT comparable to train loss). Set val_loss_use_train_forward: true in YAML."
                )
        else:
            print_rank0(f"Training samples: {len(train_ds)}")
            print_rank0("⚠️  No validation data found - training without validation")

        grad_accum_steps = int(self.config["training"].get("gradient_accumulation_steps", 1))
        if grad_accum_steps < 1:
            grad_accum_steps = 1

        # ---- 多卡一致性：有效 batch 守恒（默认开启，training.ddp_keep_effective_batch）----
        # DDP 对 backward 梯度做跨卡平均，一次 optimizer.step 实际消费的样本量 =
        # micro_bs × grad_accum × world_size，即多卡会把有效 batch 扩大 world_size 倍。
        # 直接扩 batch 会改变优化轨迹（每 epoch 的 optimizer step 数变少、
        # warmup/cosine 调度轴被压缩），与单卡基线（如 v10_e8）不可比。
        # 因此默认按 world_size 折算 grad_accum：2 卡时 8→4、4 卡时 8→2，
        # 保证 有效 batch、steps_per_epoch、total_optim_steps、lr 调度轴与单卡完全一致，
        # 仅数据并行加速（吞吐 ≈ world_size 倍）。
        # 设 ddp_keep_effective_batch: false 则保留"扩 batch"语义（配合 lr 线性缩放自行调参）。
        if self.multi_gpu and bool(
            self.config["training"].get("ddp_keep_effective_batch", True)
        ):
            if grad_accum_steps % self.world_size == 0:
                _orig_accum = grad_accum_steps
                grad_accum_steps = grad_accum_steps // self.world_size
                print_rank0(
                    f"[DDP] ddp_keep_effective_batch: gradient_accumulation_steps "
                    f"{_orig_accum} → {grad_accum_steps} (÷ world_size={self.world_size})，"
                    f"有效 batch 与单卡一致，lr 调度轴不变"
                )
            else:
                # 不能整除：取 world_size 与 grad_accum 的最大公共因子折算，
                # 尽量逼近有效 batch 守恒（grad_accum < world_size 时因子即 grad_accum，
                # 折算为 1，有效 batch = micro_bs × world_size，仍大于单卡，需告警）。
                _need = self.world_size
                while _need > 1 and grad_accum_steps % _need != 0:
                    _need -= 1
                _orig_accum = grad_accum_steps
                grad_accum_steps = max(1, grad_accum_steps // _need)
                print_rank0(
                    f"[DDP][WARN] grad_accum({_orig_accum}) 不能被 world_size({self.world_size}) "
                    f"整除，按最大因子 {_need} 折算为 {grad_accum_steps}；"
                    f"有效 batch 与单卡存在偏差，建议把 gradient_accumulation_steps "
                    f"配成 world_size 的整数倍"
                )

        micro_bs = self.config["training"]["batch_size"]
        max_gn = float(self.config["training"].get("max_grad_norm", 1.0))
        base_lr = float(self.config["training"]["learning_rate"])
        warmup_steps = max(0, int(self.config["training"].get("warmup_steps", 0)))
        scheduler_name = str(self.config["training"].get("lr_scheduler", "cosine")).lower()
        min_lr_ratio = float(self.config["training"].get("min_lr_ratio", 0.0))
        smooth_window = max(1, int(self.config["training"].get("best_smoothing_window", 3)))
        early_stopping_patience = int(self.config["training"].get("early_stopping_patience", 8))
        early_stopping_min_delta = float(self.config["training"].get("early_stopping_min_delta", 0.0))
        save_epochs = {
            int(x)
            for x in (self.config["training"].get("save_epochs") or [])
        }
        val_loss_history = []
        no_improve_epochs = 0

        if self.multi_gpu:
            eff_bs = micro_bs * grad_accum_steps * self.world_size
            print_rank0(
                f"Effective batch size (per optimizer step): "
                f"{micro_bs} x {grad_accum_steps} x {self.world_size} (GPUs) = {eff_bs}"
            )
        else:
            eff_bs = micro_bs * grad_accum_steps
            print_rank0(
                f"Effective batch size (per optimizer step): "
                f"{micro_bs} x {grad_accum_steps} = {eff_bs}"
            )

        steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum_steps))
        total_optim_steps = max(1, epochs * steps_per_epoch)
        if warmup_steps >= total_optim_steps:
            adjusted_warmup = max(0, total_optim_steps - 1)
            print_rank0(
                f"warmup_steps={warmup_steps} is too large for total optimizer steps={total_optim_steps}; "
                f"auto-adjusting warmup_steps to {adjusted_warmup}."
            )
            warmup_steps = adjusted_warmup
        min_lr = base_lr * min_lr_ratio

        def _compute_lr(step_idx: int) -> float:
            if scheduler_name in ("none", "off", "constant"):
                return base_lr
            if step_idx < warmup_steps and warmup_steps > 0:
                return base_lr * float(step_idx + 1) / float(warmup_steps)
            if scheduler_name == "cosine":
                decay_steps = max(1, total_optim_steps - warmup_steps)
                progress = float(step_idx - warmup_steps) / float(decay_steps)
                progress = min(max(progress, 0.0), 1.0)
                cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
                return min_lr + (base_lr - min_lr) * cosine_decay
            return base_lr

        def _set_optimizer_lr(new_lr: float):
            for group in self.optimizer.param_groups:
                group["lr"] = new_lr

        global_optim_step = 0
        _set_optimizer_lr(_compute_lr(global_optim_step))

        print_rank0(
            f"LR scheduler: {scheduler_name}, base_lr={base_lr:.3e}, warmup_steps={warmup_steps}, "
            f"min_lr_ratio={min_lr_ratio:.3f}, total_optimizer_steps={total_optim_steps}"
        )
        print_rank0(
            f"Best model selection: {smooth_window}-epoch moving-average val_loss"
        )
        if has_validation and early_stopping_patience > 0:
            print_rank0(
                f"Early stopping: patience={early_stopping_patience}, min_delta={early_stopping_min_delta:.6f} "
                f"(on smoothed val_loss)"
            )
        elif has_validation:
            print_rank0("Early stopping: disabled (set training.early_stopping_patience > 0 to enable)")

        # Mixed precision: YAML mixed_precision was previously ignored → full FP32 and huge VRAM on backward.
        mp = str(self.config.get("training", {}).get("mixed_precision", "bf16")).lower()
        autocast_dtype = None
        grad_scaler = None
        if self.device.type == "cuda":
            if mp in ("bf16", "bfloat16"):
                if torch.cuda.is_bf16_supported():
                    autocast_dtype = torch.bfloat16
                    print_rank0("Mixed precision: bfloat16 autocast (saves VRAM vs FP32)")
                else:
                    print_rank0(
                        "Mixed precision: bf16 not supported on this GPU — training FP32. "
                        "Try mixed_precision: fp16 or a bf16-capable GPU (Ampere+)."
                    )
            elif mp in ("fp16", "float16"):
                autocast_dtype = torch.float16
                grad_scaler = torch.amp.GradScaler("cuda")
                print_rank0("Mixed precision: float16 autocast + GradScaler")
            elif mp in ("none", "off", "false", "fp32", "float32", "0"):
                print_rank0("Mixed precision: disabled (FP32)")
            else:
                print_rank0(f"Unknown mixed_precision '{mp}', using FP32")
        else:
            # 【NPU 保留差异 1】CANN 的 bf16/fp16 算子在本工程下会溢出成 NaN，
            # 因此 NPU 一律走 FP32（YAML 里配 mixed_precision: fp32，此处再兜底一次）。
            print_rank0(
                f"Mixed precision: disabled on NPU (device.type={self.device.type}) — "
                f"training FP32 regardless of mixed_precision='{mp}'"
            )
        train_autocast = (
            torch.amp.autocast("cuda", dtype=autocast_dtype)
            if autocast_dtype is not None
            else contextlib.nullcontext()
        )

        clip_params = [p for p in self.model.parameters() if p.requires_grad]

        def _optimizer_step(tail_grad_scale: float = 1.0):
            """Clip + optimizer step after a full (or tail) accumulation window. FP16: unscale before tail scaling."""
            nonlocal global_optim_step
            current_lr = _compute_lr(global_optim_step)
            _set_optimizer_lr(current_lr)
            if grad_scaler is not None:
                grad_scaler.unscale_(self.optimizer)
            if tail_grad_scale != 1.0:
                for p in clip_params:
                    if p.grad is not None:
                        p.grad.mul_(tail_grad_scale)
            if grad_scaler is not None:
                if max_gn > 0:
                    torch.nn.utils.clip_grad_norm_(clip_params, max_gn)
                grad_scaler.step(self.optimizer)
                grad_scaler.update()
            else:
                if max_gn > 0:
                    torch.nn.utils.clip_grad_norm_(clip_params, max_gn)
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            global_optim_step += 1

        # Helper to move BatchedDatapoint to device
        def move_to_device(obj, device):
            if isinstance(obj, torch.Tensor):
                return obj.to(device)
            elif isinstance(obj, list):
                return [move_to_device(x, device) for x in obj]
            elif isinstance(obj, tuple):
                return tuple(move_to_device(x, device) for x in obj)
            elif isinstance(obj, dict):
                return {k: move_to_device(v, device) for k, v in obj.items()}
            elif hasattr(obj, "__dataclass_fields__"):
                for field in obj.__dataclass_fields__:
                    val = getattr(obj, field)
                    setattr(obj, field, move_to_device(val, device))
                return obj
            return obj

        # Create output directory
        out_dir = Path(self.config["output"]["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        # 内存监控（移植自 v8）：训练循环前基线快照
        _mem_snapshot(self.device, "before_train_loop")

        for epoch in range(epochs):
            # Set epoch for distributed sampler (required for proper shuffling)
            if self.multi_gpu and train_sampler is not None:
                train_sampler.set_epoch(epoch)

            # Track training losses for this epoch
            train_losses = []

            # Only show progress bar on rank 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", disable=not is_main_process())
            accum_counter = 0
            self.optimizer.zero_grad(set_to_none=True)

            for _step, batch_dict in enumerate(pbar):
                input_batch = batch_dict["input"]

                # Move to device（PP 时输入落 stage0/backbone 所在卡，即 self._input_device）
                input_batch = move_to_device(input_batch, self._input_device)

                # 内存快照：前5步 + 每100步（forward 前）
                if _step < 5 or _step % 100 == 0:
                    _mem_snapshot(self.device, "train_start", _step)

                with train_autocast:
                    outputs_list = self.model(input_batch)

                    find_targets = [self._unwrapped_model.back_convert(target) for target in input_batch.find_targets]

                    for targets in find_targets:
                        for k, v in targets.items():
                            if isinstance(v, torch.Tensor):
                                targets[k] = v.to(self.device)

                    with SAM3Output.iteration_mode(
                        outputs_list, iter_mode=SAM3Output.IterMode.ALL_STEPS_PER_STAGE
                    ) as outputs_iter:
                        for stage_outputs, stage_targets in zip(outputs_iter, find_targets):
                            stage_targets_list = [stage_targets] * len(stage_outputs)
                            for outputs, targets in zip(stage_outputs, stage_targets_list):
                                outputs["indices"] = self.matcher(outputs, targets)
                                if "aux_outputs" in outputs:
                                    for aux_out in outputs["aux_outputs"]:
                                        aux_out["indices"] = self.matcher(aux_out, targets)

                    # OOM 取证：loss 前飞行记录（崩溃点就在 loss_wrapper 内的整批 interpolate）
                    # 记录本步 pred_masks 实际规模 → 预估尖峰，配合显存水位定位压垮步。
                    if _OOM_TRACE_DIR:
                        try:
                            _nmask, _maxsrc, _thw = 0, 0, None
                            for _st in outputs_list:
                                _seq = _st if isinstance(_st, (list, tuple)) else [_st]
                                for _o in _seq:
                                    if not isinstance(_o, dict):
                                        continue
                                    _cands = [_o] + list(_o.get("aux_outputs", []) or [])
                                    for _c in _cands:
                                        _pm = _c.get("pred_masks") if isinstance(_c, dict) else None
                                        if _pm is not None:
                                            _nmask += 1
                                            if _pm.shape[0] > _maxsrc:
                                                _maxsrc = _pm.shape[0]
                            for _t in find_targets:
                                _tm = _t.get("masks") if isinstance(_t, dict) else None
                                if _tm is not None and _thw is None:
                                    _thw = tuple(_tm.shape[-2:])
                            _gib = _mask_spike_gib(
                                type("_S", (), {"shape": (_maxsrc,)})(), _thw or (0, 0)
                            )
                            if self.device.type == "npu":
                                _alloc = torch.npu.memory_allocated() / 1024 ** 3
                                _resv = torch.npu.memory_reserved() / 1024 ** 3
                            else:
                                _alloc = torch.cuda.memory_allocated() / 1024 ** 3
                                _resv = torch.cuda.memory_reserved() / 1024 ** 3
                            _imgids = []
                            try:
                                _md = input_batch.find_metadatas[0]
                                _imgids = list(getattr(_md, "coco_image_id", []))[:8]
                            except Exception:
                                pass
                            _oom_trace(
                                f"[STEP] epoch={epoch} step={_step} gstep={global_optim_step} "
                                f"mask_tensors={_nmask} max_src_masks={_maxsrc} target_hw={_thw} "
                                f"est_interpolate_spike={_gib:.2f}GiB "
                                f"alloc={_alloc:.2f}GiB reserved={_resv:.2f}GiB img_ids={_imgids}"
                            )
                        except Exception as _te:
                            _oom_trace(f"[STEP] epoch={epoch} step={_step} trace_err={_te}")

                    loss_dict = self.loss_wrapper(outputs_list, find_targets)
                    total_loss = loss_dict[CORE_LOSS_KEY]
                    # T2: penalize high-score boxes on confuse-peer GT regions for absent queries
                    try:
                        from forbid_loss import compute_forbid_loss

                        fl = compute_forbid_loss(
                            outputs_list,
                            input_batch,
                            weight=getattr(self, "_forbid_loss_weight", 10.0),
                            iou_threshold=getattr(self, "_forbid_iou_threshold", 0.5),
                            score_threshold=getattr(self, "_forbid_score_threshold", 0.15),
                        )
                        if fl is not None:
                            total_loss = total_loss + fl
                            loss_dict["forbid_loss"] = fl.detach()
                    except Exception as _forbid_err:
                        if not getattr(self, "_forbid_warn_once", False):
                            print_rank0(f"forbid_loss skipped: {_forbid_err}")
                            self._forbid_warn_once = True


                scaled_loss = total_loss / grad_accum_steps
                loss_scalar = total_loss.item()

                sync_ctx = (
                    self.model.no_sync()
                    if self.multi_gpu and (accum_counter + 1) % grad_accum_steps != 0
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    if grad_scaler is not None:
                        grad_scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                accum_counter += 1
                if accum_counter == grad_accum_steps:
                    _optimizer_step(1.0)
                    accum_counter = 0

                del outputs_list, loss_dict, find_targets, total_loss
                if (
                    self.device.type in ("cuda", "npu")
                    and (self.config.get("training") or {}).get("empty_cache_each_step", False)
                ):
                    _empty_cache(self.device)

                # 内存快照：前5步 + 每100步，backward+del后
                if _step < 5 or _step % 100 == 0:
                    _mem_snapshot(self.device, "train_after_step", _step)

                # Track training loss
                train_losses.append(loss_scalar)
                pbar.set_postfix({"loss": loss_scalar})

            if accum_counter > 0:
                _optimizer_step(grad_accum_steps / accum_counter)

            # Epoch 边界内存快照 + 显存清理（移植自 v8）
            _mem_snapshot(self.device, f"epoch_{epoch+1}_end_train", global_optim_step)
            if self.device.type in ("cuda", "npu"):
                if self.device.type == "npu":
                    torch.npu.synchronize()
                else:
                    torch.cuda.synchronize()
                gc.collect()
                _empty_cache(self.device)
            _mem_snapshot(self.device, f"epoch_{epoch+1}_end_train_cleaned", global_optim_step)

            # Calculate average training loss for this epoch
            avg_train_loss = sum(train_losses) / len(train_losses) if train_losses else 0.0

            # Validation (only compute loss - no metrics, like SAM3)
            if has_validation and val_loader is not None:
                # eval() turns off DAC/aux/O2M in sam3/model/sam3_image.py → val core_loss not comparable to train.
                if val_loss_train_forward:
                    self.model.train()
                else:
                    self.model.eval()
                val_losses = []

                with torch.no_grad():
                    val_pbar = tqdm(val_loader, desc=f"Validation", disable=not is_main_process())

                    for batch_dict in val_pbar:
                        input_batch = batch_dict["input"]
                        # PP 时输入落 stage0（backbone）所在卡
                        input_batch = move_to_device(input_batch, self._input_device)

                        with train_autocast:
                            outputs_list = self.model(input_batch)

                            find_targets = [self._unwrapped_model.back_convert(target) for target in input_batch.find_targets]

                            for targets in find_targets:
                                for k, v in targets.items():
                                    if isinstance(v, torch.Tensor):
                                        targets[k] = v.to(self.device)

                            with SAM3Output.iteration_mode(
                                outputs_list, iter_mode=SAM3Output.IterMode.ALL_STEPS_PER_STAGE
                            ) as outputs_iter:
                                for stage_outputs, stage_targets in zip(outputs_iter, find_targets):
                                    stage_targets_list = [stage_targets] * len(stage_outputs)
                                    for outputs, targets in zip(stage_outputs, stage_targets_list):
                                        outputs["indices"] = self.matcher(outputs, targets)
                                        if "aux_outputs" in outputs:
                                            for aux_out in outputs["aux_outputs"]:
                                                aux_out["indices"] = self.matcher(aux_out, targets)

                            loss_dict = self.loss_wrapper(outputs_list, find_targets)
                            total_loss = loss_dict[CORE_LOSS_KEY]

                        val_losses.append(total_loss.item())
                        val_pbar.set_postfix({"val_loss": total_loss.item()})

                avg_val_loss = sum(val_losses) / len(val_losses)

                # Synchronize val_loss across all processes for consistent best model selection
                if self.multi_gpu:
                    val_loss_tensor = torch.tensor([avg_val_loss], device=self.device)
                    dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.AVG)
                    avg_val_loss = val_loss_tensor.item()

                val_loss_history.append(avg_val_loss)
                window_vals = val_loss_history[-smooth_window:]
                smoothed_val_loss = sum(window_vals) / len(window_vals)
                lr_now = float(self.optimizer.param_groups[0]["lr"])
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                improved_smoothed = smoothed_val_loss < (best_val_loss_smoothed - early_stopping_min_delta)
                if improved_smoothed:
                    best_val_loss_smoothed = smoothed_val_loss
                    no_improve_epochs = 0
                else:
                    no_improve_epochs += 1
                print_rank0(
                    f"\nEpoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.6f}, "
                    f"Val Loss: {avg_val_loss:.6f}, Val Loss ({len(window_vals)}-epoch MA): {smoothed_val_loss:.6f}, "
                    f"LR: {lr_now:.3e}"
                )

                # Save models based on validation loss (only on rank 0)
                if is_main_process():
                    # 取裸模型（DDP 取 .module；PP 取包装前的 SAM3 模型）。
                    # save_lora_weights 按 named_modules 命名，传 pipeline 会多出
                    # "model." 前缀，导致 load_lora_weights 对不上。
                    model_to_save = self._unwrapped_model
                    save_lora_weights(model_to_save, str(out_dir / "last_lora_weights.pt"))

                    if improved_smoothed:
                        save_lora_weights(model_to_save, str(out_dir / "best_lora_weights.pt"))
                        print(
                            f"✓ New best model saved (smoothed_val_loss[{len(window_vals)}-epoch MA]: "
                            f"{smoothed_val_loss:.6f}, raw_val_loss: {avg_val_loss:.6f})"
                        )

                    # Optional milestone checkpoints (1-based epoch numbers)
                    if (epoch + 1) in save_epochs:
                        milestone = out_dir / f"epoch_{epoch + 1}_lora_weights.pt"
                        save_lora_weights(model_to_save, str(milestone))
                        print(f"✓ Milestone checkpoint saved: {milestone.name}")

                    # Log to file
                    with open(out_dir / "val_stats.json", "a") as f:
                        f.write(json.dumps({
                            "epoch": epoch + 1,
                            "train_loss": avg_train_loss,
                            "val_loss": avg_val_loss,
                            "val_loss_smoothed": smoothed_val_loss,
                            "smoothing_window": len(window_vals),
                            "lr": lr_now,
                            "optimizer_step": global_optim_step,
                            "best_val_loss_raw": best_val_loss,
                            "best_val_loss_smoothed": best_val_loss_smoothed,
                            "early_stop_no_improve_epochs": no_improve_epochs
                        }) + "\n")

                _empty_cache(self.device)

                # Back to training mode
                self.model.train()

                if has_validation and early_stopping_patience > 0 and no_improve_epochs >= early_stopping_patience:
                    print_rank0(
                        f"Early stopping triggered at epoch {epoch+1}: "
                        f"no smoothed val_loss improvement for {no_improve_epochs} epoch(s)."
                    )
                    break
            else:
                # No validation - just save model each epoch (only on rank 0)
                if is_main_process():
                    model_to_save = self._unwrapped_model
                    save_lora_weights(model_to_save, str(out_dir / "last_lora_weights.pt"))

        # Synchronize before final save
        if self.multi_gpu:
            dist.barrier()

        # Final save (only on rank 0)
        if is_main_process():
            if has_validation:
                print(f"\n{'='*80}")
                print(f"✅ Training complete!")
                print(f"{'='*80}")
                print(f"Best validation loss (raw): {best_val_loss:.6f}")
                print(f"Best validation loss ({smooth_window}-epoch MA): {best_val_loss_smoothed:.6f}")
                print(f"\nModels saved to {out_dir}:")
                print(f"  - best_lora_weights.pt (best smoothed validation loss)")
                print(f"  - last_lora_weights.pt (last epoch)")
                print(f"\n📊 To compute full metrics (mAP, cgF1) with NMS:")
                print(f"   python validate_sam3_lora.py \\")
                print(f"     --config <config_path> \\")
                print(f"     --weights {out_dir}/best_lora_weights.pt \\")
                print(f"     --val_data_dir <data_dir>/valid")
                print(f"{'='*80}")
            else:
                # If no validation, copy last to best
                import shutil
                last_path = out_dir / "last_lora_weights.pt"
                best_path = out_dir / "best_lora_weights.pt"
                if last_path.exists():
                    shutil.copy(last_path, best_path)

                print(f"\n{'='*80}")
                print(f"✅ Training complete!")
                print(f"{'='*80}")
                print(f"\nModels saved to {out_dir}:")
                print(f"  - best_lora_weights.pt (copy of last epoch)")
                print(f"  - last_lora_weights.pt (last epoch)")
                print(f"\nℹ️  No validation data - consider adding data/valid/ for better model selection")
                print(f"{'='*80}")

        # Cleanup distributed training
        if self.multi_gpu:
            cleanup_distributed()

def launch_distributed_training(args):
    """Launch training with multiple NPUs using torchrun subprocess."""
    import subprocess
    import sys

    devices = args.device
    num_gpus = len(devices)
    device_str = ",".join(map(str, devices))

    print(f"Launching distributed training on NPUs: {devices}")
    print(f"Number of processes: {num_gpus}")

    # Build the command
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={num_gpus}",
        "--master_port", str(args.master_port),
        sys.argv[0],  # This script
        "--config", args.config,
        "--device", *map(str, devices),
        "--_launched_by_torchrun"  # Internal flag to indicate we're in subprocess
    ]
    if getattr(args, "resume_lora", None):
        cmd.extend(["--resume-lora", args.resume_lora])
    if getattr(args, "data_dir", None):
        cmd.extend(["--data-dir", args.data_dir])

    # Set environment variable for visible devices（NPU 用 ASCEND_RT_VISIBLE_DEVICES）
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = device_str

    # Run the subprocess
    result = subprocess.run(cmd, env=env)
    sys.exit(result.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train SAM3 with LoRA (NPU / Ascend)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples（工作目录 = 仓库根 /root/sam3）:
  流水线并行 PP（本目录默认用法；单进程多卡，不与 torchrun/DDP 叠加）:
    python3.11 examples/training_pp/train_sam3_lora_npu.py \\
      --config examples/configs/full_lora_npu_pp.yaml
    # 物理卡由 YAML pipeline.physical_devices 决定（脚本在 import torch_npu 前自动写
    # ASCEND_RT_VISIBLE_DEVICES），无需手工 export；临时覆盖用 --pipeline-devices 2,3

  普通单卡 / DDP 多卡（README_TRAIN.md 的既有流程）仍用 examples/training/train_sam3_lora_npu.py；
  本目录是带 PP 能力的新版本（多 sam3_pipeline.py），PP 与 torchrun/DDP 互斥:
    ASCEND_RT_VISIBLE_DEVICES=2 python3.11 examples/training/train_sam3_lora_npu.py \\
      --config examples/configs/full_lora_npu.yaml --device 2

  From scratch (default): omit --resume-lora. Continue LoRA: pass --resume-lora path to .pt

  New dataset root (overrides training.data_dir in YAML; directory must contain train/_annotations.coco.json):
    python3.11 examples/training_pp/train_sam3_lora_npu.py --config examples/configs/full_lora_npu_pp.yaml --resume-lora /workspace/data/train_logs/lora_out_pp_example/last_lora_weights.pt --data-dir /workspace/data/custom_dataset/dataset_continue
        """
    )
    parser.add_argument(
        "--config",
        type=str,
        default="examples/configs/full_lora_npu_pp.yaml",
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--resume-lora",
        type=str,
        default=None,
        metavar="PATH",
        help="Load existing LoRA weights and continue training (omit for fresh LoRA). "
        "Overrides training.resume_lora in YAML if set.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Override training.data_dir (root folder containing train/ and valid/). "
        "Useful when switching datasets without editing the YAML.",
    )
    parser.add_argument(
        "--device",
        type=int,
        nargs="+",
        default=[2],
        help="NPU device ID(s) to use. Single value for single NPU, multiple values for multi-NPU. "
             "Example: --device 2 (single NPU), --device 0 1 2 (3 NPUs). "
             "注意：单卡时该值会在 import torch 之前写入 ASCEND_RT_VISIBLE_DEVICES。"
    )
    parser.add_argument(
        "--pipeline-devices",
        type=str,
        default=None,
        metavar="IDS",
        help="流水线并行(PP)使用的**物理** NPU 卡号，逗号分隔，支持 1/2/4 张，如 '2,3'。"
             "会在 import torch_npu 之前写入 ASCEND_RT_VISIBLE_DEVICES；"
             "stage 落卡自动换算成逻辑索引 0..N-1（昇腾会把可见卡重编号为 npu:0..N-1）。"
             "覆盖 YAML pipeline.devices/physical_devices 并强制 enabled=true。"
             "PP 是单进程多卡，不与 torchrun/DDP 叠加。",
    )
    parser.add_argument(
        "--master_port",
        type=int,
        default=29500,
        help="Master port for distributed training (default: 29500)"
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank for distributed training (set automatically by torchrun)"
    )
    parser.add_argument(
        "--_launched_by_torchrun",
        action="store_true",
        help=argparse.SUPPRESS  # Hidden argument for internal use
    )
    args = parser.parse_args()

    # Normalize paths (strip whitespace from copy-paste; expand ~)
    if args.resume_lora:
        args.resume_lora = str(Path(args.resume_lora.strip()).expanduser())
    if args.data_dir:
        args.data_dir = str(Path(args.data_dir.strip()).expanduser())

    with open(args.config, "r") as f:
        _cfg = yaml.safe_load(f)
    resume_lora = args.resume_lora or (_cfg.get("training") or {}).get("resume_lora")
    if resume_lora:
        resume_lora = str(Path(str(resume_lora).strip()).expanduser())

    # Determine if multi-NPU training is requested
    num_devices = len(args.device)
    is_torchrun_subprocess = args._launched_by_torchrun or "LOCAL_RANK" in os.environ
    # 修复：直接用 torchrun 启动（文档推荐方式）时 --device 仍是默认单值，
    # 旧判定 num_devices>1 会把 WORLD_SIZE>1 的子进程误判为单卡——
    # 各 rank 不包 DDP、不同步梯度，却共写同一个 output_dir（互相覆盖权重）。
    _env_world = int(os.environ.get("WORLD_SIZE", "1") or "1")
    is_dist_subprocess = is_torchrun_subprocess and _env_world > 1

    # ===== 流水线并行(PP) 判定 =====
    # --pipeline-devices 覆盖 YAML pipeline.{enabled,devices}。
    # PP 是单进程多卡：一个进程把子模块切到多张 NPU，因此不走 torchrun/DDP
    # （否则每个 rank 都会去抢同一批 stage 卡，互相覆盖权重）。
    _pp_cli_devices = None    # 物理卡号（文件头据此写 ASCEND_RT_VISIBLE_DEVICES）
    _pp_cli_logical = None    # 逻辑卡号（stage 落卡用，可见列表内位置索引 0..N-1）
    if args.pipeline_devices:
        _pp_cli_devices = [
            int(x.strip()) for x in str(args.pipeline_devices).split(",") if x.strip() != ""
        ]
        # 昇腾按 ASCEND_RT_VISIBLE_DEVICES 把可见卡重编号为 npu:0..N-1，
        # stage 落卡必须用逻辑索引；直接用物理卡号（如 2,3）会越界报 invalid device。
        _pp_cli_logical = list(range(len(_pp_cli_devices)))
    _pp_cfg_main = _cfg.get("pipeline") or {}
    pp_enabled = bool(_pp_cli_devices) or bool(
        _pp_cfg_main.get("enabled", False) and _pp_cfg_main.get("devices")
    )
    if pp_enabled:
        if _env_world > 1:
            raise SystemExit(
                f"[Pipeline] 流水线并行(PP) 与 torchrun 多进程互斥（WORLD_SIZE={_env_world}）。"
                "请用单进程启动：\n"
                "  python3.11 examples/training_pp/train_sam3_lora_npu.py "
                "--config <yaml> --pipeline-devices 2,3"
            )
        if num_devices > 1:
            print(
                f"[Pipeline] PP 已启用，忽略 --device {args.device}"
                "（PP 卡号由 pipeline.devices / --pipeline-devices 决定），不启动 torchrun。"
            )
        if _pp_cli_devices:
            print(
                f"[Pipeline] 单进程多卡流水线并行 "
                f"physical_devices={_pp_cli_devices}（→ ASCEND_RT_VISIBLE_DEVICES） "
                f"logical_devices={_pp_cli_logical}（→ npu:X）"
            )
        else:
            print(
                f"[Pipeline] 单进程多卡流水线并行 "
                f"physical_devices={_pp_cfg_main.get('physical_devices') or _pp_cfg_main.get('devices')}"
                f"（→ ASCEND_RT_VISIBLE_DEVICES） "
                f"logical_devices={_pp_cfg_main.get('devices')}（→ npu:X）"
            )

    if num_devices > 1 and not is_torchrun_subprocess and not pp_enabled:
        # Subprocess only sees argv; merge YAML into args so --resume-lora / paths are not dropped
        if resume_lora:
            args.resume_lora = resume_lora
        tdir = (_cfg.get("training") or {}).get("data_dir")
        if not args.data_dir and tdir:
            args.data_dir = str(Path(str(tdir).strip()).expanduser())
        launch_distributed_training(args)
    else:
        # Single NPU / PP / already in torchrun subprocess
        multi_gpu = is_dist_subprocess

        if not multi_gpu and num_devices == 1 and not pp_enabled:
            # 单卡：ASCEND_RT_VISIBLE_DEVICES 已在文件头（import torch 之前）按 --device 设置，
            # 此处只做一次一致性校验，避免 argparse 默认值与预解析结果不一致。
            _pre = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
            _want = str(args.device[0])
            if _pre != _want:
                print(
                    f"WARNING: ASCEND_RT_VISIBLE_DEVICES={_pre!r} 与 --device {_want} 不一致，"
                    f"以环境变量为准（环境变量在 import torch 前生效，无法在此处修改）。"
                )
            print(f"Using single NPU: {args.device[0]}")

        trainer = SAM3TrainerNative(
            args.config,
            multi_gpu=multi_gpu,
            resume_lora_path=resume_lora,
            data_dir_override=args.data_dir,
            pipeline_devices_override=_pp_cli_logical,
        )
        trainer.train()
