"""
昇腾 NPU 推理辅助（参考 Ascend-SACT/SAM3 适配方式）。

在 import sam3 模型并 build 之前调用 setup_npu_environment()。
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Optional

import torch

_NPU_PATCHED = False
_NPU_TRANSFER_OK = False


def is_npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def resolve_device(explicit: Optional[str] = None) -> str:
    """
    解析推理设备。优先级：显式参数 > 环境变量 SAM3_DEVICE > 自动检测。
    """
    if explicit:
        d = explicit.strip().lower()
        if d in ("npu", "cuda", "cpu"):
            return d
        if d.startswith("npu:"):
            return d

    env = os.environ.get("SAM3_DEVICE", "").strip().lower()
    if env in ("npu", "cuda", "cpu"):
        return env
    if env.startswith("npu:"):
        return env

    if is_npu_available():
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def setup_npu_environment() -> str:
    """
    配置昇腾 NPU 运行环境；若不可用则 no-op。
    返回实际使用的 device 字符串。
    """
    global _NPU_PATCHED, _NPU_TRANSFER_OK
    device = resolve_device()

    if device != "npu" and not device.startswith("npu"):
        return device

    if not is_npu_available():
        raise RuntimeError(
            "SAM3_DEVICE=npu 但 torch.npu 不可用。请安装 torch_npu 并 source CANN 环境。"
        )

    # 建议关闭 JIT 静态编译，提升算子适配灵活性（Ascend-SACT 文档）
    if hasattr(torch.npu, "set_compile_mode"):
        torch.npu.set_compile_mode(jit_compile=False)

    npu_cfg = getattr(torch, "npu", None)
    if npu_cfg is not None and hasattr(npu_cfg, "config"):
        if hasattr(npu_cfg.config, "allow_internal_format"):
            npu_cfg.config.allow_internal_format = False

    # 将源码中大量 .cuda()/device="cuda" 调用映射到 NPU。
    # 首选官方 transfer_to_npu（与 train_sam3_lora_npu.py 同一方案）：完整重定向
    # torch.cuda 命名空间（含 _lazy_init），使 sam3.compat.get_device() 返回 "cuda"
    # 时实际张量仍落在 NPU 上；手工 is_available=True 补丁会导致真实 CUDA lazy_init
    # 抛 "Torch not compiled with CUDA enabled"。
    if not _NPU_PATCHED:
        if not _NPU_TRANSFER_OK:
            try:
                from torch_npu.contrib import transfer_to_npu  # noqa: F401
                _NPU_TRANSFER_OK = True
            except Exception:
                _NPU_TRANSFER_OK = False
        if not _NPU_TRANSFER_OK:
            # 回退：手工补丁（旧版 torch_npu 无 contrib 时）
            torch.cuda.is_available = lambda: True  # type: ignore[method-assign]
            torch.Tensor.cuda = lambda self, device=None, *args, **kwargs: self.to(  # type: ignore[method-assign]
                "npu" if device is None else device, *args, **kwargs
            )
            torch.nn.Module.cuda = lambda self, device=None, *args, **kwargs: self.to(  # type: ignore[method-assign]
                "npu" if device is None else device, *args, **kwargs
            )
            torch.cuda.current_device = lambda: 0  # type: ignore[method-assign]
            torch.cuda.set_device = lambda device: None  # type: ignore[method-assign]
            if not hasattr(torch.cuda, "_sam3_original_empty_cache"):
                torch.cuda._sam3_original_empty_cache = torch.cuda.empty_cache  # type: ignore[attr-defined]
            torch.cuda.empty_cache = torch.npu.empty_cache  # type: ignore[method-assign]
        _NPU_PATCHED = True

    return "npu"


def empty_device_cache(device: str) -> None:
    """按设备类型释放缓存。"""
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "npu" or device.startswith("npu"):
        if is_npu_available():
            torch.npu.empty_cache()


def synchronize_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif (device == "npu" or device.startswith("npu")) and is_npu_available():
        torch.npu.synchronize()


def video_enabled() -> bool:
    """是否启用视频 Tab / 视频预测器。NPU 上默认关闭。"""
    v = os.environ.get("SAM3_ENABLE_VIDEO", "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    # 图像-only 部署：NPU 默认关视频
    return resolve_device() not in ("npu",) and not resolve_device().startswith("npu:")


@contextmanager
def inference_autocast(device: str):
    """推理用混合精度上下文（NPU 用 float16，CUDA 用 bfloat16）。"""
    if device == "npu" or device.startswith("npu"):
        with torch.autocast(device_type="npu", dtype=torch.float16):
            yield
    elif device == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            yield
    else:
        yield
