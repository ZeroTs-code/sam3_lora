#!/usr/bin/env python3
"""NPU 服务器 SAM3 导入引导脚本

确保 `import sam3` 和 `import lora_layers` 可用。
服务器上 sam3 安装在 /root/sam3，lora_layers.py 在 examples/ 下（推理/训练共用）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def ensure_sam3_import_root() -> Path:
    env = os.environ.get("SAM3_IMPORT_ROOT", "").strip()
    if env:
        root = Path(env).expanduser().resolve()
    else:
        # NPU 服务器默认路径
        root = Path("/root/sam3")
    if not root.is_dir():
        raise FileNotFoundError(
            f"SAM3 import root not found: {root}. Set SAM3_IMPORT_ROOT env."
        )
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return root


if __name__ == "__main__":
    print(ensure_sam3_import_root())
