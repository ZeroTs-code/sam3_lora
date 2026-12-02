#!/usr/bin/env python3
"""
SAM3 HTTP API 网关
容器外通过 HTTP 调用 SAM3 推理服务。
内部转发到 gRPC server (localhost:50051)。

v6 改动 (2026-09-20):
- API 对齐 V10：/v1/detect → /infer，新增 /infer_json，删除 /v1/classes
- 请求参数 global_threshold / return_masks 接收但不使用（per-class 阈值走内部配置）
- 输出对齐 V10：{"results": [{"class", "score", "box"(原图像素xyxy), "mask_rle"}]}
- 中文归一化下沉到 gRPC server 侧，网关保持纯转发

v5 改动 (2026-09-17):
- 【修复】run_in_executor(None) 默认线程池太小 → 专用 ThreadPoolExecutor
  (默认线程池 = min(32, cpu+4)，容器 CPU 少时 20 并发就饱和，
   4 卡反而比 2 卡慢。池大小 = max(64, targets*instances*8)，可用
   SAM3_GW_POOL_SIZE 覆盖)
- 【优化】gRPC channel 复用（每 target 一个长连接 + lock），
   避免每请求新建 channel 的握手开销

v4 改动 (2026-09-16):
- 【修复】/v1/detect 的同步 gRPC 调用改为 run_in_executor 丢线程池
  避免阻塞 asyncio event loop（100 并发压测时 event loop 被堵死，
  health 连 TCP accept 都进不来 → monitor 误判不健康 → 重启）
- 【修复】/health 区分"gRPC 繁忙(推理积压)"与"gRPC 不可用(死亡)"：
  繁忙返回 200 busy（正常排队，不应触发重启），死亡返回 503

v3 改动 (2026-09-15):
- 删除 /v1/detect_b64 接口
- /v1/detect 不再接收 score_threshold / nms_iou / max_dets
  (per-class 阈值走内部配置文件, nms_iou 固定 0.5)
- 返回结果包含 mask 数据 (base64, 二值 uint8)
- 错误响应统一带 error.code / error.reason / error.detail
- 记录请求日志 (时间戳, 图片大小, prompt, 耗时, 错误)
"""
import os, sys, time, json, base64, logging, asyncio, threading as _th
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import grpc
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

try:
    from pydantic import BaseModel
except ImportError:
    BaseModel = None

_GW_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _GW_DIR)
sys.path.insert(0, os.path.join(_GW_DIR, "generated"))
from generated import sam3_pb2, sam3_pb2_grpc

# ---- 多 gRPC target 支持（多卡并发）----
# SAM3_GRPC_TARGETS="127.0.0.1:50051,127.0.0.1:50052,127.0.0.1:50053"
# 兼容旧的 SAM3_GRPC_TARGET 单值
GRPC_TARGETS = [
    t.strip() for t in os.environ.get(
        "SAM3_GRPC_TARGETS",
        os.environ.get("SAM3_GRPC_TARGET", "127.0.0.1:50051"),
    ).split(",") if t.strip()
]
_GRPC_RR = 0
_GRPC_RR_LOCK = _th.Lock()
GRPC_TIMEOUT = float(os.environ.get("SAM3_GRPC_TIMEOUT", "120"))

# ---- v5: 专用线程池（替代 run_in_executor(None) 的默认池）----
# 默认池 = min(32, os.cpu_count()+4)，容器 CPU 少时高并发饱和。
# 池大小：至少 64，或 targets × 每实例并发 × 8（留足余量）。
# 线程只做阻塞等待（不占 CPU），池大无副作用。
_DEFAULT_POOL = max(64, len(GRPC_TARGETS) * int(os.environ.get("SAM3_INSTANCES_PER_CARD", "2")) * 8)
_GW_POOL = ThreadPoolExecutor(
    max_workers=int(os.environ.get("SAM3_GW_POOL_SIZE", str(_DEFAULT_POOL))),
    thread_name_prefix="gw-rpc",
)

# ---- v5: gRPC channel 复用（每 target 一个长连接）----
_CHANNELS = {}
_CHANNEL_LOCK = _th.Lock()


def _get_channel(target: str):
    with _CHANNEL_LOCK:
        ch = _CHANNELS.get(target)
        if ch is None:
            ch = grpc.insecure_channel(
                target,
                options=[("grpc.max_send_message_length", 100 * 1024 * 1024),
                         ("grpc.max_receive_message_length", 100 * 1024 * 1024)],
            )
            _CHANNELS[target] = ch
        return ch


# 读取挂载配置 config.yaml (宿主 宿主挂载目录 → 容器 /root/sam3_config)
def _load_config_yaml() -> dict:
    cfg_path = os.environ.get("SAM3_CONFIG_FILE", "/root/sam3_config/config/config.yaml")
    cfg = {}
    if os.path.exists(cfg_path):
        try:
            import yaml
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f) or {}
        except Exception as e:
            logger.error("Failed to load config.yaml: %s", e)
    return cfg

_CFG = _load_config_yaml()

# 日志：只写 stdout (文件由 auto_start.sh 重定向到 sam_logs/http_<ts>.log)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("sam3_http")

app = FastAPI(
    title="SAM3 Inference API",
    description="SAM3 检测/分割服务 HTTP 网关（内部转发 gRPC）",
    version="5.0.0",
)

# CORS: 允许前端从不同端口/地址访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 前端静态文件
_static_dir = os.path.join(_GW_DIR, "static")
if os.path.isdir(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(_static_dir, "index.html"))


def _rr_next_target():
    """round-robin 选取下一个 gRPC target（多卡并发分发）"""
    global _GRPC_RR
    with _GRPC_RR_LOCK:
        tgt = GRPC_TARGETS[_GRPC_RR % len(GRPC_TARGETS)]
        _GRPC_RR += 1
    return tgt


def get_stub():
    """获取 round-robin 分配的 target 的 stub（channel 复用）"""
    target = _rr_next_target()
    ch = _get_channel(target)
    return sam3_pb2_grpc.SAM3ServiceStub(ch), ch


def _err_json(code: int, reason: str, detail: str = "", http_status: int = 500):
    """统一错误 JSON 结构"""
    return JSONResponse(
        status_code=http_status,
        content={
            "status": "error",
            "error": {
                "code": code,
                "reason": reason,
                "detail": detail,
            },
        },
    )


def _mask_to_rle(data: bytes, width: int, height: int):
    """uint8 二值 mask bytes → COCO RLE dict（V10 输出格式）。
    无法编码时返回 None。
    """
    if not data or width <= 0 or height <= 0:
        return None
    try:
        import numpy as np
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


class InferJsonRequest(BaseModel):
    image_base64: str
    prompts: list[str]
    global_threshold: float = 0.05
    return_masks: bool = True


@app.get("/health")
def health():
    """
    健康检查。
    - gRPC 正常 → 200 (完整信息)
    - gRPC 繁忙（推理积压导致 Health RPC 超时）→ 200 busy（服务活着，不应触发重启）
    - gRPC 不可达（连接级失败）→ 503（monitor 判定不健康）
    """
    stub, channel = get_stub()
    try:
        resp = stub.Health(sam3_pb2.HealthRequest(), timeout=3)
        return {
            "status": resp.status,
            "model": resp.model,
            "lora": resp.lora,
            "device_id": resp.device_id,
            "uptime_s": resp.uptime_s,
            "total_requests": resp.total_requests,
            "error_requests": resp.error_requests,
        }
    except grpc.RpcError as e:
        code = e.code()
        if code == grpc.StatusCode.DEADLINE_EXCEEDED:
            # 推理繁忙：Health RPC 排队超时，但服务本身活着
            logger.warning("Health: gRPC busy (DEADLINE_EXCEEDED), returning 200 busy")
            return {"status": "ok", "busy": True,
                    "detail": "gRPC backend busy (inference backlog)"}
        logger.error("Health check failed: %s %s", code, e.details())
        return _err_json(2101, "internal error", f"gRPC backend unavailable: {code}", 503)
    except Exception as e:
        logger.error("Health check failed: %s", e)
        return _err_json(2101, "internal error", f"gRPC backend unavailable: {e}", 503)


@app.post("/infer")
async def infer(
    image: UploadFile = File(..., description="图片文件 (jpg/png)"),
    prompts: str = Form("", description="逗号分隔的类别名列表，例如: 钢轨,垫片,螺栓"),
    prompt_list: list[str] | None = Form(None, description="prompts 数组形式（可选）"),
    global_threshold: float = Form(0.05, description="全局阈值（预留，per-class 阈值走内部配置）"),
    return_masks: bool = Form(True, description="是否返回 mask（预留）"),
):
    """
    检测 + 分割：图片 + 文本提示 -> 目标框 + mask 列表。
    global_threshold / return_masks 参数接收但不使用（per-class 阈值走内部配置）。
    """
    image_bytes = await image.read()
    img_len = len(image_bytes)

    prompt_list = [p.strip() for p in prompts.split(",") if p.strip()]

    logger.info("Infer: image=%dB prompts=%s", img_len, prompt_list)
    if not image_bytes:
        logger.error("Infer: empty image")
        return _err_json(1002, "image is empty", "request file is empty", 400)

    if not prompt_list:
        logger.error("Infer: empty prompts")
        return _err_json(1003, "no valid prompts", "prompts field is empty", 400)

    # 纯转发：prompt 归一化/中英映射属业务逻辑，由 gRPC server 侧处理
    resp = await _call_grpc(image_bytes, prompt_list)
    if isinstance(resp, JSONResponse):
        return resp
    return _build_results(resp)


@app.post("/infer_json")
async def infer_json(req: InferJsonRequest):
    """JSON 推理接口：image_base64 + prompts 数组（对齐 V10）。"""
    try:
        image_bytes = base64.b64decode(req.image_base64)
    except Exception as e:
        logger.error("InferJson: invalid image_base64: %s", e)
        return _err_json(1001, "image decode failed", f"invalid image_base64: {e}", 400)

    prompt_list = [str(p).strip() for p in (req.prompts or []) if str(p).strip()]
    logger.info("InferJson: image=%dB prompts=%s", len(image_bytes), prompt_list)

    if not image_bytes:
        return _err_json(1002, "image is empty", "request image_base64 is empty", 400)
    if not prompt_list:
        return _err_json(1003, "no valid prompts", "prompts list is empty", 400)

    resp = await _call_grpc(image_bytes, prompt_list)
    if isinstance(resp, JSONResponse):
        return resp
    return _build_results(resp)


async def _call_grpc(image_bytes: bytes, prompt_list: list):
    """转发 gRPC，返回 DetectResponse 或错误 JSONResponse。"""
    stub, channel = get_stub()
    try:
        req = sam3_pb2.DetectRequest(
            image=image_bytes,
            prompts=prompt_list,
        )
        # v5: 用专用线程池（替代默认池），避免高并发时线程不够排队
        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(
            _GW_POOL, lambda: stub.Detect(req, timeout=GRPC_TIMEOUT)
        )
    except grpc.RpcError as e:
        logger.error("Infer: gRPC error: %s %s", e.code(), e.details())
        return _err_json(2002, "inference failed",
                         f"gRPC error: {e.code()} {e.details()}", 500)
    except Exception as e:
        logger.error("Infer: unknown error: %s", e)
        return _err_json(2101, "internal error", str(e), 500)

    # ---- 检查业务错误码 ----
    if resp.status != "ok" or resp.error.code != 0:
        code = resp.error.code if resp.error.code != 0 else 2101
        reason = resp.error.reason or resp.message or "unknown error"
        detail = resp.error.detail or ""
        logger.error("Infer: business error code=%d reason=%s detail=%s",
                     code, reason, detail)
        http_status = 400 if 1000 <= code < 2000 else 500
        return _err_json(code, reason, detail, http_status)
    return resp


def _build_results(resp):
    """gRPC DetectResponse → V10 格式 {"results": [{class, class_zh, score, box, mask_rle}], "infer_ms": ...}。

    v6.2：class_zh / mask_rle 由 gRPC 业务层填充（业务逻辑下沉），网关纯转发。
    老 gRPC server 未回填时兼容兜底：class_zh 回退英文原文，mask_rle 现场编码。
    """
    results = []
    for d in resp.detections:
        item = {
            "class": d.prompt,
            "class_zh": d.class_zh if d.class_zh else d.prompt,
            "score": round(d.score, 6),
            "box": [d.x1, d.y1, d.x2, d.y2],
        }
        if d.mask_rle:
            item["mask_rle"] = {
                "size": [d.mask_rle_h, d.mask_rle_w],
                "counts": d.mask_rle,
            }
        elif d.mask_data:
            item["mask_rle"] = _mask_to_rle(d.mask_data, d.mask_width, d.mask_height)
        results.append(item)

    cost_ms = resp.infer_ms
    logger.info("Infer OK: n=%d %dx%d infer=%.0fms",
                len(results), resp.image_width, resp.image_height, cost_ms)

    return {
        "results": results,
        "infer_ms": round(cost_ms, 2) if cost_ms else 0,
        "image_width": resp.image_width,
        "image_height": resp.image_height,
    }


# ---- 英文 prompt -> 中文显示名（v6.2 已下沉到 gRPC 业务层，此处仅保留兼容兜底） ----
# _EN2ZH 反查逻辑已移除；老 gRPC 未回填 class_zh 时回退英文原文（见 _build_results）


# ---- Gradio debug 前端控制 API (subprocess 启停) ----
import subprocess
import signal

_GRADIO_PROC = None
_GRADIO_LOCK = _th.Lock()
_GRADIO_SCRIPT = os.environ.get("SAM3_GRADIO_SCRIPT", os.path.join(_GW_DIR, "sam3_gradio_debug.py"))
_GRADIO_PORT = int(os.environ.get("SAM3_GRADIO_PORT", "6006"))
_GRADIO_LOG = "/var/log/sam3/sam3_gradio.log"
_GRADIO_PID_FILE = "/var/log/sam3/sam3_gradio.pid"


def _gradio_is_running():
    global _GRADIO_PROC
    if _GRADIO_PROC is not None:
        if _GRADIO_PROC.poll() is None:
            return True
        _GRADIO_PROC = None
    if os.path.exists(_GRADIO_PID_FILE):
        try:
            with open(_GRADIO_PID_FILE) as f:
                pid = int(f.read().strip())
            os.kill(pid, 0)
            return True
        except (ProcessLookupError, ValueError, IOError):
            pass
    return False


def _gradio_pid():
    global _GRADIO_PROC
    if _GRADIO_PROC is not None and _GRADIO_PROC.poll() is None:
        return _GRADIO_PROC.pid
    if os.path.exists(_GRADIO_PID_FILE):
        try:
            with open(_GRADIO_PID_FILE) as f:
                pid = int(f.read().strip())
            os.kill(pid, 0)
            return pid
        except (ProcessLookupError, ValueError, IOError):
            pass
    return None


@app.post("/v1/gradio/start")
async def gradio_start():
    with _GRADIO_LOCK:
        if _gradio_is_running():
            return {"status": "ok", "gradio": "already running",
                    "pid": _gradio_pid(), "port": _GRADIO_PORT,
                    "url": "http://0.0.0.0:%d" % _GRADIO_PORT}
        log_fd = open(_GRADIO_LOG, "a")
        global _GRADIO_PROC
        _GRADIO_PROC = subprocess.Popen(
            [sys.executable, _GRADIO_SCRIPT,
             "--port", str(_GRADIO_PORT),
             "--gateway", "http://localhost:%d" % int(os.environ.get("SAM3_HTTP_PORT", "8000"))],
            stdout=log_fd, stderr=log_fd,
            cwd=_GW_DIR, start_new_session=True)
        try:
            with open(_GRADIO_PID_FILE, "w") as f:
                f.write(str(_GRADIO_PROC.pid))
        except IOError:
            pass
        logger.info("Gradio started: pid=%d port=%d", _GRADIO_PROC.pid, _GRADIO_PORT)
        return {"status": "ok", "gradio": "started",
                "pid": _GRADIO_PROC.pid, "port": _GRADIO_PORT,
                "url": "http://0.0.0.0:%d" % _GRADIO_PORT}


@app.post("/v1/gradio/stop")
async def gradio_stop():
    with _GRADIO_LOCK:
        if not _gradio_is_running():
            return {"status": "ok", "gradio": "not running"}
        pid = _gradio_pid()
        killed = False
        global _GRADIO_PROC
        if _GRADIO_PROC is not None and _GRADIO_PROC.poll() is None:
            _GRADIO_PROC.terminate()
            try:
                _GRADIO_PROC.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _GRADIO_PROC.kill()
                _GRADIO_PROC.wait(timeout=3)
            killed = True
            _GRADIO_PROC = None
        elif pid is not None:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
                killed = True
            except ProcessLookupError:
                pass
        try:
            os.remove(_GRADIO_PID_FILE)
        except IOError:
            pass
        logger.info("Gradio stopped: pid=%s killed=%s", pid, killed)
        return {"status": "ok", "gradio": "stopped", "pid": pid}


@app.get("/v1/gradio/status")
async def gradio_status():
    running = _gradio_is_running()
    pid = _gradio_pid() if running else None
    return {"status": "ok", "running": running, "pid": pid,
            "port": _GRADIO_PORT, "script": _GRADIO_SCRIPT,
            "url": "http://0.0.0.0:%d" % _GRADIO_PORT if running else None}


if __name__ == "__main__":
    port = int(os.environ.get("SAM3_HTTP_PORT", str(_CFG.get("http_port", "8000"))))
    uvicorn.run(app, host="0.0.0.0", port=port, workers=1)
