"""
SAM3 Pipeline Parallelism for LoRA Fine-tuning (NPU)

移植自 sam3_train-master-pp/pp/sam3_pipeline.py，与 V10 server_code 的
SAM3Image.forward_grounding 调用序列逐段对齐（_encode_prompt → _run_encoder →
_run_decoder → _run_segmentation_heads → _compute_matching）。

流水线并行是**单进程多设备**：不走 torch.distributed，不与 DDP 叠加。
模型子模块按 stage 搬到不同 NPU，stage 边界用 .to() 传张量，
反向由自定义 autograd Function 把梯度搬回源设备。

Memory analysis (100% warmup, 64 prompts, fp32):

  _get_img_feats duplicates image features per prompt via x[img_ids].
  This is called twice: once in _encode_prompt, once in _run_encoder.
  Each call creates ~11GB at 64 prompts (4 FPN levels × 64 prompts).
  Total image-feature duplication: ~22GB — the dominant memory consumer.

  KEY INSIGHT: backbone is frozen. If we run backbone under torch.no_grad(),
  its output tensors don't require grad. This means:
    - img feat dup #1 (on NPU 0) is NOT part of the autograd graph → freed after transfer
    - img feat dup #2 (on NPU 1) is NOT part of the autograd graph → freed after _run_encoder
    - backbone intermediate activations are NOT saved → saves ~8GB on NPU 0
    - LoRA gradients still flow correctly (LoRA params have requires_grad=True)

  The geometry_encoder's LoRA output (prompt) DOES require grad and is kept
  for backward, but it's small (~0.1GB at 64 prompts).

Optimizations applied:
  1. torch.no_grad() for backbone forward → frees backbone activations (~8GB)
  2. Free backbone_out after _run_encoder when skip_seg=True → frees img feat dup #2 (~11GB)
  3. Skip segmentation_head module transfer when skip_seg=True → saves ~0.3GB weights
  4. torch.npu.empty_cache() between stages → reclaims fragmented memory
  5. Remove backbone_out from prev_encoder_out when skip_seg=True → avoids holding img feat dup #2

2-NPU split (optimized, encoder on NPU 0):
  NPU 0: backbone(no_grad, frozen) + _encode_prompt (LoRA geo) + _run_encoder (LoRA)
       weights  ~4.2GB  (backbone 3.4 + geo 0.3 + encoder 0.5)
       activations ~5GB  (geo LoRA + encoder LoRA backward + img feat dup #2 transient)
       img feat dup #1 freed after _encode_prompt
       img feat dup #2 freed after _run_encoder (when skip_seg=True)
       total ~10GB
  NPU 1: _run_decoder + seg heads + matching (LoRA)
       weights  ~1.2GB  (decoder 0.5 + heads 0.7)
       activations ~14GB  (decoder 10 + seg 3 + matcher 1)
       encoder_out received from NPU 0 (~20MB, negligible transfer)
       backbone_out received only when skip_seg=False (~11GB for seg heads)
       total ~16GB (skip_seg=True) or ~27GB (skip_seg=False with mask loss)

4-NPU split:
  NPU 0: backbone(no_grad, frozen)                       ~3.5GB
  NPU 1: _encode_prompt  → img feat dup #1 (freed after)  ~4GB
  NPU 2: _run_encoder     → img feat dup #2 (freed after)  ~5GB
  NPU 3: _run_decoder + loss                              ~10GB

Usage:
    pipeline = SAM3Pipeline(model, devices=[0, 1], skip_seg=False)
    # defaults: skip_seg=False, free_backbone_after_encoder=False（保守语义：
    #   segmentation_head 照常搬运并前向，_run_encoder 后不释放 backbone_out）
    # devices are normalized to 'npu:0', 'npu:1' internally
    # with ASCEND_RT_VISIBLE_DEVICES=0,4, logical 0→physical NPU 0, 1→physical NPU 4
    outputs = pipeline(input_batch)
    loss = loss_fn(outputs, targets)
    loss.backward()
    optimizer.step()
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class StageSpec:
    """One pipeline stage.

    Attributes:
        name: stage name for logging.
        forward_fn: method name on SAM3Pipeline to call.
        module_paths: submodule paths that live on this stage's device.
        is_frozen: detach output to stop backward (only for all-frozen stages).
        transfer_keys: context keys to pass to the next stage (empty = all).
        mem_estimate_gb: rough memory estimate at 64 prompts (for logging).
    """
    name: str
    forward_fn: str
    module_paths: List[str] = field(default_factory=list)
    is_frozen: bool = False
    transfer_keys: List[str] = field(default_factory=list)
    mem_estimate_gb: float = 0.0


def build_stage_specs(num_stages: int, skip_seg: bool = False) -> List[StageSpec]:
    """Return pipeline topology for 1, 2 or 4 NPUs.

    To add a new split, add an elif branch and implement _stage_* methods.
    """
    if num_stages == 1:
        return [
            StageSpec(name="full", forward_fn="_stage_full", mem_estimate_gb=40),
        ]

    if num_stages == 2:
        # Split AFTER _run_encoder (encoder on NPU 0, decoder on NPU 1).
        # Moving _run_encoder to Stage 0 reduces NPU 1 peak by ~3-5GB
        # (encoder activations + img feat dup #2 computation stay on NPU 0).
        # When skip_seg=True, backbone_out freed on NPU 0 after _run_encoder.
        # When skip_seg=False, backbone_out transferred to NPU 1 for seg heads.
        stage1_modules = [
            "transformer.decoder",
            "dot_prod_scoring",
            "transformer.decoder.bbox_embed",
            "matcher",
        ]
        if not skip_seg:
            stage1_modules.append("segmentation_head")

        stage0_transfer_keys = [
            "encoder_out", "prompt", "prompt_mask",
            "find_input", "find_target", "find_metadatas",
        ]
        if not skip_seg:
            stage0_transfer_keys.append("backbone_out")

        return [
            StageSpec(
                name="backbone_encode_prompt_encoder",
                forward_fn="_stage_backbone_encode_prompt_encoder",
                module_paths=[
                    "backbone",
                    "geometry_encoder",
                    "transformer.encoder",
                ],
                is_frozen=False,
                transfer_keys=stage0_transfer_keys,
                mem_estimate_gb=10,
            ),
            StageSpec(
                name="decoder_seg_loss",
                forward_fn="_stage_decoder_seg_loss",
                module_paths=stage1_modules,
                is_frozen=False,
                transfer_keys=["out"],
                mem_estimate_gb=14,
            ),
        ]

    if num_stages == 4:
        # Each _get_img_feats call gets its own NPU.
        stage3_modules = [
            "transformer.decoder",
            "dot_prod_scoring",
            "transformer.decoder.bbox_embed",
            "matcher",
        ]
        if not skip_seg:
            stage3_modules.append("segmentation_head")

        return [
            StageSpec(
                name="backbone",
                forward_fn="_stage_backbone",
                module_paths=["backbone"],
                is_frozen=True,  # all frozen, detach to stop backward
                transfer_keys=[
                    "backbone_out", "img_batch",
                    "find_input", "find_target", "find_metadatas",
                    "find_text_batch",
                ],
                mem_estimate_gb=3.5,
            ),
            StageSpec(
                name="encode_prompt",
                forward_fn="_stage_encode_prompt",
                module_paths=["geometry_encoder"],
                is_frozen=False,
                transfer_keys=[
                    "backbone_out", "prompt", "prompt_mask",
                    "find_input", "find_target", "find_metadatas",
                ],
                mem_estimate_gb=4,
            ),
            StageSpec(
                name="run_encoder",
                forward_fn="_stage_run_encoder",
                module_paths=["transformer.encoder"],
                is_frozen=False,
                transfer_keys=[
                    "encoder_out", "prompt", "prompt_mask",
                    "find_input", "find_target",
                ],
                mem_estimate_gb=5,
            ),
            StageSpec(
                name="decoder_loss",
                forward_fn="_stage_decoder_loss",
                module_paths=stage3_modules,
                is_frozen=False,
                transfer_keys=["out"],
                mem_estimate_gb=10,
            ),
        ]

    raise ValueError(
        f"Unsupported num_stages={num_stages}. Supported: 1, 2, 4. "
        f"Add more in build_stage_specs()."
    )


class SAM3Pipeline(nn.Module):
    """Pipeline parallelism wrapper for SAM3Image.

    Moves model submodules to assigned NPUs and executes forward in stages.
    Tensors transfer between NPUs at stage boundaries via .to().
    Gradients cross device boundaries through _CrossDeviceCopy (NPU's native
    CopyBackward does not propagate grads across physical devices).

    Memory optimizations:
    - Backbone runs under torch.no_grad() → frozen activations not saved
    - backbone_out (img feat dup) freed after _run_encoder when skip_seg
    - segmentation_head not moved to any NPU when skip_seg
    - torch.npu.empty_cache() between stages
    """

    @staticmethod
    def _normalize_device(dev) -> str:
        """Normalize device spec to 'npu:X' string.

        Accepts: 0, 1, "0", "1", "npu:0", "npu:1", "cuda:0", etc.
        NPU is the only target runtime; CUDA strings are converted.
        """
        s = str(dev)
        if s.startswith(("npu:", "cuda:")):
            return s.replace("cuda:", "npu:", 1)
        if s.isdigit():
            return f"npu:{s}"
        return s

    def __init__(
        self,
        model: nn.Module,
        devices: List[str],
        skip_seg: bool = False,
        free_backbone_after_encoder: bool = False,
        backbone_has_grad: bool = False,
    ):
        super().__init__()
        assert len(devices) in (1, 2, 4), \
            f"len(devices) must be 1, 2, or 4, got {len(devices)}"
        self.model = model
        self.devices = [self._normalize_device(d) for d in devices]
        self.skip_seg = skip_seg
        self.free_backbone_after_encoder = free_backbone_after_encoder
        self.backbone_has_grad = backbone_has_grad
        self.stages = build_stage_specs(len(self.devices), skip_seg=skip_seg)

        self._cur_stage_idx = 0
        self._move_modules_to_devices()
        self._move_caches_to_devices()
        self._print_memory_layout()

    # -- module management ------------------------------------------------

    def _get_module(self, path: str) -> nn.Module:
        obj = self.model
        for part in path.split("."):
            obj = getattr(obj, part)
        return obj

    def _move_modules_to_devices(self):
        for stage, device in zip(self.stages, self.devices):
            for path in stage.module_paths:
                try:
                    self._get_module(path).to(device)
                    logger.info(f"  {path} -> {device}")
                except AttributeError:
                    logger.warning(f"  {path} not found, skipping")

    def _move_caches_to_devices(self):
        """Move non-parameter tensor caches (not moved by .to()) to stage devices.

        The decoder's compilable_cord_cache and coord_cache are created in
        __init__ on device='npu' (defaults to npu:0).  Since they are plain
        attributes, Module.to() does not move them.  This method patches
        them to the decoder's assigned device.
        """
        for stage, device in zip(self.stages, self.devices):
            for path in stage.module_paths:
                try:
                    mod = self._get_module(path)
                except AttributeError:
                    continue
                # Decoder boxRPB coordinate caches
                cache = getattr(mod, "compilable_cord_cache", None)
                if cache is not None and isinstance(cache, tuple):
                    mod.compilable_cord_cache = tuple(
                        t.to(device) if isinstance(t, torch.Tensor) else t
                        for t in cache
                    )
                    logger.info(f"  {path}.compilable_cord_cache -> {device}")
                coord_cache = getattr(mod, "coord_cache", None)
                if coord_cache and isinstance(coord_cache, dict):
                    for k, v in list(coord_cache.items()):
                        if isinstance(v, tuple):
                            coord_cache[k] = tuple(
                                t.to(device) if isinstance(t, torch.Tensor) else t
                                for t in v
                            )
                    logger.info(f"  {path}.coord_cache -> {device}")

    def _print_memory_layout(self):
        logger.info(f"SAM3Pipeline: {len(self.devices)} stages, skip_seg={self.skip_seg}, "
                     f"free_backbone_after_encoder={self.free_backbone_after_encoder}, "
                     f"backbone_has_grad={self.backbone_has_grad}")
        for i, (stage, dev) in enumerate(zip(self.stages, self.devices)):
            logger.info(
                f"  Stage {i}: {stage.name:30s} | {dev} | "
                f"~{stage.mem_estimate_gb}GB | "
                f"{'frozen' if stage.is_frozen else 'LoRA'} | "
                f"modules: {stage.module_paths}"
            )

    # -- transfer utilities ----------------------------------------------

    class _CrossDeviceCopy(torch.autograd.Function):
        """Custom autograd Function for cross-device tensor transfers.

        NPU's native .to(device) CopyBackward does NOT propagate gradients
        across physical devices. This wrapper manually copies the gradient
        back to the source device so autograd can continue.
        """
        @staticmethod
        def forward(ctx, x, device):
            ctx.source_device = x.device
            return x.to(device)

        @staticmethod
        def backward(ctx, grad_output):
            if grad_output is None:
                return None, None
            return grad_output.to(ctx.source_device), None

    @staticmethod
    def _needs_cross_device_copy(tensor: torch.Tensor, device: str) -> bool:
        """True if tensor requires grad and must move to a different physical device."""
        if not tensor.requires_grad:
            return False
        target = torch.device(device)
        src = tensor.device
        if src.type != target.type:
            return True  # e.g. cpu -> npu
        if src.index is not None and target.index is not None and src.index != target.index:
            return True  # e.g. npu:0 -> npu:4
        return False

    @staticmethod
    def _transfer(obj: Any, device: str) -> Any:
        if isinstance(obj, torch.Tensor):
            if SAM3Pipeline._needs_cross_device_copy(obj, device):
                return SAM3Pipeline._CrossDeviceCopy.apply(obj, device)
            return obj.to(device)
        if isinstance(obj, dict):
            return {k: SAM3Pipeline._transfer(v, device) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(SAM3Pipeline._transfer(v, device) for v in obj)
        if hasattr(obj, '__dict__'):
            for k, v in list(obj.__dict__.items()):
                if isinstance(v, torch.Tensor):
                    setattr(obj, k, v.to(device))
                elif isinstance(v, (dict, list, tuple)):
                    setattr(obj, k, SAM3Pipeline._transfer(v, device))
            return obj
        return obj

    @staticmethod
    def _detach(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach()
        if isinstance(obj, dict):
            return {k: SAM3Pipeline._detach(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(SAM3Pipeline._detach(v) for v in obj)
        return obj

    @staticmethod
    def _filter_keys(d: Dict, keys: List[str]) -> Dict:
        if not keys:
            return d
        return {k: v for k, v in d.items() if k in keys}

    @staticmethod
    def _empty_cache(device: str):
        try:
            if device.startswith("npu"):
                torch.npu.empty_cache()
            elif device.startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _device_memory_gb(device: str) -> float:
        try:
            if device.startswith("npu"):
                return torch.npu.memory_allocated() / 1e9
            elif device.startswith("cuda"):
                return torch.cuda.memory_allocated(device) / 1e9
        except Exception:
            pass
        return -1

    # -- forward ----------------------------------------------------------

    def forward(self, input_batch) -> Any:
        logger.debug(
            f"[pipeline] forward devices={self.devices} "
            f"stages={[s.name for s in self.stages]}"
        )
        if len(self.devices) == 1:
            return self._stage_full({"input": input_batch})["out"]

        ctx: Dict[str, Any] = {"input": input_batch}

        for i, stage in enumerate(self.stages):
            self._cur_stage_idx = i
            ctx = self._transfer(ctx, self.devices[i])

            mem_before = self._device_memory_gb(self.devices[i])
            ctx = getattr(self, stage.forward_fn)(ctx)
            mem_after = self._device_memory_gb(self.devices[i])

            if stage.is_frozen:
                ctx = self._detach(ctx)

            ctx = self._filter_keys(ctx, stage.transfer_keys)

            logger.info(
                f"Stage {i} '{stage.name}' done on {self.devices[i]} | "
                f"mem: {mem_before:.1f}GB -> {mem_after:.1f}GB"
            )

            # Free memory on this device before moving to next stage.
            # The transferred tensors are now on the next device; originals
            # that aren't part of the autograd graph can be reclaimed.
            if i < len(self.stages) - 1:
                self._empty_cache(self.devices[i])

        return ctx.get("out")

    # -- helpers ----------------------------------------------------------

    def _cur_device(self) -> str:
        return self.devices[self._cur_stage_idx]

    def _build_geometric_prompt(self, find_input):
        from sam3.model.geometry_encoders import Prompt
        return Prompt(
            box_embeddings=find_input.input_boxes,
            box_mask=find_input.input_boxes_mask,
            box_labels=find_input.input_boxes_label,
        )

    def _wrap_sam3output(self, out: Dict) -> Any:
        """Wrap raw output dict in SAM3Output for training loop compatibility."""
        try:
            from sam3.model.model_misc import SAM3Output
            prev = SAM3Output(iter_mode=SAM3Output.IterMode.LAST_STEP_PER_STAGE)
            prev.append([out])
            return prev
        except ImportError:
            return out

    def _free_backbone_out(self, backbone_out: Optional[Dict], ctx: Dict) -> Dict:
        """Delete backbone_out reference and empty cache to reclaim ~11GB."""
        del backbone_out
        keys_to_drop = [k for k in ctx if "backbone" in k.lower()]
        for k in keys_to_drop:
            del ctx[k]
        self._empty_cache(self._cur_device())
        logger.info(f"  freed backbone_out on {self._cur_device()} "
                     f"(~{self._device_memory_gb(self._cur_device()):.1f}GB after)")
        return ctx

    # ==================================================================
    # 1-NPU: full forward
    # ==================================================================

    def _stage_full(self, ctx: Dict) -> Dict:
        ctx["out"] = self.model(ctx["input"])
        return ctx

    # ==================================================================
    # 2-NPU stages
    # ==================================================================

    def _stage_backbone_encode_prompt_encoder(self, ctx: Dict) -> Dict:
        """2-NPU Stage 0: backbone (no_grad) + _encode_prompt + _run_encoder.

        Encoder moved here from Stage 1 to reduce NPU 1 peak.
        Backbone under no_grad → img feat dups don't require grad.
        _encode_prompt produces prompt with requires_grad=True (LoRA geo).
        _run_encoder produces encoder_out with requires_grad=True (LoRA encoder).

        When skip_seg=True: free backbone_out after _run_encoder (~11GB saved).
        When skip_seg=False: keep backbone_out for seg heads on NPU 1.
        """
        m = self.model
        m._device = torch.device(self._cur_device())
        inp = ctx["input"]

        # backbone_has_grad=True (vision LoRA enabled): run backbone under
        # autograd so LoRA params inside the backbone receive gradients.
        # backbone_has_grad=False (backbone fully frozen): no_grad saves the
        # ~8GB backbone activations that would otherwise be kept for backward.
        if self.backbone_has_grad:
            backbone_out = {"img_batch_all_stages": inp.img_batch}
            backbone_out.update(m.backbone.forward_image(inp.img_batch))
            backbone_out.update(
                m.backbone.forward_text(inp.find_text_batch, device=self._cur_device())
            )
        else:
            with torch.no_grad():
                backbone_out = {"img_batch_all_stages": inp.img_batch}
                backbone_out.update(m.backbone.forward_image(inp.img_batch))
                backbone_out.update(
                    m.backbone.forward_text(inp.find_text_batch, device=self._cur_device())
                )

        find_input = inp.find_inputs[0]
        find_target = inp.find_targets[0]
        find_metadatas = inp.find_metadatas[0] if inp.find_metadatas else None

        prompt, prompt_mask, backbone_out = m._encode_prompt(
            backbone_out=backbone_out,
            find_input=find_input,
            geometric_prompt=self._build_geometric_prompt(find_input),
        )

        # _run_encoder: DETR encoder (image feature duplication #2)
        backbone_out, encoder_out, _ = m._run_encoder(
            backbone_out=backbone_out,
            find_input=find_input,
            prompt=prompt,
            prompt_mask=prompt_mask,
        )

        # Free backbone_out when seg heads are skipped (saves ~11GB).
        # When skip_seg=False, keep it for Stage 1's seg heads.
        if self.skip_seg:
            del backbone_out
            self._empty_cache(self._cur_device())
            logger.info("  freed backbone_out after _run_encoder (skip_seg=True)")
            backbone_out = None

        ctx.update(
            backbone_out=backbone_out,
            encoder_out=encoder_out,
            prompt=prompt,
            prompt_mask=prompt_mask,
            find_input=find_input,
            find_target=find_target,
            find_metadatas=find_metadatas,
        )
        return ctx

    def _stage_decoder_seg_loss(self, ctx: Dict) -> Dict:
        """2-NPU Stage 1: _run_decoder + seg heads + matching (LoRA).

        Receives encoder_out from Stage 0 (small, ~20MB).
        When skip_seg=False, also receives backbone_out (~11GB) for seg heads.
        """
        m = self.model
        device = self._cur_device()
        m._device = torch.device(device)

        encoder_out = self._transfer(ctx["encoder_out"], device)
        find_input = self._transfer(ctx["find_input"], device)
        find_target = self._transfer(ctx["find_target"], device)
        prompt = self._transfer(ctx["prompt"], device)
        prompt_mask = self._transfer(ctx["prompt_mask"], device)

        backbone_out = None
        if not self.skip_seg and "backbone_out" in ctx and ctx["backbone_out"] is not None:
            backbone_out = self._transfer(ctx["backbone_out"], device)

        prev_encoder_out = {"encoder_out": encoder_out}
        if backbone_out is not None:
            prev_encoder_out["backbone_out"] = backbone_out

        out = {
            "encoder_hidden_states": encoder_out["encoder_hidden_states"],
            "prev_encoder_out": prev_encoder_out,
        }
        out, hs = m._run_decoder(
            memory=encoder_out["encoder_hidden_states"],
            pos_embed=encoder_out["pos_embed"],
            src_mask=encoder_out["padding_mask"],
            out=out,
            prompt=prompt,
            prompt_mask=prompt_mask,
            encoder_out=encoder_out,
        )

        if not self.skip_seg and backbone_out is not None:
            seg_img_ids = find_input.img_ids
            if "id_mapping" in backbone_out and backbone_out["id_mapping"] is not None:
                seg_img_ids = backbone_out["id_mapping"][seg_img_ids]
            m._run_segmentation_heads(
                out=out,
                backbone_out=backbone_out,
                img_ids=seg_img_ids,
                vis_feat_sizes=encoder_out["vis_feat_sizes"],
                encoder_hidden_states=out["encoder_hidden_states"],
                prompt=prompt,
                prompt_mask=prompt_mask,
                hs=hs,
            )

        m._compute_matching(out, m.back_convert(find_target))

        # When skip_seg=true, seg heads are not called so pred_masks is missing.
        # Masks loss asserts pred_masks in outputs (loss_fns.py) even though
        # targets["masks"] is None (returns zero loss). Add a dummy on correct device.
        if self.skip_seg and "pred_masks" not in out:
            out["pred_masks"] = torch.tensor(0.0, device=device)
            logger.debug("[pipeline] skip_seg=True → added dummy pred_masks on %s", device)

        ctx["out"] = self._wrap_sam3output(out)
        return ctx

    # ==================================================================
    # 4-NPU stages
    # ==================================================================

    def _stage_backbone(self, ctx: Dict) -> Dict:
        """4-NPU Stage 0: image encoder + text encoder (frozen, no_grad).

        Runs under torch.no_grad() to avoid saving backbone activations.
        Output is detached (is_frozen=True) to stop the autograd graph here.
        NOTE: with LoRA on the vision backbone this stage cannot be frozen —
        use the 2-NPU split (backbone_has_grad=True) instead.
        """
        m = self.model
        inp = ctx["input"]
        with torch.no_grad():
            backbone_out = {"img_batch_all_stages": inp.img_batch}
            backbone_out.update(m.backbone.forward_image(inp.img_batch))
            backbone_out.update(
                m.backbone.forward_text(inp.find_text_batch, device=self._cur_device())
            )
        ctx.update(
            backbone_out=backbone_out,
            find_input=inp.find_inputs[0],
            find_target=inp.find_targets[0],
            find_metadatas=inp.find_metadatas[0] if inp.find_metadatas else None,
            find_text_batch=inp.find_text_batch,
            img_batch=inp.img_batch,
        )
        return ctx

    def _stage_encode_prompt(self, ctx: Dict) -> Dict:
        """4-NPU Stage 1: geometry encoder + text indexing (LoRA geo).

        Image feature duplication #1 here. Since backbone output was produced
        under no_grad (and detached by is_frozen=True), img feat dup #1
        doesn't require grad and can be freed after this stage.
        """
        m = self.model
        prompt, prompt_mask, backbone_out = m._encode_prompt(
            backbone_out=ctx["backbone_out"],
            find_input=ctx["find_input"],
            geometric_prompt=self._build_geometric_prompt(ctx["find_input"]),
        )
        ctx.update(backbone_out=backbone_out, prompt=prompt, prompt_mask=prompt_mask)
        return ctx

    def _stage_run_encoder(self, ctx: Dict) -> Dict:
        """4-NPU Stage 2: DETR encoder (LoRA).

        Image feature duplication #2 here. Freed after _run_encoder
        since it doesn't require grad (backbone was no_grad + detached).
        """
        m = self.model
        backbone_out, encoder_out, _ = m._run_encoder(
            backbone_out=ctx["backbone_out"],
            find_input=ctx["find_input"],
            prompt=ctx["prompt"],
            prompt_mask=ctx["prompt_mask"],
        )
        # Free backbone_out (img feat dup #2) — not needed for backward.
        if self.free_backbone_after_encoder:
            del backbone_out
            ctx.pop("backbone_out", None)
            self._empty_cache(self._cur_device())
        ctx.update(encoder_out=encoder_out)
        return ctx

    def _stage_decoder_loss(self, ctx: Dict) -> Dict:
        """4-NPU Stage 3: DETR decoder + heads + matching (LoRA)."""
        m = self.model
        encoder_out = ctx["encoder_out"]
        prompt = ctx["prompt"]
        prompt_mask = ctx["prompt_mask"]
        find_target = ctx["find_target"]

        out = {
            "encoder_hidden_states": encoder_out["encoder_hidden_states"],
            "prev_encoder_out": {"encoder_out": encoder_out},
        }
        out, hs = m._run_decoder(
            memory=encoder_out["encoder_hidden_states"],
            pos_embed=encoder_out["pos_embed"],
            src_mask=encoder_out["padding_mask"],
            out=out,
            prompt=prompt,
            prompt_mask=prompt_mask,
            encoder_out=encoder_out,
        )
        if not self.skip_seg:
            logger.warning(
                "[pipeline] 4-stage split does not run segmentation heads; "
                "skip_seg=False has no effect here (no mask loss)."
            )
        m._compute_matching(out, m.back_convert(find_target))
        ctx["out"] = self._wrap_sam3output(out)
        return ctx

    # ==================================================================
    # API for training script
    # ==================================================================

    def get_lora_parameters(self) -> List[nn.Parameter]:
        """All LoRA params across all devices — pass to optimizer."""
        return [p for _, p in self.model.named_parameters() if p.requires_grad]

    def get_device_for_module(self, module_path: str) -> str:
        for stage, device in zip(self.stages, self.devices):
            if module_path in stage.module_paths:
                return device
        return self.devices[0]
