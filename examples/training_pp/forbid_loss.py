"""Forbid-region loss for confusable-class negatives (T2).

When querying an absent class (e.g. paint) while a peer is present (oil can),
penalize high-score predicted boxes that overlap the peer GT boxes.
This targets cross-class false positives that image-level presence alone
does not supervise.
"""

from __future__ import annotations

from typing import Any

import torch


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """boxes: [..., 4] cx,cy,w,h → x1,y1,x2,y2 (same normalization)."""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dim=-1)


def pairwise_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a: [N,4], b: [M,4] → [N,M] IoU."""
    if a.numel() == 0 or b.numel() == 0:
        return a.new_zeros((a.shape[0], b.shape[0]))
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-6)


def forbid_loss_one_query(
    pred_logits: torch.Tensor,
    pred_boxes_cxcywh: torch.Tensor,
    forbid_boxes_cxcywh: torch.Tensor,
    *,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.15,
) -> torch.Tensor | None:
    """Return scalar loss or None if nothing to penalize.

    pred_logits: [Q] or [Q,1] raw scores (sigmoid applied here).
    pred_boxes / forbid_boxes: cxcywh normalized.
    """
    if forbid_boxes_cxcywh is None or forbid_boxes_cxcywh.numel() == 0:
        return None
    if pred_boxes_cxcywh is None or pred_boxes_cxcywh.numel() == 0:
        return None

    logits = pred_logits
    if logits.ndim == 2:
        logits = logits.squeeze(-1)
    scores = logits.sigmoid()
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes_cxcywh)
    forbid_xyxy = box_cxcywh_to_xyxy(forbid_boxes_cxcywh.to(pred_xyxy.device, pred_xyxy.dtype))
    ious = pairwise_iou_xyxy(pred_xyxy, forbid_xyxy)
    max_iou, _ = ious.max(dim=1)
    hit = (max_iou >= float(iou_threshold)) & (scores >= float(score_threshold))
    if not hit.any():
        # Soft push: still penalize best-overlapping mid scores lightly
        soft = scores * max_iou
        if soft.numel() == 0:
            return None
        return soft.mean()
    return scores[hit].mean()


def collect_query_forbid_boxes(input_batch: Any) -> list[torch.Tensor | None]:
    """Extract per-query forbid boxes from batched datapoint if present.

    Tries common layouts from sam3 collate; returns one entry per find target/query.
    """
    queries = getattr(input_batch, "find_queries", None)
    if queries is None:
        return []

    # Possible shapes: flat list, or list-of-lists (batch × queries)
    flat: list[Any] = []
    if isinstance(queries, (list, tuple)):
        if queries and isinstance(queries[0], (list, tuple)):
            for row in queries:
                flat.extend(list(row))
        else:
            flat = list(queries)
    else:
        return []

    out: list[torch.Tensor | None] = []
    for q in flat:
        boxes = getattr(q, "forbid_boxes_cxcywh", None)
        if boxes is None:
            meta = getattr(q, "inference_metadata", None)
            boxes = getattr(meta, "forbid_boxes_cxcywh", None) if meta is not None else None
        if boxes is None:
            out.append(None)
            continue
        if not isinstance(boxes, torch.Tensor):
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
        out.append(boxes)
    return out


def compute_forbid_loss(
    outputs_list: Any,
    input_batch: Any,
    *,
    weight: float = 10.0,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.15,
) -> torch.Tensor | None:
    """Sum forbid losses over queries that carry forbid_boxes_cxcywh.

    Best-effort alignment: zip flat queries with stage-0 outputs when lengths match.
    """
    if weight <= 0:
        return None
    forbid_list = collect_query_forbid_boxes(input_batch)
    if not forbid_list or all(b is None for b in forbid_list):
        return None

    # Unwrap SAM3Output → list of per-query dicts when possible
    stage0: list[dict] = []
    try:
        from sam3.model.model_misc import SAM3Output  # type: ignore

        with SAM3Output.iteration_mode(
            outputs_list, iter_mode=SAM3Output.IterMode.ALL_STEPS_PER_STAGE
        ) as outputs_iter:
            # outputs_iter yields stages; take first stage's list of query outputs
            for stage_outputs in outputs_iter:
                if isinstance(stage_outputs, (list, tuple)):
                    stage0 = list(stage_outputs)
                elif isinstance(stage_outputs, dict):
                    stage0 = [stage_outputs]
                break
    except Exception:
        if isinstance(outputs_list, (list, tuple)):
            stage0 = [x for x in outputs_list if isinstance(x, dict)]
        elif isinstance(outputs_list, dict):
            stage0 = [outputs_list]

    if not stage0:
        return None

    losses: list[torch.Tensor] = []
    n = min(len(forbid_list), len(stage0))
    for i in range(n):
        forbid = forbid_list[i]
        if forbid is None or forbid.numel() == 0:
            continue
        out = stage0[i]
        if not isinstance(out, dict):
            continue
        logits = out.get("pred_logits")
        boxes = out.get("pred_boxes")
        if logits is None or boxes is None:
            continue
        li = forbid_loss_one_query(
            logits,
            boxes,
            forbid,
            iou_threshold=iou_threshold,
            score_threshold=score_threshold,
        )
        if li is not None:
            losses.append(li)

    if not losses:
        return None
    return float(weight) * torch.stack(losses).mean()
