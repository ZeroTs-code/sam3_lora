"""Negative FindQuery sampling for SAM3 LoRA training.

Aligns with official SAM3 COCO_FROM_JSON(include_negatives=True):
absent categories become queries with object_ids_output=[] so presence_loss
sees real "not present" targets. Without these, presence_loss only sees positives.

T1 (2026-08-25): confuse-first negatives — absent peers of present classes are
forced into the K slots before random/global fill. always_priority is optional
fill, not the main driver (default boost 1.0 = off).

Sharded samples (same file_name, split image_ids) use build_file_present_classes
so negatives exclude classes present on any shard of the same physical image.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import yaml


def norm_class_name(name: str) -> str:
    return str(name).strip().lower()


def load_hard_negative_groups(path: str | Path | None) -> list[list[str]]:
    """Load groups from YAML. Returns list of peer lists (normalized names)."""
    if path is None:
        return []
    p = Path(path)
    if not p.is_file():
        return []
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw = data.get("groups") or {}
    groups: list[list[str]] = []
    if isinstance(raw, dict):
        for _key, members in raw.items():
            if isinstance(members, list) and members:
                groups.append([norm_class_name(x) for x in members if str(x).strip()])
    elif isinstance(raw, list):
        for members in raw:
            if isinstance(members, list) and members:
                groups.append([norm_class_name(x) for x in members if str(x).strip()])
    return groups


def load_always_priority_negatives(path: str | Path | None) -> set[str]:
    """Load global priority absent-class names (normalized)."""
    if path is None:
        return set()
    p = Path(path)
    if not p.is_file():
        return set()
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw = data.get("always_priority")
    if raw is None:
        raw = data.get("priority") or data.get("list") or []
    if not isinstance(raw, list):
        return set()
    return {norm_class_name(x) for x in raw if str(x).strip()}


def load_exclude_from_negatives(path: str | Path | None) -> set[str]:
    """Load classes that must never be sampled as absent/negative queries."""
    if path is None:
        return set()
    p = Path(path)
    if not p.is_file():
        return set()
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw = data.get("exclude_from_negatives")
    if raw is None:
        raw = data.get("exclude") or data.get("list") or []
    if not isinstance(raw, list):
        return set()
    return {norm_class_name(x) for x in raw if str(x).strip()}


def build_file_present_classes(
    *,
    images_by_id: dict[int, dict],
    img_to_anns: dict[int, list],
    categories: dict[int, str],
) -> dict[str, set[str]]:
    """Union of present classes per file_name (all shard samples of the same physical image).

    Sharded COCO rows reuse file_name but split annotations across image_ids; negative
    sampling must exclude classes present anywhere on that file, not only this shard.
    """
    from collections import defaultdict

    out: dict[str, set[str]] = defaultdict(set)
    for img_id, anns in img_to_anns.items():
        img_info = images_by_id.get(int(img_id))
        if not img_info:
            continue
        fname = str(img_info.get("file_name") or "").strip()
        if not fname:
            continue
        for ann in anns:
            cat = categories.get(int(ann.get("category_id", 0)))
            if cat and str(cat).strip():
                out[fname].add(norm_class_name(cat))
    return dict(out)


def build_hard_neg_peer_map(groups: list[list[str]]) -> dict[str, set[str]]:
    peers: dict[str, set[str]] = {}
    for members in groups:
        s = set(members)
        for name in s:
            peers.setdefault(name, set()).update(s - {name})
    return peers


def confuse_absent_peers(
    *,
    present_class_names: set[str],
    all_class_names: set[str],
    hard_neg_peers: dict[str, set[str]] | None,
    exclude_from_negatives: set[str] | None = None,
) -> list[str]:
    """Absent classes that share a confuse-group with at least one present class."""
    present = {norm_class_name(x) for x in present_class_names}
    all_names = {norm_class_name(x) for x in all_class_names}
    exclude = {norm_class_name(x) for x in (exclude_from_negatives or set())}
    peers = hard_neg_peers or {}
    absent = all_names - present - exclude
    forced = [name for name in sorted(absent) if peers.get(name, set()) & present]
    return forced


def _weighted_sample_without_replacement(
    items: list[str],
    weights: list[float],
    k: int,
    rng: random.Random,
) -> list[str]:
    chosen: list[str] = []
    pool = list(items)
    w = list(weights)
    k = min(int(k), len(pool))
    for _ in range(k):
        total = sum(w)
        if total <= 0 or not pool:
            break
        r = rng.random() * total
        cum = 0.0
        idx = len(pool) - 1
        for i, wi in enumerate(w):
            cum += wi
            if r <= cum:
                idx = i
                break
        chosen.append(pool.pop(idx))
        w.pop(idx)
    return chosen


def sample_negative_class_names(
    *,
    all_class_names: set[str],
    present_class_names: set[str],
    num_negatives: int,
    hard_neg_peers: dict[str, set[str]] | None = None,
    hard_negative_boost: float = 5.0,
    always_priority: set[str] | None = None,
    always_priority_boost: float = 1.0,
    exclude_from_negatives: set[str] | None = None,
    rng: random.Random | None = None,
    force_confuse_peers: bool = True,
) -> list[str]:
    """Sample absent classes as negative queries (object_ids=[]).

    T1 protocol:
    1) Force confuse peers of present classes (up to K).
    2) Fill remaining slots with weighted sample (hard_neg boost, optional always_priority).

    Weight multipliers (stackable) for fill slots:
    - hard_neg: absent class shares a confuse-group with any present class
    - always_priority: absent class is on the global list (boost=1.0 means off)

    exclude_from_negatives: never sampled as negatives (positives unaffected).
    """
    if num_negatives <= 0:
        return []
    rng = rng or random.Random()
    present = {norm_class_name(x) for x in present_class_names}
    all_names = {norm_class_name(x) for x in all_class_names}
    exclude = {norm_class_name(x) for x in (exclude_from_negatives or set())}
    absent = sorted(all_names - present - exclude)
    if not absent:
        return []

    peers = hard_neg_peers or {}
    priority = {norm_class_name(x) for x in (always_priority or set())}
    hard_boost = max(1.0, float(hard_negative_boost))
    prio_boost = max(1.0, float(always_priority_boost))

    chosen: list[str] = []
    if force_confuse_peers:
        forced = confuse_absent_peers(
            present_class_names=present,
            all_class_names=all_names,
            hard_neg_peers=peers,
            exclude_from_negatives=exclude,
        )
        rng.shuffle(forced)
        for name in forced:
            if len(chosen) >= int(num_negatives):
                break
            chosen.append(name)

    remain_n = int(num_negatives) - len(chosen)
    if remain_n <= 0:
        return chosen[: int(num_negatives)]

    pool = [n for n in absent if n not in set(chosen)]
    if not pool:
        return chosen

    weights: list[float] = []
    for name in pool:
        w = 1.0
        if peers.get(name, set()) & present:
            w *= hard_boost
        if name in priority:
            w *= prio_boost
        weights.append(w)

    chosen.extend(_weighted_sample_without_replacement(pool, weights, remain_n, rng))
    return chosen[: int(num_negatives)]


def resolve_neg_query_count(
    *,
    n_positive: int,
    num_negatives_per_image: int,
    long_list_target_queries: int = 0,
    max_queries_per_image: int = 48,
    n_absent: int,
) -> int:
    """How many negative queries to attach (positive queries always retained).

    num_negatives_per_image < 0 means take all absent classes (capped by max_queries).
    """
    cap = max(0, int(max_queries_per_image) - int(n_positive))
    if int(num_negatives_per_image) < 0:
        return max(0, min(cap, int(n_absent)))
    n_neg = max(0, int(num_negatives_per_image))
    target = int(long_list_target_queries or 0)
    if target > 0:
        n_neg = max(n_neg, target - int(n_positive))
    return max(0, min(n_neg, cap, int(n_absent)))


def parse_negatives_config(training_cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Read training.* knobs. Defaults follow T1 (confuse-first, prio boost off)."""
    t = training_cfg or {}
    return {
        "include_negatives": bool(t.get("include_negatives", True)),
        "include_negatives_on_val": bool(t.get("include_negatives_on_val", True)),
        "num_negatives_per_image": int(t.get("num_negatives_per_image", 3)),
        "hard_negative_boost": float(t.get("hard_negative_boost", 5.0)),
        "always_priority_boost": float(t.get("always_priority_boost", 1.0)),
        "long_list_target_queries": int(t.get("long_list_target_queries", 0)),
        "max_queries_per_image": int(t.get("max_queries_per_image", 48)),
        "hard_negative_groups": t.get("hard_negative_groups"),
        "always_priority_negatives": t.get("always_priority_negatives"),
        "exclude_from_negatives": t.get("exclude_from_negatives"),
        "force_confuse_peers": bool(t.get("force_confuse_peers", True)),
        "forbid_loss_weight": float(t.get("forbid_loss_weight", 10.0)),
        "forbid_iou_threshold": float(t.get("forbid_iou_threshold", 0.5)),
        "forbid_score_threshold": float(t.get("forbid_score_threshold", 0.15)),
    }
