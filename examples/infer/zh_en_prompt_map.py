#!/usr/bin/env python3
"""中文机具名 → SAM3 英文 prompt。

验证评测把 COCO ``categories[].name`` 直接发给 SAM3。现有 ``golden/valid``
标注是英文；新给的中文验证集必须先转成英文，否则模型几乎检不到。

映射来源（后者覆盖前者冲突时发出警告，但保留先写入的英文）：
  1. ``translation.yaml``        英文 → 中文（评测展示/负类池主表）
  2. ``configs/tool_name_mapping.yaml`` 的 ``mappings``
  3. 同上 ``cn_aliases``：中文别名 → 规范中文名 → 英文

一对多（同一中文对应多个英文，如「敞口小桶」）取 **translation.yaml 中先出现的英文**。
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent  # 包根（examples/infer 的上两级）
DEFAULT_TRANSLATION = ROOT / "examples" / "configs" / "translation.yaml"
DEFAULT_TOOL_MAPPING = ROOT / "examples" / "configs" / "tool_name_mapping.yaml"


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in str(text))


def _norm_zh(name: str) -> str:
    return str(name).strip()


def _norm_en(name: str) -> str:
    return str(name).strip().lower()


def _load_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return raw if isinstance(raw, dict) else {}


def build_zh_to_en(
    translation_path: Path | None = None,
    tool_mapping_path: Path | None = None,
) -> dict:
    """返回 {中文名: 英文 prompt}，以及冲突/别名元信息。"""
    trans_path = Path(translation_path) if translation_path else DEFAULT_TRANSLATION
    map_path = Path(tool_mapping_path) if tool_mapping_path else DEFAULT_TOOL_MAPPING

    zh_to_en: dict[str, str] = {}
    conflicts: list[dict[str, str]] = []
    sources: dict[str, str] = {}

    def put(zh: str, en: str, source: str) -> None:
        z = _norm_zh(zh)
        e = _norm_en(en)
        if not z or not e:
            return
        old = zh_to_en.get(z)
        if old and old != e:
            conflicts.append({"zh": z, "keep": old, "ignored": e, "source": source})
            return
        if z not in zh_to_en:
            zh_to_en[z] = e
            sources[z] = source

    trans = _load_yaml(trans_path)
    for en, zh in trans.items():
        if str(en).startswith("_"):
            continue
        put(str(zh), str(en), "translation.yaml")

    tool = _load_yaml(map_path)
    mappings = tool.get("mappings") or {}
    if isinstance(mappings, dict):
        for en, zh in mappings.items():
            if str(en).startswith("_"):
                continue
            put(str(zh), str(en), "tool_name_mapping.mappings")

    aliases = tool.get("cn_aliases") or {}
    alias_hits: list[dict[str, str]] = []
    if isinstance(aliases, dict):
        for alias, canonical in aliases.items():
            z_alias = _norm_zh(alias)
            z_can = _norm_zh(canonical)
            en = zh_to_en.get(z_can)
            if not z_alias:
                continue
            if en:
                put(z_alias, en, "tool_name_mapping.cn_aliases")
                alias_hits.append({"alias": z_alias, "canonical": z_can, "en": en})

    skip = set()
    skip_raw = tool.get("skip_plan_names") or []
    if isinstance(skip_raw, list):
        skip = {_norm_zh(x) for x in skip_raw if str(x).strip()}

    return {
        "zh_to_en": zh_to_en,
        "conflicts": conflicts,
        "sources": sources,
        "alias_hits": alias_hits,
        "skip_plan_names": sorted(skip),
        "translation_path": str(trans_path),
        "tool_mapping_path": str(map_path),
    }


def lookup_en(name: str, zh_to_en: dict[str, str]) -> str | None:
    """英文原样返回；中文查表。"""
    raw = str(name).strip()
    if not raw:
        return None
    if not has_cjk(raw):
        return _norm_en(raw)
    return zh_to_en.get(_norm_zh(raw))


def map_coco_categories(
    categories: dict[int, str],
    zh_to_en: dict[str, str],
    *,
    mode: str = "auto",
) -> tuple[dict[int, str], dict]:
    """把 COCO 类名转成英文 prompt。

    mode:
      off   不转换
      auto  出现中文才转；有未映射中文则报错
      on    强制转换；未映射中文报错
    """
    mode = str(mode or "auto").strip().lower()
    info: dict = {
        "mode": mode,
        "mapped": [],
        "already_en": [],
        "unmapped": [],
        "applied": False,
    }
    if mode not in {"auto", "on", "off"}:
        raise ValueError(f"unknown zh-to-en mode: {mode}")
    if mode == "off":
        return dict(categories), info

    n_cjk = sum(1 for n in categories.values() if has_cjk(str(n)))
    if mode == "auto" and n_cjk == 0:
        info["already_en"] = [
            {"id": int(cid), "name": str(n)} for cid, n in sorted(categories.items())
        ]
        return dict(categories), info

    out: dict[int, str] = {}
    for cid, name in categories.items():
        raw = str(name).strip()
        if not has_cjk(raw):
            out[int(cid)] = _norm_en(raw)
            info["already_en"].append({"id": int(cid), "name": raw})
            continue
        en = zh_to_en.get(_norm_zh(raw))
        if not en:
            info["unmapped"].append({"id": int(cid), "name": raw})
            out[int(cid)] = raw
            continue
        out[int(cid)] = en
        info["mapped"].append({"id": int(cid), "zh": raw, "en": en})

    info["applied"] = True
    return out, info


def format_unmapped_error(unmapped: list[dict], skip_plan_names: list[str] | None = None) -> str:
    skip = set(skip_plan_names or [])
    lines = [
        f"[ERR] 有 {len(unmapped)} 个中文类名无法映射到 SAM3 英文 prompt。",
        "请在 translation.yaml 增加「英文: 中文」，或在 configs/tool_name_mapping.yaml 的",
        "mappings / cn_aliases 中补全后重跑。未映射类：",
    ]
    for item in unmapped:
        name = item["name"]
        hint = "  (在 skip_plan_names 中，本就没有对应 prompt)" if name in skip else ""
        lines.append(f"  - id={item['id']} {name}{hint}")
    return "\n".join(lines)
