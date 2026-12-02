#!/usr/bin/env python3
"""Prompt 中英归一化：中文类名 → 规范中文名 → SAM3 英文 prompt。

规则（2026-09-16 需求）：
- 输入支持全中文或全英文（不处理混杂场景，含 CJK 即按中文处理）
- 中文输入：先用 tool_name_mapping.yaml 的 cn_aliases 把中文名映射为规范中文名，
  再用该规范名经 mappings（英文→中文，反向构建 中文→英文）转为英文 prompt
- 无法转为英文的中文名：返回错误信息，由 HTTP 网关以错误码 1004 返回
- 推理链路只使用英文 prompt

映射来源（后者覆盖前者冲突时保留先写入的）：
  1. translation.yaml（英文→中文）
  2. tool_name_mapping.yaml 的 mappings（英文→中文）
  3. tool_name_mapping.yaml 的 cn_aliases（中文别名→规范中文名）
"""
import os
from pathlib import Path

import yaml

# 归一(2026-09-24)：配置统一从代码目录 examples/configs 读取（不再依赖挂载 infer_config）
_CFG_DIR = Path(__file__).resolve().parent.parent / "configs"
TOOL_MAPPING_FILE = os.environ.get(
    "SAM3_TOOL_MAPPING_FILE",
    str(_CFG_DIR / "tool_name_mapping.yaml"),
)
TRANSLATION_FILE = os.environ.get(
    "SAM3_TRANSLATION_FILE",
    str(_CFG_DIR / "translation.yaml"),
)

# 宽容模式（默认）：中文映射不到英文时原样传递，不强归一、不报错。
# 设 SAM3_PROMPT_STRICT=1 恢复严格模式（映射失败返回错误）。
_STRICT = os.environ.get("SAM3_PROMPT_STRICT", "0").strip().lower() in ("1", "true", "yes")


def strict_mode() -> bool:
    return _STRICT

# 模块级缓存
_zh_to_en: dict[str, str] | None = None
_cn_aliases: dict[str, str] | None = None
_meta: dict | None = None


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in str(text))


def _norm_zh(name: str) -> str:
    return str(name).strip()


def _norm_en(name: str) -> str:
    return str(name).strip().lower()


def _load_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def load_mappings(force: bool = False):
    """加载并构建 {中文: 英文} 与 {别名: 规范名}。返回 (zh_to_en, cn_aliases, meta)。"""
    global _zh_to_en, _cn_aliases, _meta
    if _zh_to_en is not None and not force:
        return _zh_to_en, _cn_aliases, _meta

    zh_to_en: dict[str, str] = {}
    cn_aliases: dict[str, str] = {}
    meta = {
        "translation_entries": 0,
        "mappings_entries": 0,
        "aliases_entries": 0,
        "unresolved_aliases": [],
        "translation_file": TRANSLATION_FILE,
        "tool_mapping_file": TOOL_MAPPING_FILE,
    }

    def put(zh: str, en: str) -> None:
        z, e = _norm_zh(zh), _norm_en(en)
        if not z or not e:
            return
        if z not in zh_to_en:  # 冲突保留先写入
            zh_to_en[z] = e

    # 1. translation.yaml (en -> zh)
    tp = Path(TRANSLATION_FILE)
    if tp.is_file():
        raw = _load_yaml(tp)
        for en, zh in raw.items():
            if str(en).startswith("_"):
                continue
            put(zh, en)
            meta["translation_entries"] += 1
    else:
        meta["translation_file"] = f"{tp} (MISSING)"

    # 2. tool_name_mapping.yaml: mappings (en -> zh) + cn_aliases (alias -> canonical)
    mp = Path(TOOL_MAPPING_FILE)
    if mp.is_file():
        raw = _load_yaml(mp)
        mappings = raw.get("mappings") or {}
        if isinstance(mappings, dict):
            for en, zh in mappings.items():
                if str(en).startswith("_"):
                    continue
                put(zh, en)
                meta["mappings_entries"] += 1
        aliases = raw.get("cn_aliases") or {}
        if isinstance(aliases, dict):
            for alias, canonical in aliases.items():
                a, c = _norm_zh(alias), _norm_zh(canonical)
                if a and c:
                    cn_aliases[a] = c
                    meta["aliases_entries"] += 1
        # 校验别名目标是否能在 zh_to_en 中找到规范名
        for a, c in cn_aliases.items():
            if c not in zh_to_en:
                meta["unresolved_aliases"].append({"alias": a, "canonical": c})
    else:
        meta["tool_mapping_file"] = f"{mp} (MISSING)"

    _zh_to_en, _cn_aliases, _meta = zh_to_en, cn_aliases, meta
    return zh_to_en, cn_aliases, meta


def resolve_en(name: str):
    """单个类名归一化。返回 (english_prompt | None, error | None)。

    - 英文（无 CJK）：原样小写返回
    - 中文：cn_aliases 取规范名 → zh_to_en 查英文
    - 宽容模式（默认）：中文映射失败时原样返回（不强归一），error 为 None
    - 严格模式（SAM3_PROMPT_STRICT=1）：映射失败返回 error
    """
    raw = str(name).strip()
    if not raw:
        return None, "empty prompt name"
    if not has_cjk(raw):
        return _norm_en(raw), None

    zh_to_en, cn_aliases, _ = load_mappings()
    z = _norm_zh(raw)
    canonical = cn_aliases.get(z, z)  # 别名 → 规范名；本身是规范名则原样
    en = zh_to_en.get(canonical)
    if not en:
        if strict_mode():
            return None, (
                f"cannot map Chinese name '{raw}' to English prompt"
                f" (canonical='{canonical}')"
            )
        # 宽容模式：原样传递，不强行归一
        return raw, None
    return en, None


def normalize_prompts(prompts: list):
    """批量归一化。返回 (english_prompts, errors)。errors 非空时 english_prompts 不可用。"""
    en_list: list[str] = []
    errors: list[dict] = []
    for p in prompts:
        en, err = resolve_en(p)
        if err:
            errors.append({"input": str(p).strip(), "error": err})
        else:
            en_list.append(en)
    return en_list, errors


if __name__ == "__main__":
    zh2en, aliases, meta = load_mappings()
    print(f"zh_to_en: {len(zh2en)} entries")
    print(f"cn_aliases: {len(aliases)} entries")
    print(f"meta: {meta}")
    # 自检
    bad = 0
    for a, c in aliases.items():
        if c not in zh2en:
            print(f"  [BAD] alias '{a}' -> canonical '{c}' not in zh_to_en")
            bad += 1
    print(f"unresolved alias targets: {bad}")
    for name in ["钢直尺", "钢卷尺", "活口扳手", "steel ruler", "万用表", "不存在的东西"]:
        en, err = resolve_en(name)
        print(f"  {name!r:12s} -> {en!r}  {err or ''}")