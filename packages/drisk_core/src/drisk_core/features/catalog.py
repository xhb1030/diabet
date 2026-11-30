"""FeatureCatalog：字段元数据唯一来源，派生模型列、API 模型、数据契约检查。

讲义第 5.7 节：新增字段只改 features.yaml 一个文件。
catalog_hash 写进 ModelBundle，服务加载时比对，不一致拒绝加载。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Field:
    name: str
    group: str  # numeric / binary / categorical
    display_name: str
    required: bool = False
    dtype: str = "float"
    range: tuple[float, float] | None = None
    categories: tuple[str, ...] = ()


class FeatureCatalog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        raw = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.version: int = raw["version"]
        self.fields: tuple[Field, ...] = tuple(
            Field(
                name=f["name"],
                group=f["group"],
                display_name=f["display_name"],
                required=bool(f.get("required", False)),
                dtype=f.get("dtype", "float"),
                range=tuple(f["range"]) if "range" in f else None,
                categories=tuple(f.get("categories", ())),
            )
            for f in raw["fields"]
        )
        self.forbidden: frozenset[str] = frozenset(raw.get("forbidden", []))
        self.derived: tuple[dict[str, Any], ...] = tuple(raw.get("derived", []))

        self._by_name = {f.name: f for f in self.fields}
        if len(self._by_name) != len(self.fields):
            raise ValueError("features.yaml 有重复字段名")
        overlap = self._by_name.keys() & self.forbidden
        if overlap:
            raise ValueError(f"字段同时出现在 fields 与 forbidden: {sorted(overlap)}")

        # 输入列顺序固定：数值组 -> 二元组 -> 类别组，与预处理顺序一致
        self.numeric = tuple(f.name for f in self.fields if f.group == "numeric")
        self.binary = tuple(f.name for f in self.fields if f.group == "binary")
        self.categorical = tuple(f.name for f in self.fields if f.group == "categorical")
        self.input_names: tuple[str, ...] = self.numeric + self.binary + self.categorical
        self.derived_names: tuple[str, ...] = tuple(d["name"] for d in self.derived)
        self.model_columns: tuple[str, ...] = self.input_names + self.derived_names

    def field(self, name: str) -> Field:
        return self._by_name[name]

    def display_name(self, name: str) -> str:
        if name in self._by_name:
            return self._by_name[name].display_name
        for d in self.derived:
            if d["name"] == name:
                return str(d["display_name"])
        return name

    def check_columns(self, columns: list[str] | tuple[str, ...]) -> None:
        """数据契约：缺列、禁用列一次列全。"""
        cols = set(columns)
        missing = [n for n in self.input_names if n not in cols]
        banned = sorted(cols & self.forbidden)
        problems = []
        if missing:
            problems.append(f"缺列: {missing}")
        if banned:
            problems.append(f"禁用列: {banned}")
        if problems:
            raise ValueError("数据契约失败: " + "; ".join(problems))

    def catalog_hash(self) -> str:
        """对规范化后的目录内容取指纹，与换行/缩进无关。"""
        payload = {
            "version": self.version,
            "fields": [
                {
                    "name": f.name,
                    "group": f.group,
                    "required": f.required,
                    "dtype": f.dtype,
                    "range": list(f.range) if f.range else None,
                    "categories": list(f.categories),
                }
                for f in self.fields
            ],
            "forbidden": sorted(self.forbidden),
            "derived": [d["name"] for d in self.derived],
        }
        import json

        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
