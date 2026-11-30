"""配置加载：extends 深合并 + extra=forbid 严格校验 + config_hash。

讲义第 6 部分：把 window_days 拼成 window_day 应立即报错，指出哪一段哪个键。
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class LabelSection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    window_days: int = Field(gt=0)
    max_report_lag_days: int = Field(ge=0)
    fpg_pos: float
    hba1c_pos: float


class SplitSection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    train_end: str
    valid_start: str
    valid_end: str


class DataSection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    raw_db: str
    as_of: str


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project: dict[str, Any]
    paths: dict[str, Any]
    data: DataSection
    label: LabelSection
    split: SplitSection
    dataset: dict[str, Any] = Field(default_factory=lambda: {"builder": "strict_pit"})
    decision: dict[str, Any]
    model: dict[str, Any]
    evaluation: dict[str, Any] = Field(default_factory=dict)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_config(path: str | Path) -> Settings:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    extends = raw.pop("extends", None)
    if extends:
        parent_path = (path.parent / extends).resolve()
        parent = yaml.safe_load(parent_path.read_text(encoding="utf-8"))
        parent.pop("extends", None)
        raw = deep_merge(parent, raw)
    try:
        return Settings.model_validate(raw)
    except ValidationError as e:
        raise ValueError(f"配置校验失败 ({path}): {e}") from e


def config_hash(settings: Settings) -> str:
    blob = json.dumps(
        settings.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
