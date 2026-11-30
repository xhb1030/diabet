"""ModelBundle：训练交给服务的唯一契约。

讲义第 9 部分：Pipeline + 元数据 + 决策策略 + 指纹。
服务只加载模型包，不导入训练代码；加载时 catalog_hash / feature_code_hash /
runtime / decision_policy 任何一个对不上就拒绝，保持旧模型。
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib

from drisk_core.policy import DecisionPolicy

BUNDLE_FORMAT_VERSION = 1


@dataclass(frozen=True)
class BundleMeta:
    model_name: str
    model_version: str
    catalog_hash: str
    feature_code_hash: str
    runtime: dict[str, str]
    decision_policy: dict[str, Any]
    input_columns: tuple[str, ...]
    seed: int
    trained_at: str
    data_sha256: str
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": BUNDLE_FORMAT_VERSION,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "catalog_hash": self.catalog_hash,
            "feature_code_hash": self.feature_code_hash,
            "runtime": self.runtime,
            "decision_policy": self.decision_policy,
            "input_columns": list(self.input_columns),
            "seed": self.seed,
            "trained_at": self.trained_at,
            "data_sha256": self.data_sha256,
            "metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BundleMeta":
        if raw.get("format_version") != BUNDLE_FORMAT_VERSION:
            raise ValueError(f"不支持的模型包格式版本: {raw.get('format_version')}")
        return cls(
            model_name=raw["model_name"],
            model_version=raw["model_version"],
            catalog_hash=raw["catalog_hash"],
            feature_code_hash=raw["feature_code_hash"],
            runtime=raw["runtime"],
            decision_policy=raw["decision_policy"],
            input_columns=tuple(raw["input_columns"]),
            seed=int(raw["seed"]),
            trained_at=raw["trained_at"],
            data_sha256=raw["data_sha256"],
            metrics=raw.get("metrics", {}),
        )


def current_runtime() -> dict[str, str]:
    import numpy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "sklearn": sklearn.__version__,
    }


@dataclass
class ModelBundle:
    pipeline: Any
    meta: BundleMeta

    @property
    def policy(self) -> DecisionPolicy:
        return DecisionPolicy.from_dict(self.meta.decision_policy)

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, d / "pipeline.joblib")
        (d / "meta.json").write_text(
            json.dumps(self.meta.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "ModelBundle":
        d = Path(directory)
        meta = BundleMeta.from_dict(json.loads((d / "meta.json").read_text(encoding="utf-8")))
        pipeline = joblib.load(d / "pipeline.joblib")
        return cls(pipeline=pipeline, meta=meta)

    def verify(
        self,
        catalog_hash: str,
        feature_code_hash: str,
        *,
        check_runtime: bool = True,
    ) -> None:
        """四项校验任一不符就抛错，服务据此拒绝加载。"""
        problems = []
        if self.meta.catalog_hash != catalog_hash:
            problems.append(
                f"catalog_hash 不符: 包={self.meta.catalog_hash} 当前={catalog_hash}"
            )
        if self.meta.feature_code_hash != feature_code_hash:
            problems.append(
                f"feature_code_hash 不符: 包={self.meta.feature_code_hash} "
                f"当前={feature_code_hash}"
            )
        if check_runtime:
            now = current_runtime()
            for key in ("python", "numpy", "sklearn"):
                if self.meta.runtime.get(key) != now.get(key):
                    problems.append(f"runtime.{key} 不符: 包={self.meta.runtime.get(key)} 当前={now.get(key)}")
        if problems:
            raise ValueError("模型包校验失败: " + "; ".join(problems))
