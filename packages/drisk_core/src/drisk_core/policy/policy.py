"""决策策略：分数到动作的唯一规则。

讲义第 5.6 节重点：
- capacity_quantile：在验证集分数上按名额比例标定阈值，标定后固定随模型发布；
  单条请求只能用这个。
- fixed_threshold：直接给阈值。
两种口径必须分开写，阈值一律保存 float 完整精度（K9 每个数带口径）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from drisk_core.core.registry import DECISION_POLICIES


@dataclass(frozen=True)
class DecisionPolicy:
    kind: str
    threshold: float
    capacity: float | None = None
    description: str = ""

    def decide(self, score: float) -> int:
        """1 = 建议复查，0 = 常规。分数 >= 阈值即触发。"""
        return int(score >= self.threshold)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "threshold": self.threshold,  # 完整精度，不四舍五入
            "capacity": self.capacity,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DecisionPolicy":
        return cls(
            kind=raw["kind"],
            threshold=float(raw["threshold"]),
            capacity=raw.get("capacity"),
            description=raw.get("description", ""),
        )


@DECISION_POLICIES.register(
    "capacity_quantile", "在验证集分数上按名额比例标定阈值，标定后固定"
)
def capacity_quantile(scores: np.ndarray, capacity: float) -> DecisionPolicy:
    """名额 = 批内前 capacity 比例。

    讲义 K9：上分位数阈值人数 = n - ceil((1-capacity) * (n-1))。
    阈值取 upper quantile，完整 float 精度保存。
    """
    scores = np.asarray(scores, dtype=float)
    if not 0.0 < capacity <= 1.0:
        raise ValueError(f"capacity 必须在 (0, 1]，实际 {capacity}")
    threshold = float(np.quantile(scores, 1.0 - capacity, method="linear"))
    return DecisionPolicy(
        kind="capacity_quantile",
        threshold=threshold,
        capacity=capacity,
        description=f"验证集上按前 {capacity:.0%} 名额标定",
    )


@DECISION_POLICIES.register("fixed_threshold", "直接使用给定阈值")
def fixed_threshold(threshold: float) -> DecisionPolicy:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold 必须在 [0, 1]，实际 {threshold}")
    return DecisionPolicy(
        kind="fixed_threshold",
        threshold=float(threshold),
        description="固定阈值（配置给定）",
    )
