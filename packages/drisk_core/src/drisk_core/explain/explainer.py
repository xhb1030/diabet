"""模型解释：SHAP 贡献可加回原始输出，且按原始字段汇总显示中文名。

讲义要求三条：
1. 给得出基准值和每个特征的贡献；
2. 加得回原始输出并有测试（additivity）；
3. 说得清单位和背景数据。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Explanation:
    base_value: float
    contributions: dict[str, float]  # 原始字段名 -> SHAP 贡献
    raw_output: float  # 模型原始输出（logit 或 margin）
    added_output: float  # base + sum(contributions)，应约等于 raw_output

    def additive_error(self) -> float:
        return abs(self.added_output - self.raw_output)


def explain_linear(
    coef: np.ndarray,
    intercept: float,
    x: np.ndarray,
    names: tuple[str, ...],
    display_names: dict[str, str] | None = None,
) -> Explanation:
    """线性模型的精确 SHAP 值：phi_i = coef_i * (x_i - E[x_i])。

    这里用训练集列均值作背景（base = intercept + sum(coef * E[x])），
    贡献可严格加回原始输出。display_names 只影响显示，不影响数值。
    """
    coef = np.asarray(coef, dtype=float)
    x = np.asarray(x, dtype=float)
    if coef.shape != x.shape:
        raise ValueError(f"coef {coef.shape} 与 x {x.shape} 维度不符")
    if len(names) != len(coef):
        raise ValueError("names 长度与 coef 不符")

    background = np.zeros_like(x)  # 背景 = 0（标准化后即列均值）
    base = float(intercept + np.dot(coef, background))
    phi = coef * (x - background)
    raw = float(intercept + np.dot(coef, x))

    display = display_names or {}
    contributions = {
        display.get(name, name): float(value) for name, value in zip(names, phi)
    }
    added = base + sum(contributions.values())
    return Explanation(
        base_value=base,
        contributions=contributions,
        raw_output=raw,
        added_output=added,
    )


def explain_auto(
    pipeline: Any,
    x: np.ndarray,
    names: tuple[str, ...],
    display_names: dict[str, str] | None = None,
) -> Explanation:
    """按模型类型自动选解释器：线性用精确解，树模型用 TreeExplainer。

    pipeline 必须含 imputer / scaler / clf 三步（与训练契约一致）。
    x 是单条原始模型列向量（未变换）；内部完成 imputer → scaler。
    两种分支的 contributions 都在 log-odds（logit）空间，可加回原始输出：
      - 线性：phi_i = coef_i * (x_i - 0)，base = intercept；
      - 树：shap_values + expected_value = clf.decision_function（log-odds）。
    display_names 只改显示键名，不改数值。
    """
    x = np.asarray(x, dtype=float)
    steps = pipeline.named_steps
    imputer = steps["imputer"]
    scaler = steps["scaler"]
    clf = steps["clf"]
    x_scaled = scaler.transform(imputer.transform(x.reshape(1, -1)))[0]

    display = display_names or {}

    if hasattr(clf, "coef_"):
        return explain_linear(
            coef=clf.coef_[0],
            intercept=float(clf.intercept_[0]),
            x=x_scaled,
            names=names,
            display_names=display,
        )

    # 树模型：shap 0.54 TreeExplainer 对 HistGBDT / GBDT / RF 返回 (n, features)
    import shap  # 延迟导入：只用线性模型的场景无需 shap

    explainer = shap.TreeExplainer(clf)
    sv = np.asarray(explainer.shap_values(x_scaled.reshape(1, -1)))
    if sv.ndim == 3:  # 多分类：取正类
        sv = sv[:, :, 1] if sv.shape[-1] > 1 else sv[:, :, 0]
    phi = sv[0]

    ev = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    base = float(ev[1] if ev.size > 1 else ev[0])
    raw = float(clf.decision_function(x_scaled.reshape(1, -1))[0])
    contributions = {
        display.get(name, name): float(v) for name, v in zip(names, phi)
    }
    added = base + sum(contributions.values())
    return Explanation(
        base_value=base,
        contributions=contributions,
        raw_output=raw,
        added_output=added,
    )
