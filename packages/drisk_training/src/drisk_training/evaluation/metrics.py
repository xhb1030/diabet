"""指标：全项目唯一出口。

讲义第 5.6 节：kind 决定规则基线能算哪些；higher_is_better 决定门禁方向。
首批指标 pr_auc(AP)/roc_auc/recall_at_capacity/... 都在这里，不在脚本里重复实现。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from drisk_core import METRICS


@METRICS.register("pr_auc", "平均精度 AP")
def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(average_precision_score(y, s))


@METRICS.register("roc_auc", "ROC 曲线下面积")
def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


@METRICS.register("precision_ceiling", "名额能达到的上限：前 k 名里最多有多少阳性")
def precision_ceiling(y: np.ndarray, s: np.ndarray, capacity: float) -> float:
    k = max(1, int(np.ceil(capacity * len(y))))
    top = np.argsort(-np.asarray(s))[:k]
    return float(np.asarray(y)[top].mean())


@METRICS.register("recall_at_capacity", "名额内召回")
def recall_at_capacity(y: np.ndarray, s: np.ndarray, capacity: float) -> float:
    y = np.asarray(y)
    k = max(1, int(np.ceil(capacity * len(y))))
    if y.sum() == 0:
        return 0.0
    top = np.argsort(-np.asarray(s))[:k]
    return float(y[top].sum() / y.sum())


@METRICS.register("precision_at_capacity", "名额内精确率")
def precision_at_capacity(y: np.ndarray, s: np.ndarray, capacity: float) -> float:
    y = np.asarray(y)
    k = max(1, int(np.ceil(capacity * len(y))))
    top = np.argsort(-np.asarray(s))[:k]
    return float(y[top].mean())


@METRICS.register("lift_at_capacity", "名额内精确率 / 总体患病率")
def lift_at_capacity(y: np.ndarray, s: np.ndarray, capacity: float) -> float:
    base = float(np.asarray(y).mean())
    if base == 0:
        return 0.0
    return precision_at_capacity(y, s, capacity) / base


@METRICS.register("npv_at_capacity", "名额外阴性预测值")
def npv_at_capacity(y: np.ndarray, s: np.ndarray, capacity: float) -> float:
    y = np.asarray(y)
    k = max(1, int(np.ceil(capacity * len(y))))
    rest = np.argsort(-np.asarray(s))[k:]
    if len(rest) == 0:
        return 0.0
    return float(1.0 - y[rest].mean())


@METRICS.register("specificity_at_capacity", "名额外特异度")
def specificity_at_capacity(y: np.ndarray, s: np.ndarray, capacity: float) -> float:
    y = np.asarray(y)
    k = max(1, int(np.ceil(capacity * len(y))))
    rest = np.argsort(-np.asarray(s))[k:]
    neg = y[rest] == 0
    return float(neg.mean()) if len(neg) else 0.0


@METRICS.register("f1_at_capacity", "名额内 F1")
def f1_at_capacity(y: np.ndarray, s: np.ndarray, capacity: float) -> float:
    p = precision_at_capacity(y, s, capacity)
    r = recall_at_capacity(y, s, capacity)
    return float(2 * p * r / (p + r)) if p + r > 0 else 0.0


@METRICS.register("accuracy_at_capacity", "整体准确率（按阈值）")
def accuracy_at_capacity(y: np.ndarray, s: np.ndarray, threshold: float) -> float:
    pred = np.asarray(s) >= threshold
    return float((pred == np.asarray(y)).mean())


@METRICS.register("brier", "Brier 分数")
def brier(y: np.ndarray, s: np.ndarray) -> float:
    return float(brier_score_loss(y, s))


@METRICS.register("mean_score", "平均预测分")
def mean_score(y: np.ndarray, s: np.ndarray) -> float:
    return float(np.asarray(s).mean())


def evaluate_all(y: np.ndarray, s: np.ndarray, capacity: float, threshold: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in METRICS.names():
        fn = METRICS.get(name).fn
        try:
            if name in {"accuracy_at_capacity"}:
                out[name] = fn(y, s, threshold)
            elif name in {
                "precision_ceiling", "recall_at_capacity", "precision_at_capacity",
                "lift_at_capacity", "npv_at_capacity", "specificity_at_capacity",
                "f1_at_capacity",
            }:
                out[name] = fn(y, s, capacity)
            else:
                out[name] = fn(y, s)
        except Exception:
            continue
    return out
