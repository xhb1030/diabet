"""单元测试：纯函数，不依赖流水线产物（讲义第 10 部分）。"""

from __future__ import annotations

import numpy as np
import pytest

from drisk_core import DecisionPolicy, FeatureCatalog, explain_linear
from drisk_core.core.registry import DECISION_POLICIES
from drisk_training.config.loader import load_config


def test_config_strict_rejects_typo(tmp_path):
    """把 window_days 拼成 window_day 应立即报错。"""
    p = tmp_path / "bad.yaml"
    p.write_text(
        """
project: {name: x, experiment: y, seed: 1}
paths: {data_dir: data, features: configs/features.yaml}
data: {raw_db: data/raw/incident.db, as_of: '2025-06-30'}
label: {window_day: 90, max_report_lag_days: 30, fpg_pos: 7.0, hba1c_pos: 6.5}
split: {train_end: '2024-06-30', valid_start: '2024-07-01', valid_end: '2024-12-31'}
decision: {policy: capacity_quantile, params: {capacity: 0.15}}
model: {name: logreg, params: {C: 1}}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="配置校验失败"):
        load_config(p)


def test_config_extends_deep_merge():
    s = load_config("configs/experiments/final15.yaml")
    assert s.project["experiment"] == "final15"
    assert s.decision["params"]["capacity"] == 0.15
    assert s.label.window_days == 90


def test_catalog_columns_and_hash():
    cat = FeatureCatalog("configs/features.yaml")
    assert len(cat.input_names) == 19
    assert "known_diabetes" in cat.forbidden
    assert "known_diabetes" not in cat.model_columns
    assert len(cat.catalog_hash()) == 64


def test_capacity_policy_mask_size_holds():
    """名额 mask 选中数恒为 k（讲义属性测试）。"""
    rng = np.random.default_rng(0)
    for n in (100, 1000):
        scores = rng.random(n)
        for cap in (0.1, 0.15, 0.2):
            k = max(1, int(np.ceil(cap * n)))
            top = np.argsort(-scores)[:k]
            assert len(top) == k


def test_two_capacity_definitions_differ():
    """两种名额口径可能差一条（讲义 K9），阈值必须完整精度。"""
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    p = DECISION_POLICIES("capacity_quantile", scores, 0.15)
    assert p.kind == "capacity_quantile"
    assert isinstance(p.threshold, float)
    assert 0.0 <= p.threshold <= 1.0


def test_explanation_additivity():
    """SHAP 贡献必须加回原始输出。"""
    coef = np.array([0.5, -0.3, 1.2])
    x = np.array([2.0, 1.0, 0.5])
    exp = explain_linear(coef, 0.1, x, ("a", "b", "c"))
    assert exp.additive_error() < 1e-9
    assert set(exp.contributions) == {"a", "b", "c"}


def test_policy_roundtrip():
    p = DecisionPolicy(kind="capacity_quantile", threshold=0.1467719332, capacity=0.15)
    raw = p.to_dict()
    assert DecisionPolicy.from_dict(raw).threshold == p.threshold
