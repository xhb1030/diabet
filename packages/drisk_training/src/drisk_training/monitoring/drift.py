"""漂移检测：PSI（数值列 + 类别列）。

讲义 F-L1：预测记录能被监控读取；构造明显漂移时退出码为 2；
参考数据指纹不一致时拒绝运行。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drisk_core.core.registry import Registry

DRIFT_DETECTORS = Registry("drift_detector")


def _psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """总体稳定性指数：分箱占比差的加权和。"""
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins=edges)[0] / len(ref)
    c = np.histogram(cur, bins=edges)[0] / len(cur)
    r = np.clip(r, 1e-6, None)
    c = np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


@DRIFT_DETECTORS.register("psi_numeric", "数值列 PSI")
def psi_numeric(ref: pd.Series, cur: pd.Series) -> float:
    return _psi(ref.to_numpy(), cur.to_numpy())


@DRIFT_DETECTORS.register("psi_categorical", "类别列 PSI")
def psi_categorical(ref: pd.Series, cur: pd.Series, epsilon: float = 1e-6) -> float:
    levels = sorted(set(ref.dropna()) | set(cur.dropna()))
    if not levels:
        return 0.0
    r = ref.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    r = np.clip(r, epsilon, None)
    c = np.clip(c, epsilon, None)
    return float(np.sum((c - r) * np.log(c / r)))


def reference_fingerprint(df: pd.DataFrame) -> str:
    """参考数据指纹：列 + 行数 + 每列分位数摘要。"""
    summary = {
        "columns": sorted(df.columns),
        "rows": len(df),
        "quantiles": {
            c: [float(x) for x in np.nanquantile(df[c].astype(float), [0.25, 0.5, 0.75])]
            for c in sorted(df.columns)
            if pd.api.types.is_numeric_dtype(df[c])
        },
    }
    blob = json.dumps(summary, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def monitor(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    warn: float = 0.1,
    alert: float = 0.25,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    """产出漂移报告。参考指纹不符时拒绝运行；有 alert 时告警标志置位。"""
    fp = reference_fingerprint(reference)
    if expected_fingerprint is not None and fp != expected_fingerprint:
        raise ValueError(f"参考数据指纹不一致: 期望 {expected_fingerprint} 实际 {fp}")

    results: dict[str, float] = {}
    for col in reference.columns:
        if col not in current.columns:
            continue
        if pd.api.types.is_numeric_dtype(reference[col]):
            results[col] = DRIFT_DETECTORS("psi_numeric", reference[col], current[col])
        else:
            results[col] = DRIFT_DETECTORS("psi_categorical", reference[col], current[col])

    alerts = [c for c, v in results.items() if v >= alert]
    warns = [c for c, v in results.items() if warn <= v < alert]
    return {
        "reference_fingerprint": fp,
        "psi": {k: round(v, 6) for k, v in results.items()},
        "warn_columns": warns,
        "alert_columns": alerts,
        "status": "alert" if alerts else ("warn" if warns else "ok"),
    }
