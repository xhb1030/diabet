"""派生特征：只在 core 里实现一次，训练与服务共用同一份代码。

讲义：BMI、腰围身高比、脉压差、症状计数。禁止把派生逻辑散落在训练脚本里——
feature_code_hash 会变，服务加载模型包时就要拒绝。
"""

from __future__ import annotations

import hashlib
import inspect

import numpy as np
import pandas as pd


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """在副本上追加派生列，不改原始输入。"""
    out = df.copy()

    # BMI = 体重(kg) / 身高(m)^2
    height_m = pd.to_numeric(out.get("height_cm"), errors="coerce") / 100.0
    weight = pd.to_numeric(out.get("weight_kg"), errors="coerce")
    out["bmi"] = weight / (height_m**2)

    # 腰围身高比
    waist = pd.to_numeric(out.get("waist_cm"), errors="coerce")
    out["waist_height_ratio"] = waist / height_m

    # 脉压差
    sbp = pd.to_numeric(out.get("sbp"), errors="coerce")
    dbp = pd.to_numeric(out.get("dbp"), errors="coerce")
    out["pulse_pressure"] = sbp - dbp

    # 三多一少症状计数
    symptom_cols = ["polyuria", "polydipsia", "weight_loss_unexplained"]
    out["symptom_count"] = sum(
        pd.to_numeric(out[c], errors="coerce").fillna(0) for c in symptom_cols
    )

    # 类别编码：与服务保持同一套映射（固定顺序，不依赖数据分布）
    if "gender" in out:
        out["gender_code"] = out["gender"].map({"male": 0, "female": 1}).astype(float)
    if "smoking_status" in out:
        out["smoking_code"] = (
            out["smoking_status"].map({"never": 0, "former": 1, "current": 2}).astype(float)
        )
    if "drinking_freq" in out:
        out["drinking_code"] = (
            out["drinking_freq"].map({"never": 0, "occasional": 1, "frequent": 2}).astype(float)
        )
    if "veg_fruit_daily" in out:
        out["veg_fruit_code"] = (
            out["veg_fruit_daily"].map({"low": 0, "medium": 1, "high": 2}).astype(float)
        )
    return out


def feature_code_hash() -> str:
    """派生代码指纹：改了特征工程代码，指纹就变，服务应拒绝旧模型。"""
    src = inspect.getsource(add_derived)
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def numeric_matrix(df: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    """按固定列顺序输出矩阵，缺失填列中位数由调用方在 imputer 里处理。"""
    return df.loc[:, list(columns)].to_numpy(dtype=float)
