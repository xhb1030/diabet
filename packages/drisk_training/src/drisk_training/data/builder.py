"""strict_pit 构建器：从 incident.db 按严格时点口径重建数据集。

讲义 B-L2：与冻结数据对账的是内容指纹（content_sha256 / label_sha256），
不是 parquet 字节指纹。时间窗口由配置算出，不手写。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from drisk_core import DATASET_BUILDERS, FeatureCatalog, add_derived, encode_categoricals
from drisk_training.config.loader import Settings
from .labels import assign_labels


def content_sha256(df: pd.DataFrame) -> str:
    """内容指纹：列名 + 逐行值，与行序无关（按所有列排序）。"""
    cols = sorted(df.columns)
    ordered = df[cols].sort_values(cols, kind="stable").reset_index(drop=True)
    blob = ordered.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass
class BuildResult:
    train: pd.DataFrame
    valid: pd.DataFrame
    manifest: dict[str, Any]


@DATASET_BUILDERS.register("strict_pit", "从原始库按严格时点口径重建")
def build_strict_pit(settings: Settings, catalog: FeatureCatalog) -> BuildResult:
    db = settings.data.raw_db
    if not Path(db).exists():
        raise FileNotFoundError(f"原始库不存在: {db}")

    con = sqlite3.connect(db)
    try:
        residents = pd.read_sql_query("SELECT * FROM residents", con)
        visits = pd.read_sql_query("SELECT * FROM visits", con)
        labs = pd.read_sql_query(
            "SELECT * FROM lab_results WHERE sample_date <= ?",
            con,
            params=(settings.data.as_of,),
        )
    finally:
        con.close()

    # 标签
    labeled = assign_labels(
        visits,
        labs,
        window_days=settings.label.window_days,
        max_report_lag_days=settings.label.max_report_lag_days,
        fpg_pos=settings.label.fpg_pos,
        hba1c_pos=settings.label.hba1c_pos,
        as_of=settings.data.as_of,
    )

    # 合并居民静态字段；age 按随访时点从出生日期算（严格时点：不能用 as_of 的年龄）
    residents = residents.copy()
    residents["birth_date"] = pd.to_datetime(residents["birth_date"])
    df = labeled.merge(
        residents[["resident_id", "gender", "birth_date", "district", "education", "income_level"]],
        on="resident_id",
        how="left",
        validate="many_to_one",
    )
    age_days = df["visit_date"] - df["birth_date"]
    df["age"] = age_days.dt.days / 365.25

    # 派生特征 + 统一类别编码（训练/服务共用，对脏数据可计数）
    df = add_derived(df)
    df, encoding_changes = encode_categoricals(df)

    # 数据契约：原始宽表当然含禁用列（它们要进预测记录），
    # 契约检查的是「模型输入列」里不能混入禁用字段。
    banned_in_model = catalog.forbidden & set(catalog.input_names)
    if banned_in_model:
        raise ValueError(f"特征目录把禁用字段列为输入: {sorted(banned_in_model)}")

    # 建模列：数值原样 + 派生 + 二元/类别的 _code 编码列。
    # 只保留 encode_categoricals 产出的 *_code（按原始列名），
    # 旧的简写列（如 veg_fruit_code/smoking_code）已废弃，避免全空列进模型。
    derived_cols = ["bmi", "waist_height_ratio", "pulse_pressure", "symptom_count"]
    canonical_encoded = [f"{c}_code" for c in catalog.binary + catalog.categorical]
    encoded_cols = [c for c in canonical_encoded if c in df.columns]
    model_cols = list(catalog.numeric) + derived_cols + encoded_cols
    model_cols = [c for c in model_cols if c in df.columns]
    if len(model_cols) < 10:
        raise ValueError(f"建模列过少: {model_cols}")

    usable = df[df["label_usable"]].copy()
    usable = usable.dropna(subset=["label"])
    usable["label"] = usable["label"].astype(int)

    train = usable[usable["visit_date"] <= pd.Timestamp(settings.split.train_end)].copy()
    valid = usable[
        (usable["visit_date"] >= pd.Timestamp(settings.split.valid_start))
        & (usable["visit_date"] <= pd.Timestamp(settings.split.valid_end))
    ].copy()

    # 随访编号不重叠（防止同一居民同一天多次随访跨切分）
    overlap = set(train["visit_id"]) & set(valid["visit_id"])
    if overlap:
        raise AssertionError(f"训练/验证随访编号重叠: {len(overlap)}")

    manifest = {
        "builder": "strict_pit",
        "source_db": str(db),
        "as_of": settings.data.as_of,
        "train_end": settings.split.train_end,
        "valid_start": settings.split.valid_start,
        "valid_end": settings.split.valid_end,
        "window_days": settings.label.window_days,
        "max_report_lag_days": settings.label.max_report_lag_days,
        "fpg_pos": settings.label.fpg_pos,
        "hba1c_pos": settings.label.hba1c_pos,
        "train_rows": len(train),
        "valid_rows": len(valid),
        "train_positive": int(train["label"].sum()),
        "valid_positive": int(valid["label"].sum()),
        "train_prevalence": float(train["label"].mean()) if len(train) else 0.0,
        "valid_prevalence": float(valid["label"].mean()) if len(valid) else 0.0,
        "model_columns": model_cols,
        "catalog_hash": catalog.catalog_hash(),
        "content_sha256": content_sha256(train[model_cols + ["label"]]),
        "label_sha256": content_sha256(train[["resident_id", "visit_date", "label"]]),
    }
    return BuildResult(train=train, valid=valid, manifest=manifest)
