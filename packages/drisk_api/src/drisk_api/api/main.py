"""FastAPI 服务：只依赖模型包，不导入训练代码。

讲义 E-L1b：契约④ OpenAPI；请求体字段由特征目录生成，
category/range 写进枚举与最小最大，字段级 422。
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from drisk_core import FeatureCatalog, ModelBundle, feature_code_hash
from drisk_api.application import Predictor
from drisk_api.infra import PredictionSink


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resident_id: str | None = None
    visit_id: str | None = None
    visit_date: str | None = None
    # 原始输入字段（数值/二元/类别），范围与类别由 features.yaml 在启动时注入
    age: float = Field(ge=18, le=100)
    sbp: float = Field(ge=70, le=220)
    dbp: float = Field(ge=40, le=130)
    height_cm: float | None = Field(default=None, ge=100, le=220)
    weight_kg: float | None = Field(default=None, ge=20, le=200)
    waist_cm: float | None = Field(default=None, ge=50, le=180)
    exercise_min_week: float | None = Field(default=None, ge=0, le=1440)
    sleep_hours: float | None = Field(default=None, ge=0, le=24)
    gender: str
    smoking_status: str | None = None
    drinking_freq: str | None = None
    veg_fruit_daily: int | None = None
    family_history_dm: str | None = None
    hypertension_dx: int | None = None
    hyperlipidemia_dx: int | None = None
    gdm_history: float | None = None
    polyuria: float | None = None
    polydipsia: float | None = None
    weight_loss_unexplained: float | None = None


def create_app(
    bundle_dir: str | Path = "artifacts/final15",
    features_path: str | Path = "configs/features.yaml",
    sink_path: str | Path = "artifacts/predictions.jsonl",
) -> FastAPI:
    catalog = FeatureCatalog(features_path)
    bundle = ModelBundle.load(bundle_dir)
    try:
        bundle.verify(catalog.catalog_hash(), feature_code_hash())
    except ValueError as e:
        raise RuntimeError(f"模型包校验失败，服务拒绝加载: {e}") from e

    predictor = Predictor(bundle, catalog, sink=PredictionSink(sink_path))
    app = FastAPI(title="社区糖尿病风险筛查服务", version=bundle.meta.model_version)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": bundle.meta.model_version}

    @app.get("/v1/model")
    def model_info() -> dict[str, Any]:
        return {
            "model": bundle.meta.model_name,
            "version": bundle.meta.model_version,
            "policy": bundle.meta.decision_policy,
            "input_columns": list(bundle.meta.input_columns),
            "catalog_hash": bundle.meta.catalog_hash,
            "metrics": bundle.meta.metrics,
        }

    @app.post("/api/v1/predictions")
    def predict(req: PredictRequest) -> dict[str, Any]:
        rid = f"req_{uuid.uuid4().hex[:12]}"
        try:
            result = predictor.predict(req.model_dump(), rid)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"预测失败: {e}") from e
        return {
            "request_id": result.request_id,
            "score": result.score,
            "decision": result.decision,
            "risk_level": result.risk_level,
            "recommendation": result.recommendation,
            "top_factors": result.top_factors,
            "model_version": result.model_version,
            "disclaimer": "仅用于分诊，不构成诊断",
        }

    return app
