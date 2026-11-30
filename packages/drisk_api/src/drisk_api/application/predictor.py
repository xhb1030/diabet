"""业务逻辑层：打分 -> 解释 -> 分层 -> 推荐 -> 写预测记录。

讲义 E-L1a：不依赖 HTTP；服务三层 api / application / infra。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from drisk_core import FeatureCatalog, ModelBundle, add_derived, encode_categoricals, explain_auto
from drisk_api.infra.sinks import PredictionSink


@dataclass(frozen=True)
class PredictionResult:
    score: float
    decision: int
    risk_level: str
    recommendation: str
    top_factors: list[dict[str, Any]]
    model_version: str
    request_id: str


class Predictor:
    def __init__(
        self,
        bundle: ModelBundle,
        catalog: FeatureCatalog,
        sink: PredictionSink | None = None,
    ) -> None:
        self.bundle = bundle
        self.catalog = catalog
        self.sink = sink

    def predict(self, payload: dict[str, Any], request_id: str) -> PredictionResult:
        # 顶层字段只进预测记录，不进模型
        top_level = {k: payload.get(k) for k in ("resident_id", "visit_id", "visit_date")}
        df = pd.DataFrame([{k: v for k, v in payload.items() if k not in top_level}])

        # 训练/服务共用同一套派生与编码
        df = add_derived(df)
        df, _ = encode_categoricals(df)
        cols = list(self.bundle.meta.input_columns)
        X = df[cols].to_numpy(dtype=float)

        score = float(self.bundle.pipeline.predict_proba(X)[0, 1])
        policy = self.bundle.policy
        decision = policy.decide(score)

        # 风险分层：按阈值相对位置分三档
        if score >= policy.threshold * 1.5:
            level, rec = "high", "建议安排糖耐量复查"
        elif score >= policy.threshold:
            level, rec = "medium", "建议纳入随访观察"
        else:
            level, rec = "low", "常规健康管理"

        # SHAP 解释：线性走精确解，树模型走 TreeExplainer，均在 log-odds 空间可加回。
        # explain_auto 内部按 pipeline 的 imputer/scaler 契约完成变换。
        names = tuple(cols)
        display = {}
        for c in cols:
            base = c[:-5] if c.endswith("_code") else c
            display[c] = self.catalog.display_name(base)
        explanation = explain_auto(
            pipeline=self.bundle.pipeline,
            x=X[0],
            names=names,
            display_names=display,
        )
        ranked = sorted(explanation.contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
        top_factors = [{"name": n, "contribution": round(v, 4)} for n, v in ranked]

        result = PredictionResult(
            score=round(score, 6),
            decision=decision,
            risk_level=level,
            recommendation=rec,
            top_factors=top_factors,
            model_version=self.bundle.meta.model_version,
            request_id=request_id,
        )

        if self.sink is not None:
            self.sink.write({
                "request_id": request_id,
                **top_level,
                "score": score,
                "decision": decision,
                "risk_level": level,
                "model_version": self.bundle.meta.model_version,
                "policy_threshold": policy.threshold,
                "explanation_base": explanation.base_value,
                "additive_error": explanation.additive_error(),
            })
        return result
