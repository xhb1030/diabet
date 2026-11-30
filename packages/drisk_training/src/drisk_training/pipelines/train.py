"""训练流水线：从原始库到模型包，端到端。

步骤：prepare（构建+冻结）-> train（logreg + 指标 + 策略）-> release（写模型包）。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from drisk_core import (
    DECISION_POLICIES,
    FeatureCatalog,
    ModelBundle,
    BundleMeta,
    current_runtime,
    feature_code_hash,
)
from drisk_training.config.loader import Settings, config_hash
from drisk_training.data import build_strict_pit
from drisk_training.evaluation import evaluate_all


def train_and_release(settings: Settings, config_path: Path, out_dir: str | Path) -> dict:
    catalog = FeatureCatalog(settings.paths["features"])
    result = build_strict_pit(settings, catalog)
    train, valid = result.train, result.valid
    cols = result.manifest["model_columns"]

    X_train = train[cols].to_numpy(dtype=float)
    y_train = train["label"].to_numpy(dtype=int)
    X_valid = valid[cols].to_numpy(dtype=float)
    y_valid = valid["label"].to_numpy(dtype=int)

    # 讲义 C-L1b：基线 logreg，标准化 + 中位数填补
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=settings.model["params"].get("C", 1.0),
                max_iter=settings.model["params"].get("max_iter", 1000),
                random_state=settings.project["seed"],
            )),
        ]
    )
    pipeline.fit(X_train, y_train)
    scores = pipeline.predict_proba(X_valid)[:, 1]

    capacity = float(settings.decision["params"]["capacity"])
    policy = DECISION_POLICIES("capacity_quantile", scores, capacity)
    metrics = evaluate_all(y_valid, scores, capacity, policy.threshold)

    meta = BundleMeta(
        model_name=settings.model["name"],
        model_version=settings.project["experiment"],
        catalog_hash=catalog.catalog_hash(),
        feature_code_hash=feature_code_hash(),
        runtime=current_runtime(),
        decision_policy=policy.to_dict(),
        input_columns=tuple(cols),
        seed=int(settings.project["seed"]),
        trained_at=datetime.now(timezone.utc).isoformat(),
        data_sha256=result.manifest["content_sha256"],
        metrics=metrics,
    )
    bundle = ModelBundle(pipeline=pipeline, meta=meta)
    bundle_dir = Path(out_dir) / meta.model_version
    bundle.save(bundle_dir)

    report = {
        "config_hash": config_hash(settings),
        "manifest": result.manifest,
        "metrics": metrics,
        "policy": policy.to_dict(),
        "bundle_dir": str(bundle_dir),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
