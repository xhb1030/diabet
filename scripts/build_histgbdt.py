#!/usr/bin/env python
"""按 final15 同口径训练 HistGBDT 并发布模型包（走模型包四项指纹校验）。

与 train_and_release 的差别只有 clf：用 HistGradientBoostingClassifier。
预处理仍保留 imputer + scaler 三步，保证 predictor/explain_auto 契约不变。
"""
from __future__ import annotations

"""路径引导：脚本在仓库根目录直接运行，不依赖 editable install。"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
for _p in ("drisk_core", "drisk_training", "drisk_api"):
    _src = str(_ROOT / "packages" / _p / "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)

from datetime import datetime, timezone

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from drisk_core import (
    BundleMeta,
    FeatureCatalog,
    ModelBundle,
    current_runtime,
    feature_code_hash,
)
from drisk_training.config.loader import config_hash, load_config
from drisk_training.data import build_strict_pit
from drisk_training.evaluation import evaluate_all


def main() -> None:
    config_path = Path("configs/experiments/histgbdt.yaml")
    s = load_config(config_path)
    catalog = FeatureCatalog(s.paths["features"])
    r = build_strict_pit(s, catalog)
    train, valid = r.train, r.valid
    cols = r.manifest["model_columns"]

    Xtr = train[cols].to_numpy(dtype=float)
    ytr = train["label"].to_numpy(dtype=int)
    Xva = valid[cols].to_numpy(dtype=float)
    yva = valid["label"].to_numpy(dtype=int)

    p = s.model["params"]
    clf = HistGradientBoostingClassifier(
        max_iter=int(p["max_iter"]),
        learning_rate=float(p["learning_rate"]),
        max_leaf_nodes=int(p["max_leaf_nodes"]),
        random_state=int(s.project["seed"]),
    )
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])
    pipeline.fit(Xtr, ytr)
    scores = pipeline.predict_proba(Xva)[:, 1]

    capacity = float(s.decision["params"]["capacity"])
    from drisk_core import DECISION_POLICIES
    policy = DECISION_POLICIES("capacity_quantile", scores, capacity)
    metrics = evaluate_all(yva, scores, capacity, policy.threshold)

    meta = BundleMeta(
        model_name=s.model["name"],
        model_version=s.project["experiment"],
        catalog_hash=catalog.catalog_hash(),
        feature_code_hash=feature_code_hash(),
        runtime=current_runtime(),
        decision_policy=policy.to_dict(),
        input_columns=tuple(cols),
        seed=int(s.project["seed"]),
        trained_at=datetime.now(timezone.utc).isoformat(),
        data_sha256=r.manifest["content_sha256"],
        metrics=metrics,
    )
    bundle = ModelBundle(pipeline=pipeline, meta=meta)
    out = Path("artifacts") / meta.model_version
    bundle.save(out)

    # 四项指纹校验（与服务加载同一道门）
    bundle.verify(catalog.catalog_hash(), feature_code_hash())

    print(f"bundle -> {out}")
    print("config_hash", config_hash(s)[:16])
    print(f"AP={metrics['pr_auc']:.4f} ROC={metrics['roc_auc']:.4f} "
          f"prec@cap={metrics['precision_at_capacity']:.4f} threshold={policy.threshold:.6f}")
    print("verify: catalog_hash / feature_code_hash / runtime / decision_policy ALL OK")


if __name__ == "__main__":
    main()
