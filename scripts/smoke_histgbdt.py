#!/usr/bin/env python
"""HistGBDT 包质量门冒烟：加载 + 四项指纹 + 预测 + top_factors + 加性误差。"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in ("drisk_core", "drisk_training", "drisk_api"):
    _src = str(_ROOT / "packages" / _p / "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)

from fastapi.testclient import TestClient

from drisk_api import create_app
from drisk_core import FeatureCatalog, ModelBundle, feature_code_hash

bundle = ModelBundle.load("artifacts/histgbdt")
bundle.verify(FeatureCatalog("configs/features.yaml").catalog_hash(), feature_code_hash())
assert bundle.meta.model_name == "histgbdt"

payload = {
    "resident_id": "R-TEST", "age": 55.0, "sbp": 130.0, "dbp": 82.0,
    "height_cm": 168.0, "weight_kg": 72.0, "waist_cm": 88.0,
    "exercise_min_week": 60.0, "sleep_hours": 7.0, "gender": "M",
    "smoking_status": "never", "drinking_freq": "occasional",
    "veg_fruit_daily": 1, "family_history_dm": "no",
    "hypertension_dx": 0, "hyperlipidemia_dx": 0, "gdm_history": 0.0,
    "polyuria": 0.0, "polydipsia": 0.0, "weight_loss_unexplained": 0.0,
}

with tempfile.TemporaryDirectory() as d:
    app = create_app(bundle_dir="artifacts/histgbdt", sink_path=Path(d) / "p.jsonl")
    c = TestClient(app)
    r = c.post("/api/v1/predictions", json=payload)
    assert r.status_code == 200, r.text[:300]
    b = r.json()
    assert b["model_version"] == "histgbdt"
    assert 0.0 <= b["score"] <= 1.0
    assert len(b["top_factors"]) == 5, b["top_factors"]
    rec = json.loads((Path(d) / "p.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["additive_error"] < 1e-6, rec["additive_error"]
    assert c.get("/health").json()["model"] == "histgbdt"

print("histgbdt bundle ok: verify + serve + top_factors + additivity")
