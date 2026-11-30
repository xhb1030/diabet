"""集成测试：FastAPI 端到端，含字段级 422 与预测记录。"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from drisk_api import create_app


def make_client(tmp_path):
    app = create_app(
        bundle_dir="artifacts/final15",
        features_path="configs/features.yaml",
        sink_path=tmp_path / "predictions.jsonl",
    )
    return TestClient(app)


def valid_payload():
    return {
        "resident_id": "R0000001", "visit_id": "V-TEST", "visit_date": "2024-07-01",
        "age": 55.0, "sbp": 130.0, "dbp": 82.0, "height_cm": 168.0, "weight_kg": 72.0,
        "waist_cm": 88.0, "exercise_min_week": 60.0, "sleep_hours": 7.0,
        "gender": "M", "smoking_status": "never", "drinking_freq": "occasional",
        "veg_fruit_daily": 1, "family_history_dm": "no", "hypertension_dx": 0,
        "hyperlipidemia_dx": 0, "gdm_history": 0.0, "polyuria": 0.0,
        "polydipsia": 0.0, "weight_loss_unexplained": 0.0,
    }


def test_health_and_model(tmp_path):
    c = make_client(tmp_path)
    assert c.get("/health").json()["status"] == "ok"
    info = c.get("/v1/model").json()
    assert "policy" in info and "input_columns" in info
    assert info["catalog_hash"]


def test_predict_end_to_end(tmp_path):
    c = make_client(tmp_path)
    r = c.post("/api/v1/predictions", json=valid_payload())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["request_id"].startswith("req_")
    assert 0.0 <= body["score"] <= 1.0
    assert body["decision"] in (0, 1)
    assert body["risk_level"] in ("low", "medium", "high")
    assert "仅用于分诊" in body["disclaimer"]
    # 预测记录已落盘
    lines = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["request_id"] == body["request_id"]


def test_field_level_422(tmp_path):
    c = make_client(tmp_path)
    bad = valid_payload()
    bad["age"] = 10  # 越界
    r = c.post("/api/v1/predictions", json=bad)
    assert r.status_code == 422
    assert "age" in r.text


def test_unknown_field_422(tmp_path):
    c = make_client(tmp_path)
    bad = valid_payload()
    bad["known_diabetes"] = 0  # 禁用字段出现在请求里也应拒绝
    r = c.post("/api/v1/predictions", json=bad)
    assert r.status_code == 422
