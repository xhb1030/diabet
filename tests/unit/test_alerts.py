"""自动预警单测：分级、冷却去重、渠道分发、指纹/最小样本护栏。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from drisk_training.monitoring import (
    ALERT_SINKS,
    AlertRule,
    AlertState,
    dispatch,
    evaluate,
    load_rule,
)


def test_rule_levels_and_validation():
    r = AlertRule(warn=0.1, alert=0.25, critical=0.5)
    assert [r.level_of(v) for v in (0.0, 0.1, 0.25, 0.5)] == [
        "ok", "warn", "alert", "critical"
    ]
    try:
        AlertRule(warn=0.3, alert=0.2)
    except ValueError:
        pass
    else:
        raise AssertionError("阈值倒挂应被拒绝")


def test_load_rule_from_repo_config():
    r = load_rule("configs/monitoring.yaml")
    assert (r.warn, r.alert, r.critical) == (0.1, 0.25, 0.5)
    assert r.cooldown_hours == 24.0
    assert "webhook" in r.sinks
    assert sorted(ALERT_SINKS.names()) == ["console", "jsonl", "webhook"]


def test_evaluate_thresholds_and_min_rows():
    r = AlertRule(warn=0.1, alert=0.25, critical=0.5, min_rows=10)
    report = {"psi": {"age": 0.02, "sbp": 0.15, "waist_cm": 0.3, "risk_score": 0.9}}
    alerts = evaluate(
        report,
        rule=r,
        batch="b1",
        fingerprint="f" * 64,
        n_cur=100,
        display_name=lambda c: c,
    )
    assert {a["column"]: a["level"] for a in alerts} == {
        "risk_score": "critical", "waist_cm": "alert", "sbp": "warn"
    }
    assert evaluate(report, rule=r, batch="b1", fingerprint="f" * 64,
                    n_cur=5, display_name=lambda c: c) == []


def test_dispatch_cooldown_and_sinks(tmp_path):
    r = AlertRule(warn=0.1, alert=0.25, critical=0.5, cooldown_hours=24, sinks=("jsonl", "webhook"))
    state = AlertState(tmp_path / "state.json")
    alert = {
        "schema_version": 1, "alert_id": "abc", "batch": "b", "column": "age",
        "display_name": "年龄", "psi": 0.31, "level": "alert", "threshold": 0.25,
        "reference_fingerprint": "f" * 64, "n_cur": 100, "synthetic": False, "note": "",
    }
    ctx = {
        "alerts_path": str(tmp_path / "alerts.jsonl"),
        "webhook_path": str(tmp_path / "hooks.jsonl"),
        "dry_run": False,
    }
    now = datetime(2026, 11, 30, tzinfo=timezone.utc)

    first = dispatch([alert], state=state, rule=r, ctx=ctx, now=now)
    assert len(first["fired"]) == 1 and not first["suppressed"]
    second = dispatch([alert], state=state, rule=r, ctx=ctx, now=now + timedelta(hours=2))
    assert not second["fired"] and len(second["suppressed"]) == 1
    third = dispatch([alert], state=state, rule=r, ctx=ctx, now=now + timedelta(hours=25))
    assert len(third["fired"]) == 1

    rows = [json.loads(x) for x in (tmp_path / "alerts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and all(x["schema_version"] == 1 for x in rows)
    hooks = [json.loads(x) for x in (tmp_path / "hooks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(hooks) == 2 and hooks[0]["event"] == "psi.drift.alert"


def test_dry_run_does_not_write_files(tmp_path):
    r = AlertRule(warn=0.1, alert=0.25, critical=0.5, sinks=("jsonl", "webhook"))
    state = AlertState(tmp_path / "state.json")
    alert = {
        "schema_version": 1, "alert_id": "id", "batch": "b", "column": "age",
        "display_name": "年龄", "psi": 0.9, "level": "critical", "threshold": 0.5,
        "reference_fingerprint": "f" * 64, "n_cur": 100, "synthetic": True, "note": "",
    }
    ctx = {
        "alerts_path": str(tmp_path / "alerts.jsonl"),
        "webhook_path": str(tmp_path / "hooks.jsonl"),
        "dry_run": True,
    }
    dispatch([alert], state=state, rule=r, ctx=ctx)
    assert not (tmp_path / "alerts.jsonl").exists()
    assert len(ctx["dry_webhooks"]) == 1
