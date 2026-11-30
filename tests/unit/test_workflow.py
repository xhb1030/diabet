"""人工处置流程单测：状态机、事件溯源、冷却释放、索引汇总。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from drisk_training.monitoring import (
    AlertState,
    TriageError,
    TriageLog,
    apply_triage_summary,
    next_state,
    release_cooldown,
)


def _alert(aid="a1", batch="b", column="age", level="alert"):
    return {"alert_id": aid, "batch": batch, "column": column, "level": level}


def test_transition_matrix():
    assert next_state("open", "ack") == "acknowledged"
    assert next_state("acknowledged", "close") == "closed"
    assert next_state("closed", "reopen") == "open"
    assert next_state("acknowledged", "reopen") == "open"
    with pytest.raises(TriageError, match="非法转移"):
        next_state("open", "close")  # 不允许跳过确认
    with pytest.raises(TriageError, match="未知处置动作"):
        next_state("open", "bogus")


def test_event_sourcing_and_illegal_transition(tmp_path):
    log = TriageLog(tmp_path / "triage.jsonl")
    t0 = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)
    assert log.of("a1")["state"] == "open"

    log.apply("a1", "ack", operator="张三", note="已看板确认", now=t0)
    assert log.of("a1")["state"] == "acknowledged"
    assert log.of("a1")["operator"] == "张三"

    with pytest.raises(TriageError):
        log.apply("a1", "ack", operator="李四", now=t0)  # 重复确认非法

    log.apply("a1", "close", operator="张三", note="已联系业务核实", now=t0 + timedelta(minutes=5))
    assert log.of("a1")["state"] == "closed"
    assert log.of("a1")["actions"] == 2
    assert len(log.history("a1")) == 2
    assert log.history("a2") == []

    log.apply("a1", "reopen", operator="王五", note="再次出现", now=t0 + timedelta(hours=1))
    assert log.of("a1")["state"] == "open"
    events = [json.loads(x) for x in (tmp_path / "triage.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["action"] for e in events] == ["ack", "close", "reopen"]
    assert all(e["schema_version"] == 1 for e in events)


def test_release_cooldown_on_close(tmp_path):
    state = AlertState(tmp_path / "state.json")
    t0 = datetime(2026, 11, 30, tzinfo=timezone.utc)
    state.mark("b|age|alert", t0)
    state.mark("b|sbp|warn", t0)
    state.save()

    released = release_cooldown(state, [_alert(), _alert(aid="a2", column="sbp", level="warn")])
    assert set(released) == {"b|age|alert", "b|sbp|warn"}
    assert state.last_fired == {}


def test_triage_summary():
    alerts = [_alert("a1"), _alert("a2"), _alert("a3")]
    states = {"a1": {"state": "closed"}, "a2": {"state": "acknowledged"}}
    assert apply_triage_summary(alerts, states) == {
        "open": 1, "acknowledged": 1, "closed": 1
    }
