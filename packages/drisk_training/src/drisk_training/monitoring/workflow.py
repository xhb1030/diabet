"""告警人工处置流程：确认 / 关闭 / 重开。

设计要点：

- **事件溯源**：唯一真相是追加写的 triage JSONL，当前状态由回放得出，
  不另存一份可被改坏的 mutable state 文件。
- **合法转移**：open --ack--> acknowledged --close--> closed；
  closed/acknowledged --reopen--> open。防止跳过确认直接关闭。
- **关闭即释放冷却**：告警关闭后从 AlertState 移除对应去重键，
  这样若漂移持续存在，下一轮仍会重新通知，不会被旧冷却永久静默。
- **稳定 ID**：沿用 make_alert 生成的 alert_id（batch|column|level|fingerprint），
  因此「已通知」与「冷却抑制」是同一条告警，可连续处置。

讲义 F-L1 的延伸：机器负责发现，人负责判断；两条链路都要留痕。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TRIAGE_SCHEMA_VERSION = 1
TRIAGE_STATES = ("open", "acknowledged", "closed")
TRIAGE_ACTIONS = ("ack", "close", "reopen")

_TRANSITIONS: dict[str, dict[str, str]] = {
    "open": {"ack": "acknowledged"},
    "acknowledged": {"close": "closed", "reopen": "open"},
    "closed": {"reopen": "open"},
}

_STATE_LABEL = {"open": "待处理", "acknowledged": "已确认", "closed": "已关闭"}
_ACTION_LABEL = {"ack": "确认", "close": "关闭", "reopen": "重开"}


class TriageError(ValueError):
    """非法状态转移或未知告警。"""


def next_state(current: str, action: str) -> str:
    if current not in _TRANSITIONS:
        raise TriageError(f"未知处置状态: {current}")
    if action not in TRIAGE_ACTIONS:
        raise TriageError(f"未知处置动作: {action}")
    if action not in _TRANSITIONS[current]:
        raise TriageError(
            f"非法转移: {current} --{action}--> ?；"
            f"当前状态允许: {sorted(_TRANSITIONS[current])}"
        )
    return _TRANSITIONS[current][action]


def state_label(state: str) -> str:
    return _STATE_LABEL.get(state, state)


def action_label(action: str) -> str:
    return _ACTION_LABEL.get(action, action)


class TriageLog:
    """追加写处置事件，状态由回放得到。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def state(self) -> dict[str, dict[str, Any]]:
        """回放事件 -> 每个 alert_id 的当前处置状态。"""
        states: dict[str, dict[str, Any]] = {}
        for ev in self.events():
            aid = ev["alert_id"]
            states[aid] = {
                "state": ev["to_state"],
                "operator": ev["operator"],
                "note": ev.get("note", ""),
                "updated_at": ev["at"],
                "actions": states.get(aid, {}).get("actions", 0) + 1,
            }
        return states

    def of(self, alert_id: str) -> dict[str, Any]:
        return self.state().get(alert_id, {"state": "open", "operator": "", "note": "",
                                           "updated_at": "", "actions": 0})

    def apply(
        self,
        alert_id: str,
        action: str,
        *,
        operator: str,
        note: str = "",
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """执行一次处置；非法转移抛 TriageError，不写日志。"""
        if not alert_id or not operator.strip():
            raise TriageError("alert_id 与 operator 均不能为空")
        if action not in TRIAGE_ACTIONS:
            raise TriageError(f"未知处置动作: {action}")
        current = self.of(alert_id)["state"]
        target = next_state(current, action)
        now = now or datetime.now(timezone.utc)
        event = {
            "schema_version": TRIAGE_SCHEMA_VERSION,
            "at": now.isoformat(),
            "alert_id": alert_id,
            "action": action,
            "from_state": current,
            "to_state": target,
            "operator": operator.strip(),
            "note": note.strip(),
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def history(self, alert_id: str | None = None) -> list[dict[str, Any]]:
        events = self.events()
        return [e for e in events if alert_id is None or e["alert_id"] == alert_id]


def load_alert_index(path: str | Path) -> dict[str, dict[str, Any]]:
    """读取 psi_alert.py 写出的告警索引：alert_id -> 可展示摘要。"""
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8") or "{}")
    return dict(raw.get("alerts", {}))


def apply_triage_summary(
    alerts: list[dict[str, Any]], states: dict[str, dict[str, Any]]
) -> dict[str, int]:
    """统计本轮告警的处置分布。"""
    out = {k: 0 for k in TRIAGE_STATES}
    for alert in alerts:
        st = states.get(alert["alert_id"], {}).get("state", "open")
        out[st] = out.get(st, 0) + 1
    return out


def release_cooldown(
    alert_state,
    alert_records: list[dict[str, Any]],
) -> list[str]:
    """关闭处置后释放这些告警的去重键，使持续漂移能在下一轮重新通知。"""
    from .alerts import dedup_key

    released: list[str] = []
    for rec in alert_records:
        key = dedup_key(rec["batch"], rec["column"], rec["level"])
        if key in alert_state.last_fired:
            alert_state.last_fired.pop(key)
            released.append(key)
    if released:
        alert_state.save()
    return released
