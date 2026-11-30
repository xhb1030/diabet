"""PSI 漂移自动预警：规则分级 + 冷却去重 + 通知分发。

监控层（drift.py）只负责算 PSI 和给出 ok/warn/alert 状态；
本模块负责「算完之后怎么办」：

- 规则：把 PSI 映射为 ok / warn / alert / critical 四级，含最小样本量护栏；
- 去重：同一批次同一列同一级别在冷却窗口内只通知一次（AlertState）；
- 分发：通知渠道进注册表，console / jsonl / webhook(dry-run) 可替换；
- 留痕：告警记录带 schema 版本，追加写 JSONL，可回溯。

讲义 F-L1：参考指纹不符时拒绝运行；这里沿用同一约束（由 monitor 保证）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from drisk_core.core.registry import Registry

ALERT_SCHEMA_VERSION = 1
LEVELS = ("ok", "warn", "alert", "critical")


@dataclass(frozen=True)
class AlertRule:
    """预警口径：全部来自配置，不在代码里写死数字。"""

    warn: float = 0.10
    alert: float = 0.25
    critical: float = 0.50
    min_rows: int = 30
    cooldown_hours: float = 24.0
    sinks: tuple[str, ...] = ("console", "jsonl")

    def __post_init__(self) -> None:
        if not (0 < self.warn <= self.alert <= self.critical):
            raise ValueError(f"阈值必须满足 0 < warn <= alert <= critical: {self}")
        if self.min_rows < 1:
            raise ValueError(f"min_rows 必须 >= 1: {self.min_rows}")
        if self.cooldown_hours < 0:
            raise ValueError(f"cooldown_hours 不能为负: {self.cooldown_hours}")

    def level_of(self, psi: float) -> str:
        if psi >= self.critical:
            return "critical"
        if psi >= self.alert:
            return "alert"
        if psi >= self.warn:
            return "warn"
        return "ok"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AlertRule":
        return cls(
            warn=float(raw["warn"]),
            alert=float(raw["alert"]),
            critical=float(raw["critical"]),
            min_rows=int(raw.get("min_rows", 30)),
            cooldown_hours=float(raw.get("cooldown_hours", 24.0)),
            sinks=tuple(raw.get("sinks", ["console", "jsonl"])),
        )


def load_rule(path: str | Path) -> AlertRule:
    """读取 monitoring.yaml 的 rule 段。批次段由 runner 读取。"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return AlertRule.from_dict(raw["rule"])


def dedup_key(batch: str, column: str, level: str) -> str:
    return f"{batch}|{column}|{level}"


def make_alert(
    *,
    batch: str,
    column: str,
    display_name: str,
    psi: float,
    level: str,
    rule: AlertRule,
    fingerprint: str,
    n_cur: int,
    synthetic: bool,
    note: str = "",
) -> dict[str, Any]:
    """构造一条带稳定 ID 的告警记录（ID 与触发时刻无关，便于对账）。"""
    seed = "|".join([batch, column, level, fingerprint])
    alert_id = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    threshold = {
        "warn": rule.warn,
        "alert": rule.alert,
        "critical": rule.critical,
    }[level]
    return {
        "schema_version": ALERT_SCHEMA_VERSION,
        "alert_id": alert_id,
        "batch": batch,
        "column": column,
        "display_name": display_name,
        "psi": round(float(psi), 6),
        "level": level,
        "threshold": threshold,
        "reference_fingerprint": fingerprint,
        "n_cur": int(n_cur),
        "synthetic": bool(synthetic),
        "note": note,
    }


class AlertState:
    """冷却状态：记录每个去重键上次通知时间，避免同一次漂移刷屏。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.last_fired: dict[str, str] = {}
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            self.last_fired = dict(raw.get("last_fired", {}))

    def in_cooldown(self, key: str, now: datetime, hours: float) -> bool:
        last = self.last_fired.get(key)
        if last is None:
            return False
        try:
            last_dt = datetime.fromisoformat(last)
        except ValueError:
            return False
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
        return now - last_dt < timedelta(hours=hours)

    def mark(self, key: str, now: datetime) -> None:
        self.last_fired[key] = now.isoformat()

    def save(self) -> None:
        payload = {
            "schema_version": ALERT_SCHEMA_VERSION,
            "last_fired": self.last_fired,
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


ALERT_SINKS = Registry("alert_sink")


@ALERT_SINKS.register("console", "控制台打印告警摘要")
def console_sink(alert: dict[str, Any], ctx: dict[str, Any]) -> None:
    print(
        f"[{alert['level'].upper()}] {alert['batch']} · "
        f"{alert['display_name']}({alert['column']}) "
        f"PSI={alert['psi']:.6f} >= {alert['threshold']:.2f} "
        f"id={alert['alert_id']}"
    )


@ALERT_SINKS.register("jsonl", "追加写告警记录 JSONL")
def jsonl_sink(alert: dict[str, Any], ctx: dict[str, Any]) -> None:
    path = Path(ctx["alerts_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"fired_at": ctx["now"].isoformat(), **alert}
    if ctx.get("dry_run"):
        ctx.setdefault("dry_rows", []).append(row)
        return
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


@ALERT_SINKS.register("webhook", "webhook dry-run：落地成文件，不发网络请求")
def webhook_sink(alert: dict[str, Any], ctx: dict[str, Any]) -> None:
    path = Path(ctx["webhook_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "event": "psi.drift.alert",
        "delivered_at": ctx["now"].isoformat(),
        "data": alert,
        "target": "dry-run://local-file",
    }
    if ctx.get("dry_run"):
        ctx.setdefault("dry_webhooks", []).append(payload)
        return
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def evaluate(
    report: dict[str, Any],
    *,
    rule: AlertRule,
    batch: str,
    fingerprint: str,
    n_cur: int,
    display_name,
    synthetic: bool = False,
    note: str = "",
) -> list[dict[str, Any]]:
    """把 monitor() 的 PSI 报告映射成待分发告警（仅 >= warn 的列）。"""
    out: list[dict[str, Any]] = []
    if n_cur < rule.min_rows:
        return out
    for column, psi in report["psi"].items():
        level = rule.level_of(float(psi))
        if level == "ok":
            continue
        out.append(
            make_alert(
                batch=batch,
                column=column,
                display_name=display_name(column),
                psi=float(psi),
                level=level,
                rule=rule,
                fingerprint=fingerprint,
                n_cur=n_cur,
                synthetic=synthetic,
                note=note,
            )
        )
    out.sort(key=lambda a: (-a["psi"], a["column"]))
    return out


def dispatch(
    alerts: list[dict[str, Any]],
    *,
    state: AlertState,
    rule: AlertRule,
    ctx: dict[str, Any],
    now: datetime | None = None,
) -> dict[str, Any]:
    """冷却去重后分发告警；返回 fired / suppressed 明细。"""
    now = now or datetime.now(timezone.utc)
    fired: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    for alert in alerts:
        key = dedup_key(alert["batch"], alert["column"], alert["level"])
        if state.in_cooldown(key, now, rule.cooldown_hours):
            suppressed.append({**alert, "suppressed_reason": "cooldown"})
            continue
        row = {"fired_at": now.isoformat(), **alert}
        ctx["now"] = now
        for sink in rule.sinks:
            ALERT_SINKS(sink, row, ctx)
        state.mark(key, now)
        fired.append(row)
    if not ctx.get("dry_run"):
        state.save()
    return {
        "fired": fired,
        "suppressed": suppressed,
        "fired_at": now.isoformat(),
        "cooldown_hours": rule.cooldown_hours,
    }
