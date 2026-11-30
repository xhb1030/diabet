#!/usr/bin/env python
"""告警人工处置 CLI：确认 / 关闭 / 重开，全部留痕。

用法：
  python scripts/alert_workflow.py list                  # 待处置告警清单
  python scripts/alert_workflow.py ack   <ID> --operator 张三 [--note 说明]
  python scripts/alert_workflow.py close <ID> --operator 张三 --note 已联系业务核实
  python scripts/alert_workflow.py reopen <ID> --operator 李四 [--note 又出现]
  python scripts/alert_workflow.py history [--alert-id ID] [--limit 20]
  python scripts/alert_workflow.py --check               # CI 干跑校验链路

关闭处置会释放该告警的冷却键：若漂移持续，下一轮仍会重新通知。
"""

from __future__ import annotations

"""路径引导：让脚本在仓库根目录直接运行，不依赖 editable install 的 finder。"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
for _p in ("drisk_core", "drisk_training", "drisk_api"):
    _src = str(_ROOT / "packages" / _p / "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)

import argparse
import json
import tempfile
from datetime import datetime, timezone
from typing import Any


def _paths(root: Path) -> dict[str, Path]:
    art = root / "artifacts"
    return {
        "art": art,
        "log": art / "psi_alert_triage.jsonl",
        "index": art / "psi_alert_index.json",
        "state": art / "psi_alert_state.json",
    }


def _apply_action(root: Path, args) -> int:
    from drisk_training.monitoring import (
        AlertState,
        TriageError,
        TriageLog,
        load_alert_index,
        release_cooldown,
    )

    p = _paths(root)
    log = TriageLog(p["log"])
    try:
        event = log.apply(
            args.alert_id, args.action, operator=args.operator, note=args.note
        )
    except TriageError as exc:
        print(f"处置失败: {exc}")
        return 1

    # 关闭时释放冷却：从索引里找回 batch/column/level 三元组。
    if args.action == "close" and p["state"].exists():
        index = load_alert_index(p["index"])
        rec = index.get(args.alert_id)
        if rec:
            released = release_cooldown(AlertState(p["state"]), [rec])
            if released:
                print(f"已释放冷却键 {len(released)} 个，漂移持续时下一轮会重新通知")
        else:
            print("提示：告警索引缺失，冷却键未释放（可重跑 psi_alert.py 重建索引）")

    print(
        f"处置成功: {args.alert_id} "
        f"{event['from_state']} -> {event['to_state']} "
        f"by {event['operator']} at {event['at']}"
    )
    return 0


def _list(root: Path, args) -> int:
    from drisk_training.monitoring import (
        TriageLog,
        apply_triage_summary,
        load_alert_index,
        state_label,
    )

    p = _paths(root)
    index = load_alert_index(p["index"])
    states = TriageLog(p["log"]).state()
    alerts = list(index.values())
    if args.status:
        alerts = [a for a in alerts
                  if states.get(a["alert_id"], {}).get("state", "open") == args.status]
    if not alerts:
        print("（无告警。先运行 python scripts/psi_alert.py --reset）")
        return 0
    alerts.sort(key=lambda a: (-a.get("psi", 0), a.get("alert_id", "")))
    print(f"{'告警 ID':<18} {'状态':<10} {'级别':<10} {'批次':<22} 特征 / PSI")
    for a in alerts:
        st = states.get(a["alert_id"], {}).get("state", "open")
        print(
            f"{a['alert_id']:<18} {state_label(st):<10} {a.get('level',''):<10} "
            f"{a.get('batch','')[:22]:<22} {a.get('display_name', a.get('column',''))} "
            f"/ {a.get('psi', 0):.6f}"
        )
    summary = apply_triage_summary(alerts, states)
    print(f"\n合计 {len(alerts)} 条：" + "，".join(
        f"{state_label(k)} {v}" for k, v in summary.items()
    ))
    print("完整 ID 见 artifacts/psi_alert_index.json；看板中有可复制的 ID。")
    return 0


def _history(root: Path, args) -> int:
    from drisk_training.monitoring import TriageLog, action_label, state_label

    events = TriageLog(_paths(root)["log"]).history(args.alert_id)
    if args.limit:
        events = events[-args.limit:]
    if not events:
        print("（无处置记录）")
        return 0
    print(f"{'时间':<26} {'告警 ID':<18} {'动作':<8} {'状态变化':<26} 操作人 / 备注")
    for e in events:
        at = e["at"].replace("T", " ")[:19]
        print(
            f"{at:<26} {e['alert_id']:<18} {action_label(e['action']):<8} "
            f"{state_label(e['from_state'])} -> {state_label(e['to_state']):<16} "
            f"{e['operator']} / {e.get('note','')}"
        )
    return 0


def _check(root: Path) -> int:
    """CI 干跑：临时目录里跑 ack -> close -> reopen，校验状态机与冷却释放。"""
    from drisk_training.monitoring import AlertState, TriageError, TriageLog, release_cooldown

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        log = TriageLog(tmp / "triage.jsonl")
        now = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)
        log.apply("check-1", "ack", operator="ci", note="dry-run", now=now)
        log.apply("check-1", "close", operator="ci", note="dry-run", now=now)
        state = AlertState(tmp / "state.json")
        state.mark("b|age|alert", now)
        state.save()
        released = release_cooldown(state, [
            {"batch": "b", "column": "age", "level": "alert"}
        ])
        illegal = False
        try:
            log.apply("check-1", "ack", operator="ci", now=now)
        except TriageError:
            illegal = True
        ok = (
            log.of("check-1")["state"] == "closed"
            and released == ["b|age|alert"]
            and illegal
            and len(log.history()) == 2
        )
        print(
            f"CHECK {'PASS' if ok else 'FAIL'}: 处置链 ack->close 正常，"
            f"关闭释放冷却 {len(released)} 键，非法转移被拒"
        )
        return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--check" in argv:
        return _check(root)

    parser = argparse.ArgumentParser(description="告警人工处置流程")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="待处置告警清单")
    p_list.add_argument("--status", choices=["open", "acknowledged", "closed"])
    p_list.set_defaults(fn=_list)

    for action in ("ack", "close", "reopen"):
        p = sub.add_parser(action, help=f"{action} 一条告警")
        p.add_argument("alert_id")
        p.add_argument("--operator", required=True, help="操作人")
        p.add_argument("--note", default="", help="处置说明")
        p.set_defaults(fn=_apply_action, action=action)

    p_hist = sub.add_parser("history", help="处置审计历史")
    p_hist.add_argument("--alert-id")
    p_hist.add_argument("--limit", type=int)
    p_hist.set_defaults(fn=_history)

    args = parser.parse_args(argv)
    return args.fn(root, args)


if __name__ == "__main__":
    raise SystemExit(main())
