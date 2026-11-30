#!/usr/bin/env python
"""PSI 漂移自动预警：可调度的一次检查 = 监控 -> 规则 -> 去重 -> 分发 -> 出看板。

用法：
  python scripts/psi_alert.py              # 正式跑一次，写 artifacts
  python scripts/psi_alert.py --check      # CI 用：不落盘，校验告警链路，退出码 0/1
  python scripts/psi_alert.py --reset      # 清空冷却状态后重跑（演示重复通知）

退出码：正式模式下出现真实（非构造）ALERT/CRITICAL 时为 2，与 drisk monitor 一致。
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
import warnings
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import yaml


def _load_inputs(root: Path):
    from drisk_core import FeatureCatalog, ModelBundle
    from drisk_training.config.loader import load_config
    from drisk_training.data import build_strict_pit
    from drisk_training.monitoring import load_rule

    mon = yaml.safe_load((root / "configs/monitoring.yaml").read_text(encoding="utf-8"))
    rule = load_rule(root / "configs/monitoring.yaml")
    settings = load_config(root / "configs/experiments/final15.yaml")
    catalog = FeatureCatalog(settings.paths["features"])
    built = build_strict_pit(settings, catalog)
    bundle = ModelBundle.load(root / mon["rule"]["bundle"])
    return mon, rule, settings, catalog, built, bundle


def _risk_score(bundle, frame: pd.DataFrame, cols: list[str]) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.Series(bundle.pipeline.predict_proba(frame[cols])[:, 1], index=frame.index)


def run_check(root: Path, *, check: bool, reset: bool) -> tuple[dict[str, Any], int]:
    from drisk_training.monitoring import (
        AlertState,
        TriageLog,
        apply_triage_summary,
        dispatch,
        evaluate,
        monitor,
        reference_fingerprint,
    )

    mon, rule, _settings, catalog, built, bundle = _load_inputs(root)
    cols = built.manifest["model_columns"]
    valid = built.valid.copy()
    valid["ym"] = valid["visit_date"].dt.to_period("M").astype(str)

    ref_month = mon["rule"]["reference_month"]
    ref_raw = valid[valid["ym"] == ref_month]
    if ref_raw.empty:
        raise ValueError(f"参考月无数据: {ref_month}")
    reference = ref_raw[cols].copy()
    reference["risk_score"] = _risk_score(bundle, ref_raw, cols)
    fingerprint = reference_fingerprint(reference)
    expected = mon["rule"]["reference_fingerprint"]
    if fingerprint != expected:
        raise ValueError(
            f"参考数据指纹不一致: 配置 {expected} 实际 {fingerprint}；拒绝在错误基线上告警"
        )

    art = root / "artifacts"
    art.mkdir(exist_ok=True)
    # check 模式用临时全新态：CI 必须可重复，不受上一轮冷却状态影响。
    state_path = art / "psi_alert_state_check.json" if check else art / "psi_alert_state.json"
    if check or reset:
        if state_path.exists():
            state_path.unlink()
    if reset and not check:
        for name in (
            "psi_alerts.jsonl", "psi_alert_webhook.jsonl", "psi_alert_triage.jsonl",
        ):
            log = art / name
            if log.exists():
                log.unlink()
    state = AlertState(state_path)
    triage_path = (
        art / "psi_alert_triage_check.jsonl" if check else art / "psi_alert_triage.jsonl"
    )
    if check and triage_path.exists():
        triage_path.unlink()
    triage = TriageLog(triage_path)

    now = datetime.now(timezone.utc)
    ctx: dict[str, Any] = {
        "alerts_path": str(art / "psi_alerts.jsonl"),
        "webhook_path": str(art / "psi_alert_webhook.jsonl"),
        "dry_run": check,
    }
    batches: list[dict[str, Any]] = []
    fired_all: list[dict[str, Any]] = []
    suppressed_all: list[dict[str, Any]] = []

    for cfg in mon["batches"]:
        month = cfg["month"]
        cur_raw = valid[valid["ym"] == month]
        if cur_raw.empty:
            raise ValueError(f"批次月无数据: {month}")
        current = cur_raw[cols].copy()
        current["risk_score"] = _risk_score(bundle, cur_raw, cols)
        shifts = cfg.get("shifts") or {}
        if shifts:
            for col, delta in shifts.items():
                if col in current.columns:
                    current[col] = current[col].astype(float) + float(delta)
        note = cfg.get("note", "")
        report = monitor(
            reference,
            current,
            warn=rule.warn,
            alert=rule.alert,
            expected_fingerprint=fingerprint,
        )
        candidates = evaluate(
            report,
            rule=rule,
            batch=cfg["name"],
            fingerprint=fingerprint,
            n_cur=len(current),
            display_name=catalog.display_name,
            synthetic=bool(cfg.get("synthetic", False)),
            note=note,
        )
        decided = dispatch(candidates, state=state, rule=rule, ctx=ctx, now=now)
        fired_all.extend(decided["fired"])
        suppressed_all.extend(decided["suppressed"])
        psi_sorted = sorted(report["psi"].items(), key=lambda kv: -kv[1])
        batches.append(
            {
                "name": cfg["name"],
                "note": note,
                "synthetic": bool(cfg.get("synthetic", False)),
                "n_cur": len(current),
                "status": report["status"],
                "psi": {k: round(v, 6) for k, v in psi_sorted},
                "display": {k: catalog.display_name(k) for k, _ in psi_sorted},
                "alert_columns": report["alert_columns"],
                "warn_columns": report["warn_columns"],
                "fired": decided["fired"],
                "suppressed": decided["suppressed"],
            }
        )

    # 人工处置状态注入：每条告警带当前 triage 状态；
    # 曾关闭但本轮再次触发的告警自动重开（关闭已释放冷却，说明漂移持续）。
    triage_states = triage.state()
    for batch in batches:
        for alert in batch["fired"]:
            if triage_states.get(alert["alert_id"], {}).get("state") == "closed" and not check:
                triage.apply(
                    alert["alert_id"], "reopen", operator="system(自动)",
                    note="漂移持续，本轮重新触发", now=now,
                )
                triage_states = triage.state()
        for key in ("fired", "suppressed"):
            for alert in batch[key]:
                st = triage_states.get(alert["alert_id"], {}).get("state", "open")
                alert["triage_state"] = st
                alert["triage_operator"] = triage_states.get(
                    alert["alert_id"], {}).get("operator", "")
                alert["triage_note"] = triage_states.get(alert["alert_id"], {}).get("note", "")

    alert_index = {
        a["alert_id"]: {
            "alert_id": a["alert_id"], "batch": a["batch"], "column": a["column"],
            "level": a["level"], "display_name": a["display_name"],
            "psi": a["psi"], "synthetic": a["synthetic"],
        }
        for b in batches for a in (b["fired"] + b["suppressed"])
    }

    max_psi_batch = max(batches, key=lambda b: max(b["psi"].values()))
    summary = {
        "batches": len(batches),
        "fired": len(fired_all),
        "suppressed": len(suppressed_all),
        "critical": sum(1 for a in fired_all if a["level"] == "critical"),
        "alert": sum(1 for a in fired_all if a["level"] == "alert"),
        "warn": sum(1 for a in fired_all if a["level"] == "warn"),
        "worst_batch": max_psi_batch["name"],
        "worst_psi": max(max_psi_batch["psi"].values()),
    }
    result: dict[str, Any] = {
        "generated_at": now.isoformat(),
        "mode": "check" if check else "run",
        "rule": {
            "warn": rule.warn,
            "alert": rule.alert,
            "critical": rule.critical,
            "min_rows": rule.min_rows,
            "cooldown_hours": rule.cooldown_hours,
            "sinks": list(rule.sinks),
        },
        "reference": {
            "month": ref_month,
            "rows": len(reference),
            "fingerprint": fingerprint,
        },
        "summary": summary,
        "triage": {
            "summary": apply_triage_summary(
                [a for b in batches for a in b["fired"]], triage_states
            ),
            "history": triage.history()[-20:],
        },
        "batches": batches,
    }

    if check:
        synthetic_fired = [
            a for b in batches if b["synthetic"] for a in b["fired"]
        ]
        real_fired = [a for b in batches if not b["synthetic"] for a in b["fired"]]
        ok = bool(synthetic_fired) and not real_fired
        result["check"] = {
            "ok": ok,
            "synthetic_fired": len(synthetic_fired),
            "real_fired": len(real_fired),
            "webhook_payloads": len(ctx.get("dry_webhooks", [])),
        }
        return result, (0 if ok else 1)

    (art / "psi_alert_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (art / "psi_alert_index.json").write_text(
        json.dumps({"alerts": alert_index}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    render_dashboard(result, art / "psi_alert_dashboard.html")

    real_alert = [
        a
        for b in batches
        if not b["synthetic"]
        for a in b["fired"]
        if a["level"] in ("alert", "critical")
    ]
    return result, (2 if real_alert else 0)


def render_dashboard(result: dict[str, Any], path: Path) -> None:
    payload = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    html = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>PSI 漂移自动预警</title>
<style>
:root{--ink:#1a2233;--muted:#5b677a;--line:#d9e0ea;--paper:#fff;--bg:#f4f6fa;--navy:#19324f;--gold:#b89047;--ok:#1e7a5a;--warn:#c98a1b;--alert:#c0392b;--crit:#7b1fa2}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:1100px;margin:28px auto;padding:0 20px}
h1{font:700 28px/1.3 Georgia,"SimSun",serif;color:var(--navy);margin:0 0 4px}
.sub{color:var(--muted);font-size:13px;margin-bottom:18px}
.card{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin-bottom:14px;box-shadow:0 2px 10px rgba(20,40,70,.05)}
h2{font:700 16px Georgia,"SimSun",serif;color:var(--navy);margin:0 0 10px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}
.kpi{border:1px solid var(--line);border-radius:8px;padding:12px;text-align:center;background:var(--paper)}
.kpi b{display:block;font:700 22px Georgia,serif;color:var(--navy)}
.kpi span{font-size:11px;color:var(--muted)}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:left}
th{background:#eef2f7;color:var(--navy);font-size:12px}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-weight:700;font-size:12px}
.ok{background:#e7f5ef;color:var(--ok)}.warn{background:#fdf3e0;color:var(--warn)}
.alert{background:#fdecea;color:var(--alert)}.critical{background:#f3e5f5;color:var(--crit)}
.note{background:#fffaf0;border-left:4px solid var(--gold);padding:9px 12px;font-size:13px;color:#5a4a2a;margin:8px 0}
.mono{font:12px ui-monospace,Consolas,monospace;color:var(--muted);word-break:break-all}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
code{background:#eef2f7;padding:1px 5px;border-radius:3px;font-size:12px}
footer{border-top:1px solid var(--line);margin-top:24px;padding-top:12px;color:var(--muted);font-size:12px}
@media(max-width:760px){.kpis,.grid{grid-template-columns:repeat(2,1fr)}}
</style></head><body><div class="wrap">
<header><h1>PSI 漂移自动预警</h1>
<div class="sub">规则引擎 · 冷却去重 · 通知分发 · 2026-11-30 · <span id="meta"></span></div></header>
<div class="kpis" id="kpis"></div>
<div class="card"><h2>预警规则与参考基线</h2><div id="rule"></div></div>
<div class="card"><h2>告警明细（已通知 / 已抑制）</h2><div id="alerts"></div></div>
<div class="card"><h2>人工确认 / 关闭流程</h2><div id="triage"></div></div>
<div class="card"><h2>批次 PSI 全表</h2><div id="batches"></div></div>
<footer>单文件、零外部依赖；告警记录位于 artifacts/psi_alerts.jsonl，处置留痕位于 psi_alert_triage.jsonl，webhook 为 dry-run 落文件。构造漂移仅用于验证链路，不计入真实告警。仅用于分诊练习，不构成诊断。</footer>
</div>
<script>
const D=__DATA__;
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const badge=l=>`<span class="badge ${l}">${l.toUpperCase()}</span>`;
$('meta').textContent='生成于 '+D.generated_at;
$('kpis').innerHTML=`
 <div class="kpi"><b>${D.summary.batches}</b><span>检查批次</span></div>
 <div class="kpi"><b>${D.summary.fired}</b><span>已通知告警</span></div>
 <div class="kpi"><b>${D.summary.suppressed}</b><span>冷却抑制</span></div>
 <div class="kpi"><b>${D.summary.critical}</b><span>CRITICAL 级别</span></div>`;
$('rule').innerHTML=`
 <div class="grid"><div><table><tr><th>级别</th><th>阈值</th><th>动作</th></tr>
 <tr><td>${badge('warn')}</td><td>PSI ≥ ${D.rule.warn}</td><td>记录 + 通知</td></tr>
 <tr><td>${badge('alert')}</td><td>PSI ≥ ${D.rule.alert}</td><td>记录 + 通知</td></tr>
 <tr><td>${badge('critical')}</td><td>PSI ≥ ${D.rule.critical}</td><td>记录 + 通知</td></tr>
 <tr><td>冷却窗口</td><td>${D.rule.cooldown_hours} h</td><td>同键去重</td></tr>
 <tr><td>最小样本</td><td>${D.rule.min_rows}</td><td>不足不判</td></tr></table></div>
 <div><table><tr><th>参考基线</th><th>值</th></tr>
 <tr><td>月份</td><td>${esc(D.reference.month)}</td></tr>
 <tr><td>样本数</td><td>${D.reference.rows.toLocaleString()}</td></tr>
 <tr><td>通知渠道</td><td>${esc(D.rule.sinks.join(' / '))}</td></tr></table>
 <div class="note">参考指纹 <span class="mono">${esc(D.reference.fingerprint)}</span> 不符即拒绝计算，防止基线错配仍告警。</div></div></div>`;
const fired=D.batches.flatMap(b=>b.fired.map(a=>({...a,batch:b.name})));
const supp=D.batches.flatMap(b=>b.suppressed.map(a=>({...a,batch:b.name})));
const stBadge=s=>`<span class="badge ${s==='closed'?'ok':s==='acknowledged'?'alert':'warn'}">${
 {open:'待处理',acknowledged:'已确认',closed:'已关闭'}[s]||s}</span>`;
const alertRow=(a,s)=>`<tr><td>${esc(a.fired_at.slice(0,19).replace('T',' '))}</td><td>${esc(a.batch)}</td>
 <td>${esc(a.display_name)} <span class="mono">${esc(a.column)}</span></td><td class="num">${a.psi.toFixed(6)}</td>
 <td>${badge(a.level)}</td><td>${s?'<span class="badge warn">COOLDOWN</span>':'已通知'}</td>
 <td>${stBadge(a.triage_state)}</td><td class="mono">${esc(a.alert_id)}</td></tr>`;
$('alerts').innerHTML=fired.length||supp.length?
 `<table><tr><th>时间</th><th>批次</th><th>特征</th><th>PSI</th><th>级别</th><th>通知</th><th>处置</th><th>告警 ID</th></tr>
  ${fired.map(a=>alertRow(a,false)).join('')}${supp.map(a=>alertRow(a,true)).join('')}</table>`
 :'<div class="note">本轮无告警：所有批次 PSI 均在 warn 阈值以下。</div>';
const ts=D.triage.summary, hist=D.triage.history;
$('triage').innerHTML=`
 <div class="note">状态机：<b>待处理</b> --确认--> <b>已确认</b> --关闭--> <b>已关闭</b>（关闭会释放冷却键，漂移持续则下一轮重新通知）；任意非待处理状态可<b>重开</b>。</div>
 <div class="kpis" style="grid-template-columns:repeat(3,1fr)">
  <div class="kpi"><b>${ts.open||0}</b><span>待处理</span></div>
  <div class="kpi"><b>${ts.acknowledged||0}</b><span>已确认</span></div>
  <div class="kpi"><b>${ts.closed||0}</b><span>已关闭</span></div></div>
 <div class="note"><b>CLI：</b><code>python scripts/alert_workflow.py list</code> ·
  <code>ack &lt;ID&gt; --operator 张三</code> ·
  <code>close &lt;ID&gt; --operator 张三 --note 已核实</code> ·
  <code>reopen &lt;ID&gt; --operator 李四</code> · 或 <code>drisk triage ...</code></div>
 ${hist.length?`<table><tr><th>时间</th><th>告警 ID</th><th>动作</th><th>状态变化</th><th>操作人 / 备注</th></tr>
  ${hist.map(e=>`<tr><td>${esc(e.at.slice(0,19).replace('T',' '))}</td><td class="mono">${esc(e.alert_id)}</td>
   <td>${esc(e.action)}</td><td>${esc(e.from_state)} → ${esc(e.to_state)}</td>
   <td>${esc(e.operator)} / ${esc(e.note||'—')}</td></tr>`).join('')}</table>`
  :'<div class="note">暂无人工处置记录。所有告警处于「待处理」。</div>'}`;
$('batches').innerHTML=D.batches.map(b=>{
 const vals=Object.entries(b.psi); const mx=Math.max(...vals.map(x=>x[1]),0.01);
 return `<div class="card" style="box-shadow:none"><h2>${esc(b.name)} ${badge(b.status==='alert'?'alert':b.status==='warn'?'warn':'ok')}
  ${b.synthetic?'<span class="badge critical">构造</span>':''}</h2>
  <div class="note">${esc(b.note)} · 当前批次 ${b.n_cur.toLocaleString()} 条</div>
  <table><tr><th>特征</th><th>PSI</th><th>级别</th><th>可视化</th></tr>
  ${vals.slice(0,8).map(([k,v])=>{const l=D.rule.critical<=v?'critical':D.rule.alert<=v?'alert':D.rule.warn<=v?'warn':'ok';
   return `<tr><td>${esc(b.display[k]||k)}</td><td class="num">${v.toFixed(6)}</td><td>${badge(l)}</td>
   <td><span style="display:inline-block;width:${Math.max(1,Math.min(100,v/mx*100))}%;height:8px;background:currentColor;color:var(--navy);border-radius:3px"></span></td></tr>`}).join('')}
  </table></div>`}).join('');
</script></body></html>
"""
    path.write_text(html.replace("__DATA__", payload), encoding="utf-8")


def main(check: bool = False, reset: bool = False) -> int:
    result, code = run_check(Path(__file__).resolve().parents[1], check=check, reset=reset)
    if check:
        c = result["check"]
        print(
            f"CHECK {'PASS' if c['ok'] else 'FAIL'}: "
            f"构造告警 {c['synthetic_fired']} 条，真实批次告警 {c['real_fired']} 条，"
            f"webhook dry-run {c['webhook_payloads']} 条"
        )
    else:
        s = result["summary"]
        print(
            f"PSI 预警完成：批次 {s['batches']}，已通知 {s['fired']}，"
            f"抑制 {s['suppressed']}，CRITICAL {s['critical']}；"
            f"报告 -> artifacts/psi_alert_report.json"
        )
        if code == 2:
            print("真实批次出现 ALERT/CRITICAL，退出码 2")
    return code


if __name__ == "__main__":
    raise SystemExit(main(check="--check" in sys.argv, reset="--reset" in sys.argv))
