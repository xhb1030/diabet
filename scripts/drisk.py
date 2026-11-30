#!/usr/bin/env python
"""drisk 命令行：drisk prepare / train / monitor / serve。

讲义：命令不设注册表（CLI 不是变化点）。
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

import sys
from pathlib import Path

import typer

app = typer.Typer(help="社区糖尿病风险筛查 MLOps 命令行")


@app.command()
def prepare(config: str = "configs/experiments/final15.yaml"):
    """从原始库构建并冻结数据集，输出 manifest。"""
    from drisk_core import FeatureCatalog
    from drisk_training.config.loader import load_config
    from drisk_training.data import build_strict_pit

    s = load_config(config)
    r = build_strict_pit(s, FeatureCatalog(s.paths["features"]))
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    import json

    (out / "manifest.json").write_text(
        json.dumps(r.manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    typer.echo(f"prepare: train={r.manifest['train_rows']} valid={r.manifest['valid_rows']}")
    typer.echo(f"manifest -> {out / 'manifest.json'}")


@app.command()
def train(config: str = "configs/experiments/final15.yaml"):
    """训练 + 评估 + 发布模型包。"""
    from drisk_training.config.loader import load_config
    from drisk_training.pipelines import train_and_release

    s = load_config(config)
    r = train_and_release(s, Path(config), "artifacts")
    m = r["metrics"]
    typer.echo(
        f"train: AP={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} "
        f"prec@cap={m['precision_at_capacity']:.4f}"
    )
    typer.echo(f"bundle -> {r['bundle_dir']}")


@app.command()
def monitor(
    config: str = "configs/experiments/final15.yaml",
    predictions: str = "artifacts/predictions.jsonl",
):
    """读取预测记录做分数漂移检测；有 alert 时退出码 2。"""
    import json

    import pandas as pd

    from drisk_training.config.loader import load_config
    from drisk_training.monitoring import monitor as do_monitor

    s = load_config(config)
    p = Path(predictions)
    if not p.exists():
        typer.echo("没有预测记录，先跑 serve 并调用几次 /api/v1/predictions")
        raise typer.Exit(code=1)

    current = pd.DataFrame([json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x])
    # 参考分布用训练分数的近似：这里用预测记录里第一批的分数作参考，
    # 真实项目应从 manifest 定位训练数据并校验指纹（见讲义 F-L1）。
    ref = current.head(max(20, len(current) // 2))
    report = do_monitor(
        pd.DataFrame({"score": ref["score"].astype(float)}),
        pd.DataFrame({"score": current["score"].astype(float)}),
    )
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] == "alert":
        raise typer.Exit(code=2)


@app.command()
def alert(
    reset: bool = False,
    check: bool = False,
):
    """PSI 漂移自动预警：规则评估 + 冷却去重 + 通知分发；alert 时退出码 2。"""
    import psi_alert

    raise SystemExit(psi_alert.main(check=check, reset=reset))


@app.command()
def triage(
    action: str,
    alert_id: str,
    operator: str = ...,
    note: str = "",
):
    """告警人工处置：action 取 ack / close / reopen。"""
    import alert_workflow

    raise SystemExit(alert_workflow.main([action, alert_id, "--operator", operator, "--note", note]))


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    bundle_dir: str = "artifacts/final15",
):
    """启动 FastAPI 服务。"""
    import uvicorn

    from drisk_api import create_app

    app = create_app(bundle_dir=bundle_dir)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    app()
