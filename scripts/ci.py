#!/usr/bin/env python
"""质量门：rt 检查 + pytest + 配置/数据契约冒烟，七步全绿才算过。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 副本的三个 src 目录置于 sys.path 最前，避免 editable install 落到源项目。
SRC_PATHS = [
    str(ROOT / "packages" / p / "src")
    for p in ("drisk_core", "drisk_training", "drisk_api")
]
for _src in reversed(SRC_PATHS):
    if _src not in sys.path:
        sys.path.insert(0, _src)


def run(name: str, cmd: list[str]) -> bool:
    print(f"\n>>> {name}")
    # 子进程也要优先加载副本源码：PYTHONPATH 在 sys.path 中排在 site-packages 之前。
    env = os.environ.copy()
    inherited = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(SRC_PATHS + ([inherited] if inherited else []))
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        print(f"FAIL {name}")
        return False
    tail = r.stdout.strip().splitlines()[-6:]
    print("\n".join(tail))
    print(f"PASS {name}")
    return True


def main() -> int:
    steps = [
        ("配置加载", [sys.executable, "-c",
                   "from drisk_training.config.loader import load_config; "
                   "s=load_config('configs/experiments/final15.yaml'); "
                   "assert s.project['experiment']=='final15'; print('config ok')"]),
        ("单元测试+架构+数据+集成", [sys.executable, "-m", "pytest", "tests", "-q"]),
        ("模型包校验", [sys.executable, "-c",
                    "from drisk_core import FeatureCatalog, ModelBundle, feature_code_hash; "
                    "b=ModelBundle.load('artifacts/final15'); "
                    "b.verify(FeatureCatalog('configs/features.yaml').catalog_hash(), "
                    "feature_code_hash()); print('bundle ok')"]),
        ("SHAP 可加性", [sys.executable, "-c",
                     "import numpy as np; from drisk_core import explain_linear; "
                     "e=explain_linear(np.array([.5,-.3]),.1,np.array([2.,1.]),('a','b')); "
                     "assert e.additive_error()<1e-9; print('additivity ok')"]),
        ("HistGBDT 包与树解释冒烟", [sys.executable, "scripts/smoke_histgbdt.py"]),
        ("PSI 自动预警链路", [sys.executable, "scripts/psi_alert.py", "--check"]),
        ("告警人工处置流程", [sys.executable, "scripts/alert_workflow.py", "--check"]),
    ]
    ok = all(run(n, c) for n, c in steps)
    print("\n" + ("质量门全绿 ✅" if ok else "质量门未通过 ❌"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
