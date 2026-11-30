#!/usr/bin/env python
"""质量门：rt 检查 + pytest + 配置/数据契约冒烟，五步全绿才算过。"""

from __future__ import annotations

"""路径引导：让脚本在仓库根目录直接运行，不依赖 editable install 的 finder。"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
for _p in ("drisk_core", "drisk_training", "drisk_api"):
    _src = str(_ROOT / "packages" / _p / "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(name: str, cmd: list[str]) -> bool:
    print(f"\n>>> {name}")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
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
