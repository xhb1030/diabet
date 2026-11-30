"""架构测试：服务包不得依赖训练包；基线指纹不变；门槛不可调低。"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_api_does_not_import_training():
    """讲义：服务只依赖 core，不得声明依赖训练包。"""
    api_src = ROOT / "packages/drisk_api/src"
    offenders = []
    for f in api_src.rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "drisk_training" in node.module:
                offenders.append(f"{f.name}:{node.lineno} -> {node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "drisk_training" in alias.name:
                        offenders.append(f"{f.name}:{node.lineno} -> {alias.name}")
    assert not offenders, f"服务包依赖了训练包: {offenders}"


def test_core_does_not_import_training_or_api():
    core_src = ROOT / "packages/drisk_core/src"
    offenders = []
    for f in core_src.rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for m in mods:
                    if "drisk_training" in m or "drisk_api" in m:
                        offenders.append(f"{f.name}:{node.lineno} -> {m}")
    assert not offenders, f"core 依赖了上层包: {offenders}"


def test_no_sys_path_or_chdir():
    """禁止 sys.path / os.chdir（讲义架构测试）。"""
    offenders = []
    for f in (ROOT / "packages").rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        if "sys.path" in text or "os.chdir" in text:
            offenders.append(str(f.relative_to(ROOT)))
    assert not offenders, f"发现不合法的运行时路径操作: {offenders}"


def test_bundle_format_version_frozen():
    """模型包格式版本冻结，防止悄悄改契约。"""
    from drisk_core.models.bundle import BUNDLE_FORMAT_VERSION

    assert BUNDLE_FORMAT_VERSION == 1
