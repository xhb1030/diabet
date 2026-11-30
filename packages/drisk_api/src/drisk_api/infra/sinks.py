"""预测记录：带 schema 版本的 JSONL 追加文件。

讲义第 9 部分：服务只读模型包；写操作只有预测记录和审计两个追加文件。
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PREDICTION_SCHEMA_VERSION = 1


class PredictionSink:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> dict[str, Any]:
        row = {
            "schema_version": PREDICTION_SCHEMA_VERSION,
            "logged_at": datetime.now(timezone.utc).isoformat(),
            **record,
        }
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]
