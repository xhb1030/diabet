"""最小注册表：同类、可替换、会增长的东西进注册表。

讲义第 5 部分：必设 MODEL / DATASET_BUILDERS / METRICS / DECISION_POLICIES / GATES；
不设：命令行、标签定义、派生特征、推荐文案（业务口径只有一个，过度设计）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RegistryEntry:
    name: str
    fn: Callable[..., Any]
    description: str = ""


class Registry:
    """只做一件事：name -> entry，且重复注册直接报错（不许静默覆盖）。"""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[str, RegistryEntry] = {}

    def register(self, name: str, description: str = ""):
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            if name in self._entries:
                raise ValueError(f"{self.kind} 重复注册: {name}")
            self._entries[name] = RegistryEntry(name, fn, description)
            return fn

        return deco

    def get(self, name: str) -> RegistryEntry:
        if name not in self._entries:
            raise KeyError(f"未知 {self.kind}: {name!r}，可用: {sorted(self._entries)}")
        return self._entries[name]

    def __call__(self, name: str, *args: Any, **kwargs: Any) -> Any:
        return self.get(name).fn(*args, **kwargs)

    def names(self) -> list[str]:
        return sorted(self._entries)

    def __contains__(self, name: str) -> bool:
        return name in self._entries


MODELS = Registry("model")
DATASET_BUILDERS = Registry("dataset_builder")
METRICS = Registry("metric")
DECISION_POLICIES = Registry("decision_policy")
GATES = Registry("gate")
