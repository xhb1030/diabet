"""可观测性基础：日志与计时。"""
import time
from contextlib import contextmanager


@contextmanager
def timed(emitter=None, name: str = "step"):
    """记录耗时；emitter 有 emit_metrics(dict) 时写入。"""
    start = time.perf_counter()
    try:
        yield
    finally:
        ms = (time.perf_counter() - start) * 1000
        if emitter is not None and hasattr(emitter, "emit_metrics"):
            emitter.emit_metrics({f"timing.{name}_ms": ms})
