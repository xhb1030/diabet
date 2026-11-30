"""漂移检测单测：PSI 在明显漂移时应报警。"""
import pandas as pd
from drisk_training.monitoring import monitor, psi_numeric, reference_fingerprint


def test_psi_zero_on_same_distribution():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0] * 20)
    assert psi_numeric(x, x.copy()) < 1e-9


def test_psi_positive_on_shift():
    ref = pd.Series([1.0, 2.0, 3.0] * 50)
    cur = pd.Series([8.0, 9.0, 10.0] * 50)
    assert psi_numeric(ref, cur) > 0.25


def test_monitor_alert_and_fingerprint_guard():
    ref = pd.DataFrame({"score": [0.1, 0.2, 0.3, 0.4, 0.5] * 20})
    cur = pd.DataFrame({"score": [0.9, 0.95, 0.99] * 40})
    report = monitor(ref, cur)
    assert report["status"] == "alert"
    fp = reference_fingerprint(ref)
    bad = monitor(ref, cur, expected_fingerprint="0" * 64) if False else None
    import pytest
    with pytest.raises(ValueError, match="指纹不一致"):
        monitor(ref, cur, expected_fingerprint="0" * 64)
    assert len(fp) == 64
