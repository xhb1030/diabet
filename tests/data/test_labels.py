"""数据测试：标签严格时点、没化验不等于阴性、已确诊排除、时点断言。"""

from __future__ import annotations

import pandas as pd

from drisk_training.data.labels import assign_labels


def make_data():
    visits = pd.DataFrame(
        [
            # 未确诊，窗口内有阳性化验 -> 1
            {"visit_id": "V1", "resident_id": "R1", "visit_date": "2024-01-01", "known_diabetes": 0},
            # 未确诊，窗口内无阳性 -> 0（但需成熟）
            {"visit_id": "V2", "resident_id": "R2", "visit_date": "2024-01-01", "known_diabetes": 0},
            # 已确诊 -> 排除
            {"visit_id": "V3", "resident_id": "R3", "visit_date": "2024-01-01", "known_diabetes": 1},
            # 未成熟（随访日期太晚）
            {"visit_id": "V4", "resident_id": "R4", "visit_date": "2025-12-01", "known_diabetes": 0},
        ]
    )
    labs = pd.DataFrame(
        [
            {"resident_id": "R1", "sample_date": "2024-02-01", "report_date": "2024-02-03",
             "fpg_mmol_l": 8.2, "hba1c_pct": 7.1},
        ]
    )
    return visits, labs


def test_label_positive_negative_excluded_immature():
    v, l = make_data()
    out = assign_labels(
        v, l, window_days=90, max_report_lag_days=30,
        fpg_pos=7.0, hba1c_pos=6.5, as_of="2025-06-30",
    )
    by_id = dict(zip(out["visit_id"], out["label"]))
    assert by_id["V1"] == 1, "窗口内阳性化验应判 1"
    assert by_id["V2"] == 0, "没化验不等于阴性，但窗口成熟且无阳性 -> 0"
    assert by_id["V3"] == -1, "已确诊应排除"
    assert by_id["V4"] == -1, "未成熟应排除"


def test_report_lag_respected():
    """报告日期晚于成熟期的化验不能用来打标签。"""
    v = pd.DataFrame(
        [{"visit_id": "V1", "resident_id": "R1", "visit_date": "2024-01-01", "known_diabetes": 0}]
    )
    # 采样在窗口内，但报告日期远超随访+120天
    l = pd.DataFrame(
        [{"resident_id": "R1", "sample_date": "2024-02-01", "report_date": "2025-01-01",
          "fpg_mmol_l": 9.0, "hba1c_pct": 8.0}]
    )
    out = assign_labels(
        v, l, window_days=90, max_report_lag_days=30,
        fpg_pos=7.0, hba1c_pos=6.5, as_of="2025-06-30",
    )
    assert out["label"].iloc[0] == 0


def test_no_leakage_from_known_diabetes():
    """known_diabetes 列不参与建模：它不在特征目录输入里。"""
    from drisk_core import FeatureCatalog

    cat = FeatureCatalog("configs/features.yaml")
    assert "known_diabetes" in cat.forbidden
    assert "known_diabetes" not in cat.input_names
