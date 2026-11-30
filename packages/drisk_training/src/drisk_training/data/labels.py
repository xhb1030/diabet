"""标签定义：严格时点（strict point-in-time）。

讲义 K1/K4/K5/K11：
- 已确诊的人不参与筛查（known_diabetes=1 排除）；
- 没化验不等于阴性（只有阳性化验才判 1，未化验且窗口内无证据 = 0 需成熟期截断）；
- 报告延迟：化验报告日期可能晚于采样日期，标签必须用报告日期判断；
- 成熟期截断：随访日期 + window_days + max_report_lag_days 之后才算可评估。
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd


def parse_date(value: str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(value)


def assign_labels(
    visits: pd.DataFrame,
    labs: pd.DataFrame,
    *,
    window_days: int,
    max_report_lag_days: int,
    fpg_pos: float,
    hba1c_pos: float,
    as_of: str,
) -> pd.DataFrame:
    """对每次随访打标签，返回带 label / label_usable / label_date 的副本。

    阳性定义：随访后 window_days 内的化验报告，满足 fpg >= fpg_pos 或
    hba1c >= hba1c_pos，且报告日期不晚于随访日期 + window_days + max_report_lag_days。
    阴性定义：窗口已完全成熟（可评估日期 <= as_of）且窗口内无阳性化验。
    """
    v = visits.copy()
    v["visit_date"] = pd.to_datetime(v["visit_date"])
    labs = labs.copy()
    labs["sample_date"] = pd.to_datetime(labs["sample_date"])
    labs["report_date"] = pd.to_datetime(labs["report_date"])
    as_of_ts = pd.Timestamp(as_of)

    # 目标人群：未确诊（K1）
    v["eligible"] = v["known_diabetes"].fillna(0).astype(int) == 0

    # 可评估日期：随访 + 窗口 + 报告延迟
    v["label_date"] = v["visit_date"] + timedelta(days=window_days + max_report_lag_days)
    v["mature"] = v["label_date"] <= as_of_ts

    # 窗口内阳性化验：sample_date 在 (visit_date, visit_date+window]，report_date 在成熟期前
    pos = labs[
        (labs["fpg_mmol_l"] >= fpg_pos) | (labs["hba1c_pct"] >= hba1c_pos)
    ].copy()

    # 用 merge_asof 找每个随访之后最近的阳性化验（按 resident_id + 时间）
    v = v.sort_values("visit_date").reset_index(drop=True)
    pos = pos.sort_values("sample_date").reset_index(drop=True)

    v["label_usable"] = v["eligible"] & v["mature"]

    # 逐居民检查窗口内阳性（按居民分组避免笛卡尔积）
    pos_by_resident = {rid: g for rid, g in pos.groupby("resident_id")}
    window = timedelta(days=window_days)
    labels: list[int] = []
    for row in v.itertuples(index=False):
        p = pos_by_resident.get(row.resident_id)
        if p is None:
            labels.append(0)
            continue
        upper_dt = row.visit_date + window
        in_window = p[
            (p["sample_date"] > row.visit_date)
            & (p["sample_date"] <= upper_dt)
            & (p["report_date"] <= row.label_date)
        ]
        labels.append(int(len(in_window) > 0))
    v["label"] = labels

    # 未成熟或已确诊的样本不参与训练/评估
    v.loc[~v["label_usable"], "label"] = -1
    return v
