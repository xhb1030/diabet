"""类别编码：训练与服务共用同一套映射，且对脏数据宽容（可计数、可测试）。

讲义 A4/C-L1b：API 请求模型由特征目录生成 categories 枚举；但原始库里有
中英文混写、大小写、尾空格（如 'never '、'从不'），清洗规则要能数出来改了几条。
"""

from __future__ import annotations

import pandas as pd

# 吸烟：多种写法归一到 never/former/current
SMOKING_MAP = {
    "never": 0, "从不": 0, "不吸": 0,
    "former": 1, "已戒": 1, "戒烟": 1,
    "current": 2, "吸烟": 2, "现吸": 2,
}
DRINKING_MAP = {
    "never": 0, "不喝": 0, "从不": 0,
    "occasional": 1, "偶尔": 1,
    "frequent": 2, "经常": 2, "频繁": 2,
}
VEG_FRUIT_MAP = {0: 0, 1: 1, 2: 2, "low": 0, "medium": 1, "high": 2, "少": 0, "中": 1, "多": 2}
YES_NO_MAP = {"yes": 1, "y": 1, "是": 1, "no": 0, "n": 0, "否": 0, "unknown": 0, "未知": 0}


def normalize_token(value) -> str:
    """去掉首尾空格并转小写，让 'Never'/'never ' 都归一。"""
    return str(value).strip().lower()


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """在副本上把类别列编码为数值列，返回 (df, 每列改写计数)。"""
    out = df.copy()
    changes: dict[str, int] = {}

    def apply_map(series: pd.Series, mapping: dict) -> pd.Series:
        norm = series.map(lambda v: normalize_token(v) if isinstance(v, str) else v)
        encoded = norm.map(mapping)
        # 整数/浮点原值也在 mapping 里时（如 veg_fruit 0/1），直接按原值再映射一次
        encoded = encoded.where(encoded.notna(), series.map(mapping))
        changes_count = int((encoded.isna() & series.notna()).sum())
        return encoded.astype(float), changes_count

    for col, mapping in [
        ("smoking_status", SMOKING_MAP),
        ("drinking_freq", DRINKING_MAP),
        ("veg_fruit_daily", VEG_FRUIT_MAP),
        ("family_history_dm", YES_NO_MAP),
    ]:
        if col in out:
            encoded, n = apply_map(out[col], mapping)
            out[f"{col}_code"] = encoded
            changes[col] = n

    # 已经是 0/1 的二元列直接转 float
    for col in [
        "hypertension_dx", "hyperlipidemia_dx", "gdm_history",
        "polyuria", "polydipsia", "weight_loss_unexplained",
    ]:
        if col in out:
            out[f"{col}_code"] = pd.to_numeric(out[col], errors="coerce").astype(float)

    if "gender" in out:
        out["gender_code"] = out["gender"].map(
            lambda v: {"m": 0, "male": 0, "男": 0, "f": 1, "female": 1, "女": 1}.get(
                normalize_token(v), float("nan")
            )
        ).astype(float)

    return out, changes
