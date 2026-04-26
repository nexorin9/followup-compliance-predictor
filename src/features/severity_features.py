"""
特征工程引擎 — 疾病严重度代理特征
从现有字段构建疾病严重度代理特征：多诊断标记、ICU 转入标记、特殊操作标记、费用异常标记
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple


def mark_high_cost(cost: float, threshold: float = 50000) -> int:
    """
    标记高费用患者

    Args:
        cost: 总费用
        threshold: 高费用阈值，默认 50000

    Returns:
        int: 1 表示高费用，0 表示正常
    """
    return 1 if cost >= threshold else 0


def mark_long_los(los: int, threshold: int = 14) -> int:
    """
    标记超长住院患者

    Args:
        los: 住院天数
        threshold: 超长住院阈值，默认 14 天

    Returns:
        int: 1 表示超长住院，0 表示正常
    """
    return 1 if los >= threshold else 0


def mark_complex_diagnosis(
    procedure_count: int,
    secondary_count: int = 0
) -> int:
    """
    标记复杂病例（手术数量多 + 次诊多）

    Args:
        procedure_count: 手术数量
        secondary_count: 次要诊断数量（可从 diagnosis 字段解析）

    Returns:
        int: 1 表示复杂病例，0 表示普通病例
    """
    # 多手术（>=3）或多次要诊断（>=2）视为复杂
    return 1 if (procedure_count >= 3 or secondary_count >= 2) else 0


def mark_icu_transfer(icu_flag) -> int:
    """
    标记 ICU 转入患者

    Args:
        icu_flag: ICU 标记（0/1 或字符串）

    Returns:
        int: 1 表示有 ICU 经历，0 表示无
    """
    if pd.isna(icu_flag):
        return 0
    if isinstance(icu_flag, (int, float)):
        return 1 if icu_flag > 0 else 0
    if isinstance(icu_flag, str):
        icu_lower = str(icu_flag).lower().strip()
        if icu_lower in ('yes', 'true', '是', '有', '1'):
            return 1
        elif icu_lower in ('no', 'false', '否', '无', '0'):
            return 0
    return 0


def mark_high_drug_ratio(drug_cost_ratio: float, threshold: float = 0.6) -> int:
    """
    标记高药品费用比例患者
    高药品比例可能提示病情复杂或合并用药多

    Args:
        drug_cost_ratio: 药品费用占总费用比例
        threshold: 高药品比例阈值，默认 0.6

    Returns:
        int: 1 表示高药品比例，0 表示正常
    """
    if pd.isna(drug_cost_ratio):
        return 0
    return 1 if drug_cost_ratio >= threshold else 0


def extract_secondary_count(diagnosis: str) -> int:
    """
    从诊断字符串中提取次要诊断数量

    Args:
        diagnosis: 诊断字符串（多诊断以分号分隔）

    Returns:
        int: 次要诊断数量（总诊断数 - 1，因为第一个是主诊断）
    """
    if pd.isna(diagnosis) or diagnosis == '':
        return 0
    parts = diagnosis.split(';')
    # 减去主诊断后剩余为次要诊断
    return max(0, len(parts) - 1)


def compute_severity_index(
    procedure_count: int,
    los: int,
    total_cost: float,
    drug_cost_ratio: float,
    icu_flag: int,
    secondary_count: int
) -> float:
    """
    计算综合严重度指数（0-1 之间的连续分数）

    各维度加权组合：
    - 手术数量（反映操作复杂度）：权重 0.25
    - 住院天数（反映病情迁延）：权重 0.20
    - 费用水平（反映资源消耗）：权重 0.20
    - ICU 标记（反映危重程度）：权重 0.20
    - 药品比例（反映用药复杂度）：权重 0.15

    Args:
        procedure_count: 手术数量
        los: 住院天数
        total_cost: 总费用
        drug_cost_ratio: 药品费用比例
        icu_flag: ICU 标记（0/1）
        secondary_count: 次要诊断数量

    Returns:
        float: 严重度指数（0-1），越高表示病情越严重
    """
    # 手术数量得分（0-8 -> 0-1）
    procedure_score = min(procedure_count / 8.0, 1.0) * 0.25

    # 住院天数得分（1-45 -> 0-1）
    los_score = min(los / 45.0, 1.0) * 0.20

    # 费用得分（1000-80000 -> 0-1，取对数压缩）
    cost_score = (np.log1p(total_cost) / np.log1p(80000)) * 0.20

    # ICU 标记得分（直接 0/1）
    icu_score = icu_flag * 0.20

    # 药品比例得分（0.1-0.8 -> 0-1）
    drug_score = ((drug_cost_ratio - 0.1) / 0.7) * 0.15 if drug_cost_ratio >= 0.1 else 0

    # 次要诊断得分（0-3+ -> 0-1）
    secondary_score = min(secondary_count / 3.0, 1.0) * 0.0  # 暂不单独计权重，已在手术复杂度中体现

    total_score = procedure_score + los_score + cost_score + icu_score + drug_score

    return round(total_score, 4)


def build_severity_proxies(patients_df: pd.DataFrame) -> pd.DataFrame:
    """
    从患者基础数据构建疾病严重度代理特征

    Args:
        patients_df: 患者 DataFrame，需包含必要字段

    Returns:
        pd.DataFrame: 添加了严重度代理特征的 DataFrame（以 patient_id 为索引）
    """
    if patients_df is None or patients_df.empty:
        return pd.DataFrame(columns=[
            'patient_id',
            'high_cost_flag',
            'long_los_flag',
            'complex_case_flag',
            'icu_transfer_flag',
            'high_drug_ratio_flag',
            'secondary_count',
            'severity_index'
        ]).set_index('patient_id')

    df = patients_df.copy()

    # 提取次要诊断数量
    df['secondary_count'] = df['diagnosis'].apply(extract_secondary_count)

    # 各项二值标记
    df['high_cost_flag'] = df['total_cost'].apply(mark_high_cost)
    df['long_los_flag'] = df['los'].apply(mark_long_los)
    df['complex_case_flag'] = df.apply(
        lambda row: mark_complex_diagnosis(
            row['procedure_count'],
            row['secondary_count']
        ),
        axis=1
    )
    df['icu_transfer_flag'] = df['icu_flag'].apply(mark_icu_transfer)
    df['high_drug_ratio_flag'] = df['drug_cost_ratio'].apply(mark_high_drug_ratio)

    # 计算综合严重度指数
    df['severity_index'] = df.apply(
        lambda row: compute_severity_index(
            row['procedure_count'],
            row['los'],
            row['total_cost'],
            row['drug_cost_ratio'],
            row['icu_transfer_flag'],
            row['secondary_count']
        ),
        axis=1
    )

    # 选择严重度特征列（不重复 patient_id 原列）
    severity_cols = [
        'patient_id',
        'high_cost_flag',
        'long_los_flag',
        'complex_case_flag',
        'icu_transfer_flag',
        'high_drug_ratio_flag',
        'secondary_count',
        'severity_index'
    ]

    # 确保 patient_id 是索引
    result = df[severity_cols].set_index('patient_id')

    return result


def get_feature_names() -> List[str]:
    """
    获取严重度代理特征列表

    Returns:
        List[str]: 特征名称列表
    """
    return [
        'high_cost_flag',
        'long_los_flag',
        'complex_case_flag',
        'icu_transfer_flag',
        'high_drug_ratio_flag',
        'secondary_count',
        'severity_index'
    ]


def get_binary_feature_names() -> List[str]:
    """
    获取二值严重度特征列表（用于建模）

    Returns:
        List[str]: 二值特征名称列表
    """
    return [
        'high_cost_flag',
        'long_los_flag',
        'complex_case_flag',
        'icu_transfer_flag',
        'high_drug_ratio_flag'
    ]