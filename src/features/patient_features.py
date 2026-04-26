"""
特征工程引擎 — 患者基础特征
从患者基础数据中提取预测特征：年龄分段、住院天数分段、费用分段、手术数量、ICU 标记、诊断复杂度代理
"""

import pandas as pd
import numpy as np
from typing import List, Optional


def extract_age_group(age: int) -> str:
    """
    年龄分段

    Args:
        age: 年龄

    Returns:
        str: 年龄段标签 (<30, 30-50, 50-70, >=70)
    """
    if age < 30:
        return '<30'
    elif age < 50:
        return '30-50'
    elif age < 70:
        return '50-70'
    else:
        return '>=70'


def extract_los_group(los: int) -> str:
    """
    住院天数分段

    Args:
        los: 住院天数

    Returns:
        str: 住院天数段标签 (1-3, 4-7, 8-14, >=15)
    """
    if los <= 3:
        return '1-3'
    elif los <= 7:
        return '4-7'
    elif los <= 14:
        return '8-14'
    else:
        return '>=15'


def extract_cost_group(cost: float) -> str:
    """
    费用分段

    Args:
        cost: 总费用

    Returns:
        str: 费用段标签 (<5000, 5000-20000, 20000-50000, >=50000)
    """
    if cost < 5000:
        return '<5000'
    elif cost < 20000:
        return '5000-20000'
    elif cost < 50000:
        return '20000-50000'
    else:
        return '>=50000'


def extract_procedure_level(count: int) -> str:
    """
    手术数量分段

    Args:
        count: 手术数量

    Returns:
        str: 手术等级标签 (0, 1-2, >=3)
    """
    if count == 0:
        return '0'
    elif count <= 2:
        return '1-2'
    else:
        return '>=3'


def extract_diagnosis_complexity(diagnosis: str) -> int:
    """
    诊断复杂度：基于诊断数量（多诊断通常意味着更复杂的病情）

    Args:
        diagnosis: 诊断字符串（多诊断以分号分隔）

    Returns:
        int: 诊断数量
    """
    if pd.isna(diagnosis) or diagnosis == '':
        return 0
    return len(diagnosis.split(';'))


def extract_high_cost_flag(cost: float, threshold: float = 50000) -> int:
    """
    高费用标记

    Args:
        cost: 总费用
        threshold: 高费用阈值，默认 50000

    Returns:
        int: 1 表示高费用，0 表示正常
    """
    return 1 if cost >= threshold else 0


def extract_long_los_flag(los: int, threshold: int = 14) -> int:
    """
    超长住院标记

    Args:
        los: 住院天数
        threshold: 超长住院阈值，默认 14 天

    Returns:
        int: 1 表示超长住院，0 表示正常
    """
    return 1 if los >= threshold else 0


def extract_icu_flag_as_numeric(icu_flag) -> int:
    """
    ICU 标记数值化

    Args:
        icu_flag: ICU 标记（可能是 0/1 或字符串）

    Returns:
        int: 数值型 ICU 标记
    """
    if pd.isna(icu_flag):
        return 0
    if isinstance(icu_flag, (int, float)):
        return 1 if icu_flag > 0 else 0
    if isinstance(icu_flag, str):
        icu_flag_lower = icu_flag.lower().strip()
        if icu_flag_lower in ('yes', 'true', '是', '有', '1'):
            return 1
        elif icu_flag_lower in ('no', 'false', '否', '无', '0'):
            return 0
    return 0


def build_patient_features(patients_df: pd.DataFrame) -> pd.DataFrame:
    """
    从患者基础数据构建特征

    Args:
        patients_df: 患者 DataFrame，需包含 age, los, total_cost, procedure_count, icu_flag, diagnosis 字段

    Returns:
        pd.DataFrame: 添加了特征列的 DataFrame
    """
    df = patients_df.copy()

    # 基础分段特征
    df['age_group'] = df['age'].apply(extract_age_group)
    df['los_group'] = df['los'].apply(extract_los_group)
    df['cost_group'] = df['total_cost'].apply(extract_cost_group)
    df['procedure_level'] = df['procedure_count'].apply(extract_procedure_level)

    # 数值型派生特征
    df['diagnosis_count'] = df['diagnosis'].apply(extract_diagnosis_complexity)
    df['high_cost_flag'] = df['total_cost'].apply(extract_high_cost_flag)
    df['long_los_flag'] = df['los'].apply(extract_long_los_flag)
    df['icu_flag_numeric'] = df['icu_flag'].apply(extract_icu_flag_as_numeric)

    # 数值型原始特征（直接使用）
    # age, los, total_cost, procedure_count 已存在

    return df


def get_feature_names() -> List[str]:
    """
    获取患者基础特征列表

    Returns:
        List[str]: 特征名称列表
    """
    return [
        'age',
        'los',
        'total_cost',
        'procedure_count',
        'drug_cost_ratio',
        'age_group_<30',
        'age_group_30-50',
        'age_group_50-70',
        'age_group_>=70',
        'los_group_1-3',
        'los_group_4-7',
        'los_group_8-14',
        'los_group_>=15',
        'cost_group_<5000',
        'cost_group_5000-20000',
        'cost_group_20000-50000',
        'cost_group_>=50000',
        'procedure_level_0',
        'procedure_level_1-2',
        'procedure_level_>=3',
        'diagnosis_count',
        'high_cost_flag',
        'long_los_flag',
        'icu_flag_numeric'
    ]


def get_age_group_columns() -> List[str]:
    """获取年龄段 one-hot 编码列名"""
    return ['age_group_<30', 'age_group_30-50', 'age_group_50-70', 'age_group_>=70']


def get_los_group_columns() -> List[str]:
    """获取住院天数段 one-hot 编码列名"""
    return ['los_group_1-3', 'los_group_4-7', 'los_group_8-14', 'los_group_>=15']


def get_cost_group_columns() -> List[str]:
    """获取费用段 one-hot 编码列名"""
    return ['cost_group_<5000', 'cost_group_5000-20000', 'cost_group_20000-50000', 'cost_group_>=50000']


def get_procedure_level_columns() -> List[str]:
    """获取手术等级 one-hot 编码列名"""
    return ['procedure_level_0', 'procedure_level_1-2', 'procedure_level_>=3']


def one_hot_encode_groups(patients_df: pd.DataFrame) -> pd.DataFrame:
    """
    对分段特征进行 one-hot 编码

    Args:
        patients_df: 已构建分段的患者 DataFrame

    Returns:
        pd.DataFrame: 添加了 one-hot 编码列的 DataFrame
    """
    df = patients_df.copy()

    # 年龄段 one-hot
    age_groups = df['age_group'].unique()
    for g in ['<30', '30-50', '50-70', '>=70']:
        col_name = f'age_group_{g}'
        if col_name not in df.columns:
            df[col_name] = (df['age_group'] == g).astype(int)

    # 住院天数段 one-hot
    for g in ['1-3', '4-7', '8-14', '>=15']:
        col_name = f'los_group_{g}'
        if col_name not in df.columns:
            df[col_name] = (df['los_group'] == g).astype(int)

    # 费用段 one-hot
    for g in ['<5000', '5000-20000', '20000-50000', '>=50000']:
        col_name = f'cost_group_{g}'
        if col_name not in df.columns:
            df[col_name] = (df['cost_group'] == g).astype(int)

    # 手术等级 one-hot
    for g in ['0', '1-2', '>=3']:
        col_name = f'procedure_level_{g}'
        if col_name not in df.columns:
            df[col_name] = (df['procedure_level'] == g).astype(int)

    return df
