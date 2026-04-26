"""
数据模型定义与数据验证
定义出院患者数据模型和随访记录数据模型，提供数据验证和合并功能
"""

import pandas as pd
from typing import Set, Optional


# 患者数据必要字段集合
PATIENT_SCHEMA: Set[str] = {
    'patient_id',
    'age',
    'gender',
    'diagnosis',
    'procedure_count',
    'los',
    'total_cost',
    'drug_cost_ratio',
    'icu_flag',
    'discharge_dept'
}

# 随访数据必要字段集合
FOLLOWUP_SCHEMA: Set[str] = {
    'patient_id',
    'discharge_date',
    'followup_date',
    'followup_result',
    'followup_method',
    'department'
}


class ValidationError(Exception):
    """数据验证异常"""
    pass


def get_missing_fields(df: pd.DataFrame, schema: Set[str]) -> Set[str]:
    """
    获取 DataFrame 中缺失的必要字段

    Args:
        df: 待检查的 DataFrame
        schema: 必要字段集合

    Returns:
        Set[str]: 缺失的字段集合
    """
    actual_columns = set(df.columns)
    return schema - actual_columns


def validate_patient_record(df: pd.DataFrame, strict: bool = False) -> bool:
    """
    验证患者数据是否包含必要字段

    Args:
        df: 患者 DataFrame
        strict: 若为 True，缺失字段时抛出异常；否则返回 False

    Returns:
        bool: 验证是否通过

    Raises:
        ValidationError: strict=True 时，缺失必要字段抛出此异常
    """
    missing = get_missing_fields(df, PATIENT_SCHEMA)

    if not missing:
        return True

    if strict:
        raise ValidationError(f"患者数据缺少必要字段: {missing}")

    return False


def validate_followup_record(df: pd.DataFrame, strict: bool = False) -> bool:
    """
    验证随访数据是否包含必要字段

    Args:
        df: 随访 DataFrame
        strict: 若为 True，缺失字段时抛出异常；否则返回 False

    Returns:
        bool: 验证是否通过

    Raises:
        ValidationError: strict=True 时，缺失必要字段抛出此异常
    """
    missing = get_missing_fields(df, FOLLOWUP_SCHEMA)

    if not missing:
        return True

    if strict:
        raise ValidationError(f"随访数据缺少必要字段: {missing}")

    return False


def validate_records(patients_df: pd.DataFrame, followups_df: pd.DataFrame) -> dict:
    """
    同时验证患者数据和随访数据

    Args:
        patients_df: 患者 DataFrame
        followups_df: 随访 DataFrame

    Returns:
        dict: 验证结果，包含 'patients_valid' 和 'followups_valid' 布尔值
              以及 'missing_patient_fields' 和 'missing_followup_fields'
    """
    result = {
        'patients_valid': validate_patient_record(patients_df),
        'followups_valid': validate_followup_record(followups_df),
        'missing_patient_fields': get_missing_fields(patients_df, PATIENT_SCHEMA),
        'missing_followup_fields': get_missing_fields(followups_df, FOLLOWUP_SCHEMA)
    }
    return result


def merge_records(
    patients_df: pd.DataFrame,
    followups_df: pd.DataFrame,
    how: str = 'left'
) -> pd.DataFrame:
    """
    按 patient_id 合并患者数据和随访数据

    Args:
        patients_df: 患者 DataFrame
        followups_df: 随访 DataFrame
        how: 合并方式，'left' 或 'inner'，默认为 'left'

    Returns:
        pd.DataFrame: 合并后的 DataFrame

    Raises:
        ValueError: 合并方式不支持时抛出
    """
    if how not in ('left', 'inner'):
        raise ValueError(f"不支持的合并方式: {how}，仅支持 'left' 和 'inner'")

    # 验证必要字段
    if how == 'left':
        if not validate_patient_record(patients_df):
            missing = get_missing_fields(patients_df, PATIENT_SCHEMA)
            raise ValidationError(f"患者数据缺少必要字段: {missing}")
    else:  # inner
        if not validate_patient_record(patients_df) or not validate_followup_record(followups_df):
            missing_p = get_missing_fields(patients_df, PATIENT_SCHEMA)
            missing_f = get_missing_fields(followups_df, FOLLOWUP_SCHEMA)
            raise ValidationError(
                f"数据验证失败 - 患者缺失字段: {missing_p}, 随访缺失字段: {missing_f}"
            )

    # 执行合并
    merged = pd.merge(patients_df, followups_df, on='patient_id', how=how)

    return merged


def get_schema_info() -> dict:
    """
    获取数据模型信息

    Returns:
        dict: 包含 PATIENT_SCHEMA 和 FOLLOWUP_SCHEMA 的字典
    """
    return {
        'patient_schema': PATIENT_SCHEMA,
        'followup_schema': FOLLOWUP_SCHEMA
    }
