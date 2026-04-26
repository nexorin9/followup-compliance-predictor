"""
特征合并与最终特征矩阵构建
整合患者基础特征 + 随访历史特征 + 严重度代理，构建最终特征矩阵 X 和标签向量 y
"""

import pandas as pd
import numpy as np
from datetime import datetime, date
from typing import List, Optional, Tuple, Dict, Any

from . import patient_features
from . import followup_features
from . import severity_features


def build_feature_matrix(
    patients_df: pd.DataFrame,
    followups_df: pd.DataFrame,
    reference_date: Optional[datetime] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    构建完整的特征矩阵和标签向量

    Args:
        patients_df: 患者 DataFrame
        followups_df: 随访 DataFrame
        reference_date: 参考日期，默认为今天

    Returns:
        Tuple[pd.DataFrame, pd.Series]: (特征矩阵 X, 标签向量 y)
            X: 以 patient_id 为索引的特征 DataFrame
            y: 二分类标签（1=失访风险高，0=失访风险低）
    """
    if reference_date is None:
        reference_date = datetime.now()
    elif isinstance(reference_date, date) and not isinstance(reference_date, datetime):
        reference_date = datetime.combine(reference_date, datetime.min.time())

    # Step 1: 构建患者基础特征
    patients_with_basic = patient_features.build_patient_features(patients_df)
    patients_with_basic = patient_features.one_hot_encode_groups(patients_with_basic)

    # Step 2: 构建随访历史特征
    followup_feat = followup_features.build_followup_features(followups_df, reference_date)

    # Step 3: 构建严重度代理特征
    severity_feat = severity_features.build_severity_proxies(patients_df)

    # 避免与 patient_features 中的列重叠，重命名冲突列
    # patient_features 已有 high_cost_flag, long_los_flag
    cols_to_rename = ['high_cost_flag', 'long_los_flag']
    rename_map = {col: f'severity_{col}' for col in cols_to_rename if col in severity_feat.columns}
    severity_feat = severity_feat.rename(columns=rename_map)

    # Step 4: 合并所有特征
    # 以 patient_id 为索引进行合并
    result = patients_with_basic.set_index('patient_id')

    # 合并随访特征
    result = result.join(followup_feat, how='left')

    # 合并严重度特征
    result = result.join(severity_feat, how='left')

    # Step 5: 处理缺失值
    result = handle_missing_values(result)

    # Step 6: 编码类别特征
    result = encode_categorical_features(result)

    # Step 7: 构建标签向量
    # 从原始患者数据获取 followup_result（通过 followups_df）
    # 标签定义：最近一次随访结果为"失访"则为 1，否则为 0
    patient_ids = result.index

    # 获取每位患者最近一次随访结果
    latest_results = followups_df.loc[
        followups_df.groupby('patient_id')['followup_date'].idxmax()
    ].set_index('patient_id')['followup_result']

    # 为没有随访记录的患者填充默认值"依从"
    latest_results = latest_results.reindex(patient_ids).fillna('依从')

    # 构建二分类标签：失访=1，依从/死亡=0
    # 注意：死亡患者不应计入失访风险，但也不应作为"依从"样本
    # 这里采用保守策略：失访=1，其他=0
    y = (latest_results == '失访').astype(int)

    # 确保 y 与 X 的索引一致
    y = y.reindex(patient_ids).fillna(0).astype(int)

    # Step 8: 移除不需要的列
    cols_to_drop = [
        'gender',           # 已编码
        'age_group',        # 已 one-hot
        'los_group',        # 已 one-hot
        'cost_group',       # 已 one-hot
        'procedure_level',  # 已 one-hot
        'diagnosis',       # 原始文本，已转换为数值特征
        'discharge_dept'    # 已编码
    ]
    for col in cols_to_drop:
        if col in result.columns:
            result = result.drop(columns=[col])

    return result, y


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    对类别特征进行标签编码

    Args:
        df: 特征 DataFrame

    Returns:
        pd.DataFrame: 编码后的 DataFrame
    """
    result = df.copy()

    # 性别编码：男=0，女=1
    if 'gender' in result.columns:
        gender_map = {'男': 0, '女': 1}
        result['gender_encoded'] = result['gender'].map(gender_map).fillna(0).astype(int)
        result = result.drop(columns=['gender'])

    # 出院科室编码
    if 'discharge_dept' in result.columns:
        dept_encoding = _get_department_encoding()
        result['discharge_dept_encoded'] = result['discharge_dept'].map(dept_encoding).fillna(-1).astype(int)
        result = result.drop(columns=['discharge_dept'])

    return result


def _get_department_encoding() -> Dict[str, int]:
    """
    获取科室编码映射

    Returns:
        Dict[str, int]: 科室到编码的映射
    """
    departments = [
        '心内科', '呼吸内科', '消化内科', '神经内科', '内分泌科',
        '普外科', '骨科', '泌尿外科', '神经外科', '心外科',
        '妇产科', '儿科', '眼科', '耳鼻喉科', '皮肤科'
    ]
    return {dept: idx for idx, dept in enumerate(departments)}


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    处理缺失值

    Args:
        df: 特征 DataFrame

    Returns:
        pd.DataFrame: 处理后的 DataFrame
    """
    result = df.copy()

    # 数值型列用中位数填充
    numeric_cols = result.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if result[col].isna().any():
            median_val = result[col].median()
            result[col] = result[col].fillna(median_val)

    # 类别型列用众数填充
    categorical_cols = result.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if result[col].isna().any():
            mode_val = result[col].mode().iloc[0] if not result[col].mode().empty else '未知'
            result[col] = result[col].fillna(mode_val)

    return result


def get_feature_matrix(
    patients_path: str,
    followups_path: str,
    reference_date: Optional[datetime] = None
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    从文件路径加载数据并构建特征矩阵的便捷入口函数

    Args:
        patients_path: 患者数据文件路径
        followups_path: 随访数据文件路径
        reference_date: 参考日期

    Returns:
        Tuple[pd.DataFrame, pd.Series, List[str]]:
            X: 特征矩阵
            y: 标签向量
            feature_names: 特征名称列表
    """
    # 加载数据
    patients_df = pd.read_csv(patients_path)
    followups_df = pd.read_csv(followups_path)

    # 构建特征矩阵
    X, y = build_feature_matrix(patients_df, followups_df, reference_date)

    # 获取特征名称
    feature_names = list(X.columns)

    return X, y, feature_names


def get_feature_names_with_types() -> Dict[str, List[str]]:
    """
    获取所有特征名称（按类型分组）

    Returns:
        Dict[str, List[str]]: 按类型分组的特征名称
    """
    return {
        'patient_basic': patient_features.get_feature_names(),
        'followup_history': followup_features.get_feature_names(),
        'severity_proxy': severity_features.get_feature_names(),
    }


def describe_feature_matrix(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    """
    生成特征矩阵的描述统计

    Args:
        X: 特征矩阵
        y: 标签向量

    Returns:
        Dict[str, Any]: 描述统计字典
    """
    return {
        'n_samples': len(X),
        'n_features': X.shape[1],
        'feature_names': list(X.columns),
        'positive_rate': y.mean(),
        'positive_count': y.sum(),
        'negative_count': (1 - y).sum(),
        'missing_counts': X.isna().sum().to_dict(),
        'numeric_stats': X.describe().to_dict()
    }
