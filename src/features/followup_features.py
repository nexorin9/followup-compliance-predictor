"""
特征工程引擎 — 随访历史特征
从随访记录中提取随访历史特征：既往失访次数、随访响应率、最近随访距今天数
"""

import pandas as pd
import numpy as np
from datetime import datetime, date
from typing import List, Optional, Tuple


def extract_no_show_count(followups_df: pd.DataFrame) -> pd.Series:
    """
    统计每位患者历史失访次数

    Args:
        followups_df: 随访 DataFrame，需包含 patient_id 和 followup_result 字段

    Returns:
        pd.Series: 每位患者的失访次数 Series，索引为 patient_id
    """
    if followups_df is None or followups_df.empty:
        # 返回空 Series（空 DataFrame 的默认索引）
        return pd.Series(dtype=int)

    no_show_counts = followups_df.groupby('patient_id').apply(
        lambda x: (x['followup_result'] == '失访').sum()
    )
    return no_show_counts


def extract_death_count(followups_df: pd.DataFrame) -> pd.Series:
    """
    统计每位患者死亡记录次数

    Args:
        followups_df: 随访 DataFrame，需包含 patient_id 和 followup_result 字段

    Returns:
        pd.Series: 每位患者的死亡次数 Series，索引为 patient_id
    """
    if followups_df is None or followups_df.empty:
        return pd.Series(dtype=int)

    death_counts = followups_df.groupby('patient_id').apply(
        lambda x: (x['followup_result'] == '死亡').sum()
    )
    return death_counts


def extract_followup_response_rate(followups_df: pd.DataFrame) -> pd.Series:
    """
    计算随访响应率（依从次数 / 总随访次数）

    Args:
        followups_df: 随访 DataFrame，需包含 patient_id 和 followup_result 字段

    Returns:
        pd.Series: 每位患者的随访响应率 Series，索引为 patient_id
    """
    if followups_df is None or followups_df.empty:
        return pd.Series(dtype=float)

    def calc_rate(group):
        total = len(group)
        if total == 0:
            return 0.0
        compliant = (group['followup_result'] == '依从').sum()
        return compliant / total

    response_rates = followups_df.groupby('patient_id').apply(calc_rate)
    return response_rates


def extract_followup_count(followups_df: pd.DataFrame) -> pd.Series:
    """
    统计每位患者的总随访次数

    Args:
        followups_df: 随访 DataFrame，需包含 patient_id 字段

    Returns:
        pd.Series: 每位患者的随访次数 Series，索引为 patient_id
    """
    if followups_df is None or followups_df.empty:
        return pd.Series(dtype=int)

    return followups_df.groupby('patient_id').size()


def extract_days_since_last_followup(
    followups_df: pd.DataFrame,
    reference_date: Optional[datetime] = None
) -> pd.Series:
    """
    计算距上次随访天数

    Args:
        followups_df: 随访 DataFrame，需包含 patient_id 和 followup_date 字段
        reference_date: 参考日期，默认为今天

    Returns:
        pd.Series: 每位患者距上次随访的天数 Series，索引为 patient_id
                 对于没有随访记录的患者，返回 NaN
    """
    if reference_date is None:
        reference_date = datetime.now()
    elif isinstance(reference_date, date) and not isinstance(reference_date, datetime):
        reference_date = datetime.combine(reference_date, datetime.min.time())

    if followups_df is None or followups_df.empty:
        return pd.Series(dtype=float)

    # 确保 followup_date 是 datetime 类型
    df = followups_df.copy()
    df['followup_date'] = pd.to_datetime(df['followup_date'], errors='coerce')

    # 找到每个患者的最新随访日期
    last_followup = df.groupby('patient_id')['followup_date'].max()

    # 计算距今天数
    days_since = (pd.Timestamp(reference_date) - last_followup).dt.days

    return days_since


def extract_first_followup_date(followups_df: pd.DataFrame) -> pd.Series:
    """
    获取每位患者首次随访日期

    Args:
        followups_df: 随访 DataFrame，需包含 patient_id 和 followup_date 字段

    Returns:
        pd.Series: 每位患者首次随访日期 Series，索引为 patient_id
    """
    if followups_df is None or followups_df.empty:
        return pd.Series(dtype='datetime64[ns]')

    df = followups_df.copy()
    df['followup_date'] = pd.to_datetime(df['followup_date'], errors='coerce')

    return df.groupby('patient_id')['followup_date'].min()


def extract_last_followup_date(followups_df: pd.DataFrame) -> pd.Series:
    """
    获取每位患者末次随访日期

    Args:
        followups_df: 随访 DataFrame，需包含 patient_id 和 followup_date 字段

    Returns:
        pd.Series: 每位患者末次随访日期 Series，索引为 patient_id
    """
    if followups_df is None or followups_df.empty:
        return pd.Series(dtype='datetime64[ns]')

    df = followups_df.copy()
    df['followup_date'] = pd.to_datetime(df['followup_date'], errors='coerce')

    return df.groupby('patient_id')['followup_date'].max()


def extract_followup_method_distribution(followups_df: pd.DataFrame) -> pd.DataFrame:
    """
    提取随访方式分布特征（各类方式占比）

    Args:
        followups_df: 随访 DataFrame，需包含 patient_id 和 followup_method 字段

    Returns:
        pd.DataFrame: 每位患者的随访方式分布，列为 phone_ratio, outpatient_ratio, sms_ratio
    """
    if followups_df is None or followups_df.empty:
        return pd.DataFrame()

    df = followups_df.copy()

    def calc_method_ratios(group):
        total = len(group)
        if total == 0:
            return pd.Series({
                'phone_ratio': 0.0,
                'outpatient_ratio': 0.0,
                'sms_ratio': 0.0
            })

        phone = (group['followup_method'] == '电话').sum() / total
        outpatient = (group['followup_method'] == '门诊').sum() / total
        sms = (group['followup_method'] == '短信').sum() / total

        return pd.Series({
            'phone_ratio': phone,
            'outpatient_ratio': outpatient,
            'sms_ratio': sms
        })

    method_ratios = df.groupby('patient_id').apply(calc_method_ratios)
    return method_ratios


def build_followup_features(
    followups_df: pd.DataFrame,
    reference_date: Optional[datetime] = None
) -> pd.DataFrame:
    """
    从随访记录构建随访历史特征

    Args:
        followups_df: 随访 DataFrame
        reference_date: 参考日期，默认为今天

    Returns:
        pd.DataFrame: 以 patient_id 为索引的随访特征 DataFrame
    """
    if followups_df is None or followups_df.empty:
        # 返回空特征表（但保留正确的列结构）
        return pd.DataFrame(columns=[
            'patient_id',
            'no_show_count',
            'death_count',
            'total_followup_count',
            'followup_response_rate',
            'days_since_last_followup',
            'first_followup_days_ago',
            'phone_ratio',
            'outpatient_ratio',
            'sms_ratio'
        ]).set_index('patient_id')

    # 提取各项特征
    no_show_count = extract_no_show_count(followups_df)
    death_count = extract_death_count(followups_df)
    total_followup_count = extract_followup_count(followups_df)
    response_rate = extract_followup_response_rate(followups_df)
    days_since_last = extract_days_since_last_followup(followups_df, reference_date)
    first_followup = extract_first_followup_date(followups_df)
    method_dist = extract_followup_method_distribution(followups_df)

    # 计算首次随访距今天数
    if reference_date is None:
        reference_date = datetime.now()
    elif isinstance(reference_date, date) and not isinstance(reference_date, datetime):
        reference_date = datetime.combine(reference_date, datetime.min.time())

    first_followup_days_ago = (pd.Timestamp(reference_date) - first_followup).dt.days

    # 合并特征
    features = pd.DataFrame({
        'no_show_count': no_show_count,
        'death_count': death_count,
        'total_followup_count': total_followup_count,
        'followup_response_rate': response_rate,
        'days_since_last_followup': days_since_last,
        'first_followup_days_ago': first_followup_days_ago,
        'phone_ratio': method_dist['phone_ratio'],
        'outpatient_ratio': method_dist['outpatient_ratio'],
        'sms_ratio': method_dist['sms_ratio']
    })

    # 处理没有随访记录的患者（填充默认值）
    features = features.fillna({
        'no_show_count': 0,
        'death_count': 0,
        'total_followup_count': 0,
        'followup_response_rate': 0.0,
        'days_since_last_followup': -1,  # -1 表示无记录
        'first_followup_days_ago': -1,
        'phone_ratio': 0.0,
        'outpatient_ratio': 0.0,
        'sms_ratio': 0.0
    })

    return features


def get_feature_names() -> List[str]:
    """
    获取随访历史特征列表

    Returns:
        List[str]: 特征名称列表
    """
    return [
        'no_show_count',
        'death_count',
        'total_followup_count',
        'followup_response_rate',
        'days_since_last_followup',
        'first_followup_days_ago',
        'phone_ratio',
        'outpatient_ratio',
        'sms_ratio'
    ]


def build_followup_history_features(
    followups_df: pd.DataFrame,
    reference_date: Optional[datetime] = None
) -> pd.DataFrame:
    """
    整合随访历史特征的便捷入口函数（别名）

    Args:
        followups_df: 随访 DataFrame
        reference_date: 参考日期

    Returns:
        pd.DataFrame: 随访特征 DataFrame
    """
    return build_followup_features(followups_df, reference_date)