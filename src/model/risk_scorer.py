"""
失访风险分层引擎
根据 LightGBM 预测概率，将患者分为高/中/低风险层，输出风险评分和风险分层阈值
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
import os


def predict_proba(model, X: pd.DataFrame) -> np.ndarray:
    """
    返回预测概率

    Args:
        model: 训练好的 LightGBM 模型
        X: 特征矩阵 DataFrame

    Returns:
        np.ndarray: 预测概率数组（失访概率）， shape (n_samples,)
    """
    return model.predict_proba(X)[:, 1]


def stratify_risk(
    proba: np.ndarray,
    thresholds: Dict[str, float] = None
) -> pd.DataFrame:
    """
    根据预测概率将患者分为高/中/低风险层

    Args:
        proba: 预测概率数组（失访概率），shape (n_samples,)
        thresholds: 分层阈值字典，默认 {'high': 0.7, 'medium': 0.4}
            - proba >= high: 高风险 (high)
            - proba >= medium: 中风险 (medium)
            - proba < medium: 低风险 (low)

    Returns:
        pd.DataFrame: 包含 patient_id, proba, risk_level 的 DataFrame
    """
    if thresholds is None:
        thresholds = {'high': 0.7, 'medium': 0.4}

    high_threshold = thresholds.get('high', 0.7)
    medium_threshold = thresholds.get('medium', 0.4)

    # 创建风险分层 DataFrame
    risk_df = pd.DataFrame({
        'proba': proba
    })

    # 风险分层标签
    risk_levels = []
    for p in proba:
        if p >= high_threshold:
            risk_levels.append('high')
        elif p >= medium_threshold:
            risk_levels.append('medium')
        else:
            risk_levels.append('low')

    risk_df['risk_level'] = risk_levels

    return risk_df


def find_optimal_thresholds(
    y_test: pd.Series,
    proba: np.ndarray,
    n_steps: int = 20
) -> Dict[str, float]:
    """
    基于 Youden Index 找到最优分层阈值

    使用网格搜索找到使 Youden Index 最大化的阈值对 (high_threshold, medium_threshold)

    Youden Index = Sensitivity + Specificity - 1 = Recall + Specificity - 1

    Args:
        y_test: 真实标签（0=依从，1=失访）
        proba: 预测概率数组
        n_steps: 网格搜索步数，默认 20

    Returns:
        Dict[str, float]: 最优阈值 {'high': float, 'medium': float} 和对应指标
    """
    from sklearn.metrics import confusion_matrix

    # 生成候选阈值
    threshold_candidates = np.linspace(0.1, 0.9, n_steps)

    best_youden = -1
    best_high = 0.7
    best_medium = 0.4
    best_metrics = {}

    for high_th in threshold_candidates:
        for medium_th in np.linspace(0.1, high_th - 0.05, max(1, int(n_steps / 2))):
            if medium_th >= high_th:
                continue

            # 根据阈值分层
            y_pred = np.where(proba >= high_th, 2,  # high
                             np.where(proba >= medium_th, 1, 0))  # medium / low

            # 计算高风险组的指标（把 high 视为正类）
            tn, fp, fn, tp = confusion_matrix(y_test, (y_pred >= 1).astype(int)).ravel()

            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            youden = sensitivity + specificity - 1

            # 高风险召回率（识别失访患者的能力）
            high_risk_recall = tp / (tp + fn) if (tp + fn) > 0 else 0

            if youden > best_youden:
                best_youden = youden
                best_high = high_th
                best_medium = medium_th
                best_metrics = {
                    'youden_index': youden,
                    'sensitivity': sensitivity,
                    'specificity': specificity,
                    'high_risk_recall': high_risk_recall,
                    'tp': int(tp),
                    'fp': int(fp),
                    'tn': int(tn),
                    'fn': int(fn)
                }

    # 确保 medium < high
    if best_medium >= best_high:
        best_medium = best_high - 0.1

    return {
        'high': round(best_high, 3),
        'medium': round(best_medium, 3),
        **best_metrics
    }


def build_risk_report(
    patients_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    proba: np.ndarray
) -> pd.DataFrame:
    """
    生成每位患者的失访风险报告

    Args:
        patients_df: 患者基础信息 DataFrame（包含 patient_id 等）
        risk_df: 风险分层结果 DataFrame（包含 risk_level）
        proba: 预测概率数组

    Returns:
        pd.DataFrame: 包含患者信息、风险评分和风险层级的 DataFrame
    """
    # 合并患者信息和风险数据
    report_df = patients_df.copy()

    # 添加风险评分和层级
    report_df['risk_score'] = proba
    report_df['risk_level'] = risk_df['risk_level'].values

    # 按风险评分降序排列
    report_df = report_df.sort_values('risk_score', ascending=False)

    # 添加风险等级数值（便于排序）
    risk_level_map = {'high': 3, 'medium': 2, 'low': 1}
    report_df['risk_level_num'] = report_df['risk_level'].map(risk_level_map)

    return report_df


def get_risk_summary(
    risk_df: pd.DataFrame,
    patients_df: pd.DataFrame = None
) -> Dict[str, Any]:
    """
    生成风险分层汇总统计

    Args:
        risk_df: 风险分层结果 DataFrame
        patients_df: 患者基础信息 DataFrame（可选，用于计算科室分布）

    Returns:
        Dict[str, Any]: 包含各风险层人数和比例的字典
    """
    total = len(risk_df)

    # 统计各风险层人数
    risk_counts = risk_df['risk_level'].value_counts()

    summary = {
        'total': total,
        'high_risk_count': int(risk_counts.get('high', 0)),
        'medium_risk_count': int(risk_counts.get('medium', 0)),
        'low_risk_count': int(risk_counts.get('low', 0)),
        'high_risk_ratio': round(risk_counts.get('high', 0) / total * 100, 2) if total > 0 else 0,
        'medium_risk_ratio': round(risk_counts.get('medium', 0) / total * 100, 2) if total > 0 else 0,
        'low_risk_ratio': round(risk_counts.get('low', 0) / total * 100, 2) if total > 0 else 0,
    }

    # 如果有患者数据，添加科室分布
    if patients_df is not None and 'discharge_dept' in patients_df.columns:
        # 高风险患者的科室分布
        high_risk_mask = risk_df['risk_level'] == 'high'
        if high_risk_mask.sum() > 0:
            high_risk_depts = patients_df.loc[high_risk_mask, 'discharge_dept'].value_counts()
            summary['high_risk_by_dept'] = high_risk_depts.head(10).to_dict()

    return summary


def save_risk_report(
    report_df: pd.DataFrame,
    output_dir: str,
    filename: str = 'risk_report.csv'
) -> str:
    """
    保存风险报告到 CSV 文件

    Args:
        report_df: 风险报告 DataFrame
        output_dir: 输出目录
        filename: 文件名

    Returns:
        str: 保存的文件路径
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)

    # 保存，不包含 risk_level_num 辅助列
    output_df = report_df.drop(columns=['risk_level_num'], errors='ignore')
    output_df.to_csv(filepath, index=False, encoding='utf-8-sig')

    return filepath


def save_high_risk_patients(
    report_df: pd.DataFrame,
    output_dir: str,
    limit: int = 100,
    filename: str = 'high_risk_patients.csv'
) -> Tuple[str, int]:
    """
    保存高风险患者清单

    Args:
        report_df: 风险报告 DataFrame
        output_dir: 输出目录
        limit: 保存条数上限，默认 100
        filename: 文件名

    Returns:
        Tuple[str, int]: (文件路径, 保存的记录数)
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)

    # 筛选高风险患者并限制条数
    high_risk_df = report_df[report_df['risk_level'] == 'high'].head(limit)

    # 保存，不包含辅助列
    output_df = high_risk_df.drop(columns=['risk_level_num'], errors='ignore')
    output_df.to_csv(filepath, index=False, encoding='utf-8-sig')

    return filepath, len(output_df)


def save_risk_summary_json(
    summary: Dict[str, Any],
    output_dir: str,
    filename: str = 'risk_summary.json'
) -> str:
    """
    保存风险汇总到 JSON 文件

    Args:
        summary: 风险汇总字典
        output_dir: 输出目录
        filename: 文件名

    Returns:
        str: 保存的文件路径
    """
    import json

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return filepath


def save_high_risk_details_json(
    report_df: pd.DataFrame,
    shap_details: List[Dict[str, Any]],
    output_dir: str,
    filename: str = 'high_risk_details.json',
    top_n_factors: int = 5
) -> str:
    """
    保存高风险患者的详细信息（含 top N 驱动因子）

    Args:
        report_df: 风险报告 DataFrame（包含 patient_id, risk_level, risk_score 等）
        shap_details: SHAP 详情列表（包含每位患者的 top_factors）
        output_dir: 输出目录
        filename: 文件名
        top_n_factors: 每个患者保存前 N 个驱动因子

    Returns:
        str: 保存的文件路径
    """
    import json

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)

    # 创建 patient_id -> shap_details 的映射
    shap_map = {item['patient_id']: item for item in shap_details}

    # 筛选高风险患者
    high_risk_df = report_df[report_df['risk_level'] == 'high'].copy()
    high_risk_df = high_risk_df.sort_values('risk_score', ascending=False)

    results = []
    for _, row in high_risk_df.iterrows():
        patient_id = str(row.get('patient_id', ''))

        # 获取该患者的 SHAP 详情
        if patient_id in shap_map:
            shap_info = shap_map[patient_id]
            top_factors = shap_info.get('top_factors', [])[:top_n_factors]
        else:
            top_factors = []

        # 构建患者详情
        patient_detail = {
            'patient_id': patient_id,
            'risk_score': float(row.get('risk_score', 0)),
            'risk_level': str(row.get('risk_level', 'high')),
            'age': int(row.get('age', 0)) if pd.notna(row.get('age')) else 0,
            'gender': str(row.get('gender', '')) if pd.notna(row.get('gender')) else '',
            'discharge_dept': str(row.get('discharge_dept', '')) if pd.notna(row.get('discharge_dept')) else '',
            'los': int(row.get('los', 0)) if pd.notna(row.get('los')) else 0,
            'total_cost': float(row.get('total_cost', 0)) if pd.notna(row.get('total_cost')) else 0.0,
            'top_factors': top_factors
        }
        results.append(patient_detail)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return filepath


def get_dept_risk_summary(
    patients_df: pd.DataFrame,
    risk_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    生成科室维度的失访风险汇总统计

    Args:
        patients_df: 患者基础信息 DataFrame（包含 patient_id, discharge_dept 等）
        risk_df: 风险分层结果 DataFrame（包含 risk_level）

    Returns:
        Dict[str, Any]: 包含各科室风险分层统计和排名的字典
    """
    # 合并患者信息和风险数据
    merged_df = patients_df.copy()
    merged_df['risk_level'] = risk_df['risk_level'].values
    merged_df['risk_score'] = risk_df['proba'].values

    # 获取所有科室
    all_depts = merged_df['discharge_dept'].unique()

    dept_stats = []
    for dept in all_depts:
        dept_df = merged_df[merged_df['discharge_dept'] == dept]
        total = len(dept_df)

        if total == 0:
            continue

        # 统计各风险层人数
        high_count = (dept_df['risk_level'] == 'high').sum()
        medium_count = (dept_df['risk_level'] == 'medium').sum()
        low_count = (dept_df['risk_level'] == 'low').sum()

        # 计算比例
        high_ratio = high_count / total * 100
        medium_ratio = medium_count / total * 100
        low_ratio = low_count / total * 100

        # 计算平均风险评分
        avg_risk_score = dept_df['risk_score'].mean()

        dept_stats.append({
            'department': str(dept),
            'total_patients': int(total),
            'high_risk_count': int(high_count),
            'medium_risk_count': int(medium_count),
            'low_risk_count': int(low_count),
            'high_risk_ratio': round(high_ratio, 2),
            'medium_risk_ratio': round(medium_ratio, 2),
            'low_risk_ratio': round(low_ratio, 2),
            'avg_risk_score': round(float(avg_risk_score), 4)
        })

    # 按高风险比例降序排列
    dept_stats_sorted = sorted(dept_stats, key=lambda x: x['high_risk_ratio'], reverse=True)

    # 添加排名
    for i, dept in enumerate(dept_stats_sorted):
        dept['rank'] = i + 1

    # 构建返回结果
    result = {
        'total_departments': len(dept_stats_sorted),
        'total_patients': int(len(merged_df)),
        'departments': dept_stats_sorted,
        # 高风险科室 TOP 5
        'high_risk_top5': dept_stats_sorted[:5] if len(dept_stats_sorted) >= 5 else dept_stats_sorted,
        # 低风险科室 TOP 5（按高风险比例升序）
        'low_risk_top5': list(reversed(dept_stats_sorted))[:5] if len(dept_stats_sorted) >= 5 else list(reversed(dept_stats_sorted))
    }

    return result


def save_dept_risk_summary_json(
    patients_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    output_dir: str,
    filename: str = 'dept_risk_summary.json'
) -> str:
    """
    保存科室维度风险汇总到 JSON 文件

    Args:
        patients_df: 患者基础信息 DataFrame
        risk_df: 风险分层结果 DataFrame
        output_dir: 输出目录
        filename: 文件名

    Returns:
        str: 保存的文件路径
    """
    import json

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)

    summary = get_dept_risk_summary(patients_df, risk_df)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return filepath
