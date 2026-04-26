"""
报告构建模块
整合所有数据和图表，构建完整报告数据结构并传递给模板渲染
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

from src.model.risk_scorer import (
    predict_proba, stratify_risk, find_optimal_thresholds,
    build_risk_report, get_risk_summary
)
from src.model.evaluator import get_feature_importance, evaluate_classification
from src.reports.html_generator import generate_html_report
from src.reports.charts import generate_all_charts


def build_summary_stats(
    patients_df: pd.DataFrame,
    risk_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    生成报告汇总统计

    Args:
        patients_df: 患者基础信息 DataFrame
        risk_df: 风险分层结果 DataFrame（包含 proba 和 risk_level 列）

    Returns:
        Dict: 包含各风险层人数、比例、科室分布等汇总统计
    """
    summary = get_risk_summary(risk_df, patients_df)

    # 添加总患者数
    summary['total'] = len(patients_df)

    # 添加生成时间
    summary['generated_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    return summary


def build_patient_list(
    report_df: pd.DataFrame,
    limit: int = 100
) -> List[Dict[str, Any]]:
    """
    生成高风险患者清单

    Args:
        report_df: 风险报告 DataFrame（包含 risk_level, risk_score 等列）
        limit: 清单条数上限，默认 100

    Returns:
        List[Dict]: 高风险患者字典列表
    """
    # 筛选高风险患者，按风险评分降序排列
    high_risk_df = report_df[report_df['risk_level'] == 'high'].head(limit)

    # 转换为字典列表，确保数据类型可序列化
    patient_list = []
    for _, row in high_risk_df.iterrows():
        patient_dict = {
            'patient_id': str(row.get('patient_id', '')),
            'age': int(row.get('age', 0)) if pd.notna(row.get('age')) else 0,
            'gender': str(row.get('gender', '')) if pd.notna(row.get('gender')) else '',
            'discharge_dept': str(row.get('discharge_dept', '')) if pd.notna(row.get('discharge_dept')) else '',
            'los': int(row.get('los', 0)) if pd.notna(row.get('los')) else 0,
            'total_cost': float(row.get('total_cost', 0)) if pd.notna(row.get('total_cost')) else 0.0,
            'risk_score': float(row.get('risk_score', 0)) if pd.notna(row.get('risk_score')) else 0.0,
            'risk_level': str(row.get('risk_level', 'high')),
        }
        patient_list.append(patient_dict)

    return patient_list


def build_report_data(
    patients_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    output_dir: str,
    metrics: Optional[Dict[str, float]] = None,
    optimal_threshold: Optional[Dict[str, float]] = None,
    reference_date: Optional[str] = None
) -> Dict[str, Any]:
    """
    整合所有数据，构建完整报告数据结构

    Args:
        patients_df: 患者基础信息 DataFrame
        risk_df: 风险分层结果 DataFrame
        importance_df: 特征重要性 DataFrame
        output_dir: 输出目录
        metrics: 模型评估指标字典（可选）
        optimal_threshold: 最优阈值字典（可选）
        reference_date: 参考日期字符串（可选）

    Returns:
        Dict: 完整的报告数据字典
    """
    # 生成汇总统计
    summary = build_summary_stats(patients_df, risk_df)

    # 生成高风险患者清单
    report_df = build_risk_report(patients_df, risk_df, risk_df['proba'].values)
    high_risk_list = build_patient_list(report_df, limit=100)

    # 处理特征重要性（添加排名）
    feature_importance = []
    if importance_df is not None and not importance_df.empty:
        importance_df = importance_df.copy()
        importance_df = importance_df.sort_values('importance', ascending=False)
        for rank, (_, row) in enumerate(importance_df.iterrows(), 1):
            feature_importance.append({
                'rank': rank,
                'feature': str(row['feature']),
                'importance': float(row['importance'])
            })

    # 构建图表
    charts_dir = os.path.join(output_dir, 'charts')
    os.makedirs(charts_dir, exist_ok=True)

    # 生成所有图表
    chart_paths = generate_all_charts(
        output_dir=charts_dir,
        risk_summary=summary,
        importance_df=importance_df,
        patients_df=report_df if 'risk_level' in report_df.columns else None,
        risk_level_col='risk_level'
    )

    # 构建报告数据
    report_data = {
        'summary': summary,
        'high_risk_patients': high_risk_list,
        'feature_importance': feature_importance,
        'charts': chart_paths,
    }

    if metrics is not None:
        report_data['metrics'] = metrics

    if optimal_threshold is not None:
        report_data['optimal_threshold'] = optimal_threshold

    if reference_date is not None:
        report_data['reference_date'] = reference_date
    else:
        report_data['reference_date'] = datetime.now().strftime('%Y-%m-%d')

    return report_data


def generate_full_report(
    patients_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    model,
    feature_names: List[str],
    output_dir: str,
    template_path: Optional[str] = None,
    reference_date: Optional[str] = None
) -> str:
    """
    主报告生成函数：生成完整的 HTML 风险预测报告

    Args:
        patients_df: 患者基础信息 DataFrame
        risk_df: 风险分层结果 DataFrame（包含 proba 和 risk_level 列）
        model: 训练好的 LightGBM 模型
        feature_names: 特征名称列表
        output_dir: 输出目录
        template_path: Jinja2 模板文件路径（可选）
        reference_date: 参考日期字符串（可选）

    Returns:
        str: 生成的 HTML 报告文件路径
    """
    os.makedirs(output_dir, exist_ok=True)

    # 如果未指定模板路径，使用默认模板
    if template_path is None:
        # 向上查找 templates 目录: src/reports -> src -> project_root
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        template_path = os.path.join(project_root, 'templates', 'report_template.html')

    # 构建特征重要性 DataFrame
    importance_df = get_feature_importance(model, feature_names, importance_type='gain')

    # 计算模型评估指标（如果有标签）
    metrics = None
    if hasattr(model, 'predict_proba') and 'no_show' in patients_df.columns:
        try:
            X = patients_df[feature_names] if all(f in patients_df.columns for f in feature_names) else None
            if X is not None:
                y_true = patients_df['no_show'].values
                metrics = evaluate_classification(model, X, y_true)
        except Exception:
            pass

    # 找到最优阈值
    optimal_threshold = None
    if 'no_show' in patients_df.columns:
        try:
            X_for_thresh = patients_df[feature_names] if all(f in patients_df.columns for f in feature_names) else None
            if X_for_thresh is not None:
                proba = predict_proba(model, X_for_thresh)
                y_true = patients_df['no_show'].values
                optimal_threshold = find_optimal_thresholds(y_true, proba)
        except Exception:
            pass

    # 构建报告数据
    report_data = build_report_data(
        patients_df=patients_df,
        risk_df=risk_df,
        importance_df=importance_df,
        output_dir=output_dir,
        metrics=metrics,
        optimal_threshold=optimal_threshold,
        reference_date=reference_date
    )

    # 生成 HTML 报告
    output_path = os.path.join(output_dir, 'report.html')
    result_path = generate_html_report(
        output_dir=output_dir,
        template_path=template_path,
        risk_summary=report_data['summary'],
        high_risk_patients=report_data['high_risk_patients'],
        feature_importance=report_data['feature_importance'],
        metrics=report_data.get('metrics'),
        charts_dir=os.path.join(output_dir, 'charts'),
        optimal_threshold=report_data.get('optimal_threshold'),
        reference_date=report_data.get('reference_date'),
        output_filename='report.html'
    )

    return result_path


def generate_report_from_existing_outputs(
    output_dir: str,
    template_path: Optional[str] = None
) -> str:
    """
    从已存在的输出文件生成 HTML 报告

    Args:
        output_dir: 输出目录（包含 risk_summary.json, high_risk_patients.csv 等）
        template_path: Jinja2 模板文件路径（可选）

    Returns:
        str: 生成的 HTML 报告文件路径
    """
    import json

    os.makedirs(output_dir, exist_ok=True)

    # 如果未指定模板路径，使用默认模板
    if template_path is None:
        # src/reports -> src -> project_root
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        template_path = os.path.join(project_root, 'templates', 'report_template.html')

    # 加载已存在的输出文件
    risk_summary_path = os.path.join(output_dir, 'risk_summary.json')
    high_risk_patients_path = os.path.join(output_dir, 'high_risk_patients.csv')
    feature_importance_path = os.path.join(output_dir, 'feature_importance.csv')

    if not os.path.exists(risk_summary_path):
        raise FileNotFoundError(f'风险汇总文件不存在: {risk_summary_path}')

    # 加载数据
    with open(risk_summary_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)

    high_risk_patients = None
    if os.path.exists(high_risk_patients_path):
        high_risk_df = pd.read_csv(high_risk_patients_path)
        high_risk_patients = build_patient_list(high_risk_df, limit=100)

    importance_df = None
    feature_importance = []
    if os.path.exists(feature_importance_path):
        importance_df = pd.read_csv(feature_importance_path)
        importance_df = importance_df.sort_values('importance', ascending=False)
        for rank, (_, row) in enumerate(importance_df.iterrows(), 1):
            feature_importance.append({
                'rank': rank,
                'feature': str(row['feature']),
                'importance': float(row['importance'])
            })

    # 构建图表
    charts_dir = os.path.join(output_dir, 'charts')
    os.makedirs(charts_dir, exist_ok=True)

    chart_paths = {}
    if importance_df is not None:
        chart_paths = generate_all_charts(
            output_dir=charts_dir,
            risk_summary=summary,
            importance_df=importance_df,
            patients_df=None,
            risk_level_col='risk_level'
        )

    # 构建报告数据
    report_data = {
        'summary': summary,
        'high_risk_patients': high_risk_patients or [],
        'feature_importance': feature_importance,
        'charts': chart_paths,
    }

    # 生成 HTML 报告
    output_path = os.path.join(output_dir, 'report.html')
    result_path = generate_html_report(
        output_dir=output_dir,
        template_path=template_path,
        risk_summary=report_data['summary'],
        high_risk_patients=report_data['high_risk_patients'],
        feature_importance=report_data['feature_importance'],
        charts_dir=charts_dir,
        output_filename='report.html'
    )

    return result_path
