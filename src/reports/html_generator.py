"""
HTML 报告生成器
使用 Jinja2 模板生成可视化 HTML 报告
"""

import os
from datetime import datetime
from typing import Dict, List, Any, Optional, Union
import pandas as pd


def render_report(
    report_data: Dict[str, Any],
    template_path: str,
    output_path: str
) -> str:
    """
    使用 Jinja2 模板渲染 HTML 报告

    Args:
        report_data: 报告数据字典，包含以下键：
            - summary: 风险汇总统计（Dict）
            - high_risk_patients: 高风险患者列表（List[Dict]）
            - feature_importance: 特征重要性列表（List[Dict]）
            - metrics: 模型评估指标（Dict，可选）
            - charts: 图表路径字典（Dict，可选）
            - optimal_threshold: 最优阈值（Dict，可选）
            - reference_date: 参考日期（str，可选）
        template_path: Jinja2 模板文件路径
        output_path: 输出 HTML 文件路径

    Returns:
        str: 保存的文件路径
    """
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    # 获取模板目录
    template_dir = os.path.dirname(template_path)
    template_file = os.path.basename(template_path)

    # 创建 Jinja2 环境
    env = Environment(
        loader=FileSystemLoader(template_dir),
        autoescape=select_autoescape(['html', 'xml'])
    )

    # 添加自定义过滤器
    env.filters['format_float'] = lambda v, p=4: f"{float(v):.{p}f}" if v is not None else "N/A"

    # 加载模板
    template = env.get_template(template_file)

    # 设置默认日期
    if 'report_date' not in report_data:
        report_data['report_date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    if 'reference_date' not in report_data:
        report_data['reference_date'] = datetime.now().strftime('%Y-%m-%d')

    # 渲染模板
    html_content = template.render(**report_data)

    # 保存到文件
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    return output_path


def build_report_data_from_files(
    risk_summary_path: str,
    high_risk_patients_path: Optional[str] = None,
    feature_importance_path: Optional[str] = None,
    metrics_path: Optional[str] = None,
    charts_dir: Optional[str] = None,
    reference_date: Optional[str] = None
) -> Dict[str, Any]:
    """
    从文件路径构建报告数据

    Args:
        risk_summary_path: 风险汇总 JSON 文件路径
        high_risk_patients_path: 高风险患者 CSV 文件路径（可选）
        feature_importance_path: 特征重要性 CSV 文件路径（可选）
        metrics_path: 模型评估指标 JSON 文件路径（可选）
        charts_dir: 图表目录路径（可选）
        reference_date: 参考日期字符串（可选）

    Returns:
        Dict[str, Any]: 报告数据字典
    """
    import json

    report_data = {}

    # 加载风险汇总
    with open(risk_summary_path, 'r', encoding='utf-8') as f:
        report_data['summary'] = json.load(f)

    # 加载高风险患者
    if high_risk_patients_path and os.path.exists(high_risk_patients_path):
        high_risk_df = pd.read_csv(high_risk_patients_path)
        report_data['high_risk_patients'] = high_risk_df.to_dict('records')

    # 加载特征重要性
    if feature_importance_path and os.path.exists(feature_importance_path):
        importance_df = pd.read_csv(feature_importance_path)
        report_data['feature_importance'] = importance_df.to_dict('records')

    # 加载模型评估指标
    if metrics_path and os.path.exists(metrics_path):
        with open(metrics_path, 'r', encoding='utf-8') as f:
            report_data['metrics'] = json.load(f)

    # 设置图表路径
    if charts_dir and os.path.exists(charts_dir):
        report_data['charts'] = {}

        # 风险分布饼图
        risk_dist_path = os.path.join(charts_dir, 'risk_distribution.svg')
        if os.path.exists(risk_dist_path):
            report_data['charts']['risk_distribution'] = risk_dist_path

        # 特征重要性图
        importance_path = os.path.join(charts_dir, 'feature_importance.svg')
        if os.path.exists(importance_path):
            report_data['charts']['feature_importance'] = importance_path

        # ROC 曲线
        roc_path = os.path.join(charts_dir, 'roc_curve.svg')
        if os.path.exists(roc_path):
            report_data['charts']['roc_curve'] = roc_path

        # PR 曲线
        pr_path = os.path.join(charts_dir, 'precision_recall_curve.svg')
        if os.path.exists(pr_path):
            report_data['charts']['precision_recall_curve'] = pr_path

    # 设置参考日期
    if reference_date:
        report_data['reference_date'] = reference_date

    return report_data


def generate_html_report(
    output_dir: str,
    template_path: str,
    risk_summary: Dict[str, Any],
    high_risk_patients: Optional[List[Dict]] = None,
    feature_importance: Optional[List[Dict]] = None,
    metrics: Optional[Dict[str, float]] = None,
    charts_dir: Optional[str] = None,
    optimal_threshold: Optional[Dict[str, float]] = None,
    reference_date: Optional[str] = None,
    output_filename: str = 'report.html'
) -> str:
    """
    生成完整的 HTML 风险预测报告

    Args:
        output_dir: 输出目录
        template_path: Jinja2 模板文件路径
        risk_summary: 风险汇总统计字典
        high_risk_patients: 高风险患者列表（可选）
        feature_importance: 特征重要性列表（可选）
        metrics: 模型评估指标字典（可选）
        charts_dir: 图表目录路径（可选）
        optimal_threshold: 最优阈值字典（可选）
        reference_date: 参考日期（可选）
        output_filename: 输出文件名，默认 'report.html'

    Returns:
        str: 保存的文件路径
    """
    # 构建报告数据
    report_data = {
        'summary': risk_summary
    }

    if high_risk_patients is not None:
        report_data['high_risk_patients'] = high_risk_patients

    if feature_importance is not None:
        report_data['feature_importance'] = feature_importance

    if metrics is not None:
        report_data['metrics'] = metrics

    if charts_dir is not None and os.path.exists(charts_dir):
        report_data['charts'] = {}

        # 风险分布饼图
        risk_dist_path = os.path.join(charts_dir, 'risk_distribution.svg')
        if os.path.exists(risk_dist_path):
            report_data['charts']['risk_distribution'] = risk_dist_path

        # 特征重要性图
        importance_path = os.path.join(charts_dir, 'feature_importance.svg')
        if os.path.exists(importance_path):
            report_data['charts']['feature_importance'] = importance_path

        # ROC 曲线
        roc_path = os.path.join(charts_dir, 'roc_curve.svg')
        if os.path.exists(roc_path):
            report_data['charts']['roc_curve'] = roc_path

        # PR 曲线
        pr_path = os.path.join(charts_dir, 'precision_recall_curve.svg')
        if os.path.exists(pr_path):
            report_data['charts']['precision_recall_curve'] = pr_path

    if optimal_threshold is not None:
        report_data['optimal_threshold'] = optimal_threshold

    if reference_date is not None:
        report_data['reference_date'] = reference_date

    # 生成输出路径
    output_path = os.path.join(output_dir, output_filename)

    # 渲染并保存报告
    return render_report(report_data, template_path, output_path)
