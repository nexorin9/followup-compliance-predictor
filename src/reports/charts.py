"""
图表生成模块
使用 matplotlib 生成内嵌 SVG 图表，供 HTML 报告引用
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import os
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


def generate_risk_distribution_chart(
    risk_counts: Dict[str, int],
    output_path: str,
    figsize: Tuple[int, int] = (8, 6)
) -> str:
    """
    生成风险分布饼图（SVG格式）

    Args:
        risk_counts: 风险分层计数字典，格式 {'high': int, 'medium': int, 'low': int}
        output_path: 输出文件路径
        figsize: 图表大小

    Returns:
        str: 保存的文件路径
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    # 准备数据
    labels = []
    sizes = []
    colors = []
    explode = []

    risk_order = ['high', 'medium', 'low']
    color_map = {
        'high': '#e74c3c',      # 红色
        'medium': '#f39c12',   # 橙色
        'low': '#27ae60'       # 绿色
    }
    label_map = {
        'high': '高风险',
        'medium': '中风险',
        'low': '低风险'
    }

    for risk_level in risk_order:
        if risk_level in risk_counts and risk_counts[risk_level] > 0:
            labels.append(f"{label_map[risk_level]}\n({risk_counts[risk_level]}人)")
            sizes.append(risk_counts[risk_level])
            colors.append(color_map[risk_level])
            explode.append(0.05 if risk_level == 'high' else 0)

    # 如果没有数据，显示提示
    if not sizes:
        labels = ['无数据']
        sizes = [1]
        colors = ['#bdc3c7']
        explode = [0]

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    # 绘制饼图
    wedges, texts, autotexts = ax.pie(
        sizes,
        explode=explode if explode else None,
        labels=labels,
        colors=colors,
        autopct='%1.1f%%',
        startangle=90,
        textprops={'fontsize': 10}
    )

    # 设置自动文本样式
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(11)

    # 设置标题
    ax.set_title('失访风险分层分布', fontsize=14, fontweight='bold', pad=15)

    # 确保是圆形的
    ax.axis('equal')

    plt.tight_layout()

    # 保存为 SVG 格式
    svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
    plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
    plt.close(fig)

    return svg_path


def generate_feature_importance_chart(
    importance_df: pd.DataFrame,
    output_path: str,
    top_n: int = 15,
    figsize: Tuple[int, int] = (10, 8)
) -> str:
    """
    生成特征重要性条形图（SVG格式）

    Args:
        importance_df: 特征重要性 DataFrame，需包含 'feature' 和 'importance' 列
        output_path: 输出文件路径
        top_n: 显示前 N 个特征
        figsize: 图表大小

    Returns:
        str: 保存的文件路径
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    # 取前 N 个特征
    plot_df = importance_df.head(top_n).copy()

    # 如果没有数据
    if plot_df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, '无特征重要性数据', ha='center', va='center', fontsize=14)
        ax.axis('off')
        plt.tight_layout()
        svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
        plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
        plt.close(fig)
        return svg_path

    # 按重要性降序排列（条形图从下往上）
    plot_df = plot_df.sort_values('importance', ascending=True)

    # 创建颜色渐变（从深蓝到浅蓝）
    n = len(plot_df)
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, n))

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    # 绘制水平条形图
    bars = ax.barh(
        plot_df['feature'],
        plot_df['importance'],
        color=colors,
        edgecolor='darkblue',
        alpha=0.85
    )

    # 在条形上添加数值标签
    max_importance = plot_df['importance'].max()
    for bar, importance in zip(bars, plot_df['importance']):
        ax.text(
            bar.get_width() + max_importance * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'{importance:.2f}',
            va='center',
            ha='left',
            fontsize=9
        )

    # 设置标题和标签
    ax.set_title(f'特征重要性排名 (Top {min(top_n, n)})', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('重要性得分 (Gain)', fontsize=11)
    ax.set_ylabel('特征名称', fontsize=11)

    # 调整布局
    plt.tight_layout()

    # 保存为 SVG 格式
    svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
    plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
    plt.close(fig)

    return svg_path


def generate_risk_by_dept_chart(
    dept_risk_data: Dict[str, Dict[str, int]],
    output_path: str,
    top_n: int = 10,
    figsize: Tuple[int, int] = (12, 6)
) -> str:
    """
    生成科室失访风险分布条形图（SVG格式）

    Args:
        dept_risk_data: 科室风险数据，格式 {科室名: {'high': int, 'medium': int, 'low': int}}
        output_path: 输出文件路径
        top_n: 显示前 N 个科室
        figsize: 图表大小

    Returns:
        str: 保存的文件路径
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    if not dept_risk_data:
        # 如果没有数据，显示提示
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, '无科室风险数据', ha='center', va='center', fontsize=14)
        ax.axis('off')
        plt.tight_layout()
        svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
        plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
        plt.close(fig)
        return svg_path

    # 转换为 DataFrame 便于处理
    dept_df = pd.DataFrame.from_dict(dept_risk_data, orient='index')
    dept_df.columns = ['high', 'medium', 'low']

    # 计算高风险比例并排序
    dept_df['total'] = dept_df.sum(axis=1)
    dept_df['high_ratio'] = dept_df['high'] / dept_df['total']
    dept_df = dept_df.sort_values('high', ascending=False).head(top_n)

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    # 设置颜色
    colors = ['#e74c3c', '#f39c12', '#27ae60']  # high, medium, low

    # 绘制堆叠条形图
    bottom = np.zeros(len(dept_df))
    x = np.arange(len(dept_df))
    width = 0.6

    for i, color in enumerate(colors):
        risk_level = ['high', 'medium', 'low'][i]
        values = dept_df[risk_level].values
        bars = ax.bar(x, values, width, label=label_map[risk_level], bottom=bottom, color=color, alpha=0.85)
        bottom += values

    # 设置标签
    ax.set_xlabel('科室', fontsize=11)
    ax.set_ylabel('患者人数', fontsize=11)
    ax.set_title(f'各科室失访风险分布 (Top {len(dept_df)})', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(dept_df.index, rotation=45, ha='right', fontsize=9)
    ax.legend(loc='upper right')

    plt.tight_layout()

    # 保存为 SVG 格式
    svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
    plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
    plt.close(fig)

    return svg_path


# 标签映射（供内部使用）
label_map = {
    'high': '高风险',
    'medium': '中风险',
    'low': '低风险'
}


def generate_age_risk_chart(
    patients_df: pd.DataFrame,
    risk_level_col: str = 'risk_level',
    age_col: str = 'age',
    output_path: str = None,
    figsize: Tuple[int, int] = (10, 6)
) -> str:
    """
    生成年龄段风险分布图（SVG格式）

    Args:
        patients_df: 患者 DataFrame，需包含 age 和 risk_level 列
        risk_level_col: 风险层级列名
        age_col: 年龄列名
        output_path: 输出文件路径

    Returns:
        str: 保存的文件路径
    """
    if output_path is None:
        raise ValueError("output_path is required")

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    if patients_df.empty or age_col not in patients_df.columns or risk_level_col not in patients_df.columns:
        # 如果没有数据，显示提示
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, '无年龄风险数据', ha='center', va='center', fontsize=14)
        ax.axis('off')
        plt.tight_layout()
        svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
        plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
        plt.close(fig)
        return svg_path

    # 定义年龄段
    age_bins = [0, 30, 50, 70, 100]
    age_labels = ['<30', '30-50', '50-70', '>=70']

    # 分段
    patients_df = patients_df.copy()
    patients_df['age_group'] = pd.cut(
        patients_df[age_col],
        bins=age_bins,
        labels=age_labels,
        right=False
    )

    # 统计各年龄段各风险层人数
    age_risk_counts = patients_df.groupby(['age_group', risk_level_col], observed=True).size().unstack(fill_value=0)

    # 确保所有风险层级都存在
    for level in ['high', 'medium', 'low']:
        if level not in age_risk_counts.columns:
            age_risk_counts[level] = 0

    # 排序索引
    age_risk_counts = age_risk_counts.reindex(age_labels)

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    # 设置颜色
    colors = ['#e74c3c', '#f39c12', '#27ae60']  # high, medium, low

    # 绘制堆叠条形图
    bottom = np.zeros(len(age_risk_counts))
    x = np.arange(len(age_risk_counts))
    width = 0.5

    risk_levels = ['high', 'medium', 'low']
    risk_labels = ['高风险', '中风险', '低风险']

    for i, (level, label) in enumerate(zip(risk_levels, risk_labels)):
        values = age_risk_counts[level].values
        bars = ax.bar(x, values, width, label=label, bottom=bottom, color=colors[i], alpha=0.85)

        # 在条形上添加数值
        for j, (val, b) in enumerate(zip(values, bottom)):
            if val > 0:
                ax.text(j, b + val / 2, str(int(val)), ha='center', va='center',
                       fontsize=9, color='white', fontweight='bold')

        bottom += values

    # 设置标签
    ax.set_xlabel('年龄段', fontsize=11)
    ax.set_ylabel('患者人数', fontsize=11)
    ax.set_title('各年龄段失访风险分布', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(age_labels, fontsize=10)
    ax.legend(loc='upper right')

    plt.tight_layout()

    # 保存为 SVG 格式
    svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
    plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
    plt.close(fig)

    return svg_path


def generate_all_charts(
    output_dir: str,
    risk_summary: Dict[str, Any] = None,
    importance_df: pd.DataFrame = None,
    patients_df: pd.DataFrame = None,
    risk_level_col: str = 'risk_level'
) -> Dict[str, str]:
    """
    生成所有报告图表

    Args:
        output_dir: 输出目录
        risk_summary: 风险汇总字典（包含 high_risk_count, medium_risk_count, low_risk_count）
        importance_df: 特征重要性 DataFrame
        patients_df: 患者 DataFrame（需包含 age 和 risk_level 列）
        risk_level_col: 风险层级列名

    Returns:
        Dict[str, str]: 图表路径字典
    """
    os.makedirs(output_dir, exist_ok=True)

    chart_paths = {}

    # 1. 风险分布饼图
    if risk_summary:
        risk_counts = {
            'high': risk_summary.get('high_risk_count', 0),
            'medium': risk_summary.get('medium_risk_count', 0),
            'low': risk_summary.get('low_risk_count', 0)
        }
        risk_dist_path = os.path.join(output_dir, 'risk_distribution.svg')
        chart_paths['risk_distribution'] = generate_risk_distribution_chart(risk_counts, risk_dist_path)

    # 2. 特征重要性图
    if importance_df is not None and not importance_df.empty:
        importance_path = os.path.join(output_dir, 'feature_importance.svg')
        chart_paths['feature_importance'] = generate_feature_importance_chart(importance_df, importance_path)

    # 3. 科室风险分布图
    if risk_summary and 'high_risk_by_dept' in risk_summary:
        dept_risk = {}
        for dept, count in risk_summary['high_risk_by_dept'].items():
            # 这里只用高风险数据，实际应该传完整的科室×风险矩阵
            dept_risk[dept] = {'high': count, 'medium': 0, 'low': 0}
        if dept_risk:
            dept_path = os.path.join(output_dir, 'risk_by_dept.svg')
            chart_paths['risk_by_dept'] = generate_risk_by_dept_chart(dept_risk, dept_path)

    # 4. 年龄段风险分布图
    if patients_df is not None and not patients_df.empty and age_col in patients_df.columns if 'age_col' in dir() else False:
        try:
            age_path = os.path.join(output_dir, 'age_risk.svg')
            chart_paths['age_risk'] = generate_age_risk_chart(patients_df, age_col='age', risk_level_col=risk_level_col, output_path=age_path)
        except Exception:
            pass

    return chart_paths