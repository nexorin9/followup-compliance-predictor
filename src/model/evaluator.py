"""
模型评估与特征重要性分析模块
提供分类评估指标、特征重要性分析和多阈值评估功能
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
import os

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


def evaluate_classification(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, float]:
    """
    计算分类评估指标：AUC、准确率、召回率、F1、精确率

    Args:
        model: 训练好的 LightGBM 模型
        X_test: 测试特征矩阵
        y_test: 测试标签

    Returns:
        Dict[str, float]: 评估指标字典
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix
    )

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'auc': roc_auc_score(y_test, y_proba)
    }

    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    metrics['true_negatives'] = float(tn)
    metrics['false_positives'] = float(fp)
    metrics['false_negatives'] = float(fn)
    metrics['true_positives'] = float(tp)

    # 计算特异度
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['specificity'] = specificity

    return metrics


def get_feature_importance(
    model,
    feature_names: List[str],
    importance_type: str = 'gain'
) -> pd.DataFrame:
    """
    获取 LightGBM 模型的特征重要性

    Args:
        model: 训练好的 LightGBM 模型
        feature_names: 特征名称列表
        importance_type: 重要性类型，可选 'gain', 'split', 'weight'

    Returns:
        pd.DataFrame: 特征重要性 DataFrame，包含 feature, importance, rank 三列
    """
    # 获取特征重要性
    importances = model.booster_.feature_importance(importance_type=importance_type)

    # 创建 DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    })

    # 按重要性降序排列
    importance_df = importance_df.sort_values('importance', ascending=False)

    # 添加排名
    importance_df['rank'] = range(1, len(importance_df) + 1)

    return importance_df


def plot_feature_importance(
    importance_df: pd.DataFrame,
    output_path: str,
    top_n: int = 20,
    title: str = "Feature Importance (Top 20)",
    figsize: Tuple[int, int] = (10, 8)
) -> str:
    """
    绑定 matplotlib 生成特征重要性条形图（SVG格式）

    Args:
        importance_df: 特征重要性 DataFrame
        output_path: 输出文件路径
        top_n: 显示前 N 个特征
        title: 图表标题
        figsize: 图表大小

    Returns:
        str: 保存的文件路径
    """
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    # 取前 N 个特征
    plot_df = importance_df.head(top_n).copy()
    plot_df = plot_df.sort_values('importance', ascending=True)  # 条形图从下往上

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    # 绘制水平条形图
    bars = ax.barh(
        plot_df['feature'],
        plot_df['importance'],
        color='steelblue',
        edgecolor='darkblue',
        alpha=0.8
    )

    # 在条形上添加数值标签
    for bar, importance in zip(bars, plot_df['importance']):
        ax.text(
            bar.get_width() + max(plot_df['importance']) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'{importance:.2f}',
            va='center',
            ha='left',
            fontsize=9
        )

    # 设置标题和标签
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Importance (Gain)', fontsize=11)
    ax.set_ylabel('Feature', fontsize=11)

    # 调整布局
    plt.tight_layout()

    # 保存为 SVG 格式
    svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
    plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
    plt.close(fig)

    return svg_path


def evaluate_threshold(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    thresholds: List[float] = None
) -> pd.DataFrame:
    """
    多阈值评估，找到最优召回率-精确率平衡点

    Args:
        model: 训练好的 LightGBM 模型
        X_test: 测试特征矩阵
        y_test: 测试标签
        thresholds: 阈值列表，默认为 [0.3, 0.4, 0.5, 0.6, 0.7]

    Returns:
        pd.DataFrame: 各阈值下的评估指标
    """
    from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        accuracy_score
    )

    if thresholds is None:
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

    # 获取预测概率
    y_proba = model.predict_proba(X_test)[:, 1]

    results = []

    for threshold in thresholds:
        # 根据阈值进行预测
        y_pred = (y_proba >= threshold).astype(int)

        # 计算各项指标
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        accuracy = accuracy_score(y_test, y_pred)

        # 计算 Youden's J statistic (召回率 + 特异度 - 1)
        from sklearn.metrics import confusion_matrix
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        youden_j = recall + specificity - 1

        results.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': accuracy,
            'specificity': specificity,
            'youden_j': youden_j,
            'tp': int(tp),
            'fp': int(fp),
            'tn': int(tn),
            'fn': int(fn)
        })

    results_df = pd.DataFrame(results)

    # 按 F1 降序排列，便于查看最优阈值
    results_df = results_df.sort_values('f1', ascending=False)

    return results_df


def find_optimal_threshold(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    criterion: str = 'youden'
) -> Dict[str, Any]:
    """
    找到最优分类阈值

    Args:
        model: 训练好的 LightGBM 模型
        X_test: 测试特征矩阵
        y_test: 测试标签
        criterion: 优化标准，可选 'youden', 'f1', 'recall'

    Returns:
        Dict[str, Any]: 最优阈值及对应指标
    """
    thresholds = [i / 100.0 for i in range(10, 90, 5)]  # 0.10 到 0.85
    results_df = evaluate_threshold(model, X_test, y_test, thresholds)

    if criterion == 'youden':
        best_row = results_df.loc[results_df['youden_j'].idxmax()]
    elif criterion == 'f1':
        best_row = results_df.loc[results_df['f1'].idxmax()]
    elif criterion == 'recall':
        best_row = results_df.loc[results_df['recall'].idxmax()]
    else:
        best_row = results_df.iloc[0]

    return {
        'optimal_threshold': best_row['threshold'],
        'precision': best_row['precision'],
        'recall': best_row['recall'],
        'f1': best_row['f1'],
        'accuracy': best_row['accuracy'],
        'youden_j': best_row['youden_j']
    }


def plot_roc_curve(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: str,
    figsize: Tuple[int, int] = (8, 6)
) -> str:
    """
    绘制 ROC 曲线

    Args:
        model: 训练好的 LightGBM 模型
        X_test: 测试特征矩阵
        y_test: 测试标签
        output_path: 输出文件路径
        figsize: 图表大小

    Returns:
        str: 保存的文件路径
    """
    from sklearn.metrics import roc_curve, auc

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    # 获取预测概率
    y_proba = model.predict_proba(X_test)[:, 1]

    # 计算 ROC 曲线
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    # 绘制 ROC 曲线
    ax.plot(fpr, tpr, color='steelblue', lw=2,
            label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存
    svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
    plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
    plt.close(fig)

    return svg_path


def plot_precision_recall_curve(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_path: str,
    figsize: Tuple[int, int] = (8, 6)
) -> str:
    """
    绘制精确率-召回率曲线

    Args:
        model: 训练好的 LightGBM 模型
        X_test: 测试特征矩阵
        y_test: 测试标签
        output_path: 输出文件路径
        figsize: 图表大小

    Returns:
        str: 保存的文件路径
    """
    from sklearn.metrics import precision_recall_curve, auc

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    # 获取预测概率
    y_proba = model.predict_proba(X_test)[:, 1]

    # 计算曲线
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall, precision)

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(recall, precision, color='steelblue', lw=2,
            label=f'PR curve (AUC = {pr_auc:.3f})')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=11)
    ax.set_ylabel('Precision', fontsize=11)
    ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存
    svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
    plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
    plt.close(fig)

    return svg_path


def plot_threshold_analysis(
    results_df: pd.DataFrame,
    output_path: str,
    figsize: Tuple[int, int] = (10, 6)
) -> str:
    """
    绘制多阈值分析图

    Args:
        results_df: evaluate_threshold 返回的 DataFrame
        output_path: 输出文件路径
        figsize: 图表大小

    Returns:
        str: 保存的文件路径
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    # 按阈值排序
    plot_df = results_df.sort_values('threshold')

    # 创建图表
    fig, ax = plt.subplots(figsize=figsize)

    # 绘制各指标曲线
    ax.plot(plot_df['threshold'], plot_df['precision'], 'o-',
            color='green', lw=2, label='Precision')
    ax.plot(plot_df['threshold'], plot_df['recall'], 's-',
            color='blue', lw=2, label='Recall')
    ax.plot(plot_df['threshold'], plot_df['f1'], '^-',
            color='red', lw=2, label='F1')
    ax.plot(plot_df['threshold'], plot_df['youden_j'], 'd-',
            color='orange', lw=2, label="Youden's J")

    ax.set_xlabel('Threshold', fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Threshold Analysis', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存
    svg_path = output_path if output_path.endswith('.svg') else output_path + '.svg'
    plt.savefig(svg_path, format='svg', dpi=150, bbox_inches='tight')
    plt.close(fig)

    return svg_path


def generate_evaluation_report(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: List[str],
    output_dir: str
) -> Dict[str, Any]:
    """
    生成完整的模型评估报告

    Args:
        model: 训练好的 LightGBM 模型
        X_test: 测试特征矩阵
        y_test: 测试标签
        feature_names: 特征名称列表
        output_dir: 输出目录

    Returns:
        Dict[str, Any]: 包含所有评估结果的字典
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. 计算分类指标
    metrics = evaluate_classification(model, X_test, y_test)

    # 2. 获取特征重要性
    importance_df = get_feature_importance(model, feature_names)

    # 3. 多阈值评估
    threshold_results = evaluate_threshold(model, X_test, y_test)

    # 4. 找到最优阈值
    optimal = find_optimal_threshold(model, X_test, y_test)

    # 5. 生成图表
    feature_importance_path = os.path.join(output_dir, 'feature_importance.svg')
    plot_feature_importance(importance_df, feature_importance_path, top_n=20)

    roc_path = os.path.join(output_dir, 'roc_curve.svg')
    plot_roc_curve(model, X_test, y_test, roc_path)

    pr_path = os.path.join(output_dir, 'precision_recall_curve.svg')
    plot_precision_recall_curve(model, X_test, y_test, pr_path)

    threshold_path = os.path.join(output_dir, 'threshold_analysis.svg')
    plot_threshold_analysis(threshold_results, threshold_path)

    # 6. 保存结果到 CSV
    importance_df.to_csv(
        os.path.join(output_dir, 'feature_importance.csv'),
        index=False,
        encoding='utf-8-sig'
    )
    threshold_results.to_csv(
        os.path.join(output_dir, 'threshold_evaluation.csv'),
        index=False,
        encoding='utf-8-sig'
    )

    return {
        'metrics': metrics,
        'feature_importance': importance_df.to_dict('records'),
        'threshold_results': threshold_results.to_dict('records'),
        'optimal_threshold': optimal,
        'charts': {
            'feature_importance': feature_importance_path,
            'roc_curve': roc_path,
            'precision_recall_curve': pr_path,
            'threshold_analysis': threshold_path
        }
    }
