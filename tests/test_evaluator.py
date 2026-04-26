"""
模型评估与特征重要性分析模块测试
验证 evaluate_classification, get_feature_importance, evaluate_threshold 等功能
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
import tempfile

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model.trainer import split_data, train_lightgbm, get_default_params
from model.evaluator import (
    evaluate_classification,
    get_feature_importance,
    evaluate_threshold,
    find_optimal_threshold,
    plot_feature_importance,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_threshold_analysis,
    generate_evaluation_report
)


@pytest.fixture
def sample_model_data():
    """生成样本数据并训练模型"""
    np.random.seed(42)
    n_samples = 300

    X = pd.DataFrame({
        'age': np.random.randint(18, 80, n_samples),
        'los': np.random.randint(1, 30, n_samples),
        'total_cost': np.random.randint(1000, 50000, n_samples),
        'procedure_count': np.random.randint(0, 5, n_samples),
        'icu_flag': np.random.randint(0, 2, n_samples)
    })
    # 使用 OR 替代加法，确保二分类
    y = pd.Series(((X['los'] > 10) | (X['total_cost'] > 30000)).astype(int))

    X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.2, seed=42)

    params = get_default_params()
    params['n_estimators'] = 50  # 减少迭代次数加速测试

    model, _ = train_lightgbm(X_train, y_train, X_test, y_test, params)

    feature_names = X.columns.tolist()

    return model, X_test, y_test, feature_names


class TestEvaluateClassification:
    """测试分类评估功能"""

    def test_evaluate_classification_basic(self, sample_model_data):
        """测试基本评估指标计算"""
        model, X_test, y_test, _ = sample_model_data

        metrics = evaluate_classification(model, X_test, y_test)

        # 检查所有必要指标存在
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'auc' in metrics

        # 检查指标值在合理范围内
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1'] <= 1
        assert 0 <= metrics['auc'] <= 1

    def test_evaluate_classification_confusion_matrix(self, sample_model_data):
        """测试混淆矩阵计算"""
        model, X_test, y_test, _ = sample_model_data

        metrics = evaluate_classification(model, X_test, y_test)

        # 检查混淆矩阵元素
        assert 'true_negatives' in metrics
        assert 'false_positives' in metrics
        assert 'false_negatives' in metrics
        assert 'true_positives' in metrics

        # 总数应该等于测试集大小
        total = (metrics['true_negatives'] + metrics['false_positives'] +
                 metrics['false_negatives'] + metrics['true_positives'])
        assert total == len(y_test)

    def test_evaluate_classification_specificity(self, sample_model_data):
        """测试特异度计算"""
        model, X_test, y_test, _ = sample_model_data

        metrics = evaluate_classification(model, X_test, y_test)

        assert 'specificity' in metrics
        assert 0 <= metrics['specificity'] <= 1


class TestGetFeatureImportance:
    """测试特征重要性提取"""

    def test_get_feature_importance_basic(self, sample_model_data):
        """测试基本特征重要性提取"""
        model, X_test, y_test, feature_names = sample_model_data

        importance_df = get_feature_importance(model, feature_names)

        # 检查返回的是 DataFrame
        assert isinstance(importance_df, pd.DataFrame)

        # 检查必要列存在
        assert 'feature' in importance_df.columns
        assert 'importance' in importance_df.columns
        assert 'rank' in importance_df

        # 检查特征数量
        assert len(importance_df) == len(feature_names)

    def test_get_feature_importance_sorted(self, sample_model_data):
        """测试特征重要性按降序排列"""
        model, X_test, y_test, feature_names = sample_model_data

        importance_df = get_feature_importance(model, feature_names)

        # 检查按重要性降序排列
        importances = importance_df['importance'].tolist()
        assert importances == sorted(importances, reverse=True)

    def test_get_feature_importance_rank(self, sample_model_data):
        """测试排名正确"""
        model, X_test, y_test, feature_names = sample_model_data

        importance_df = get_feature_importance(model, feature_names)

        # 检查排名从1开始连续
        ranks = importance_df['rank'].tolist()
        assert ranks == list(range(1, len(ranks) + 1))


class TestEvaluateThreshold:
    """测试多阈值评估功能"""

    def test_evaluate_threshold_basic(self, sample_model_data):
        """测试多阈值评估"""
        model, X_test, y_test, _ = sample_model_data

        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        results_df = evaluate_threshold(model, X_test, y_test, thresholds)

        # 检查返回的是 DataFrame
        assert isinstance(results_df, pd.DataFrame)

        # 检查行数等于阈值数量
        assert len(results_df) == len(thresholds)

        # 检查必要列存在
        required_cols = ['threshold', 'precision', 'recall', 'f1', 'accuracy', 'youden_j']
        for col in required_cols:
            assert col in results_df.columns

    def test_evaluate_threshold_default(self, sample_model_data):
        """测试默认阈值"""
        model, X_test, y_test, _ = sample_model_data

        results_df = evaluate_threshold(model, X_test, y_test)

        # 默认阈值列表应该是5个
        assert len(results_df) == 5

    def test_evaluate_threshold_sorted_by_f1(self, sample_model_data):
        """测试结果按F1降序排列"""
        model, X_test, y_test, _ = sample_model_data

        thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        results_df = evaluate_threshold(model, X_test, y_test, thresholds)

        # 结果应该按F1降序排列
        f1_values = results_df['f1'].tolist()
        assert f1_values == sorted(f1_values, reverse=True)


class TestFindOptimalThreshold:
    """测试最优阈值查找"""

    def test_find_optimal_threshold_youden(self, sample_model_data):
        """测试基于Youden指数的最优阈值"""
        model, X_test, y_test, _ = sample_model_data

        result = find_optimal_threshold(model, X_test, y_test, criterion='youden')

        assert 'optimal_threshold' in result
        assert 'precision' in result
        assert 'recall' in result
        assert 'f1' in result

        # Youden指数应该在结果中
        assert 'youden_j' in result

    def test_find_optimal_threshold_f1(self, sample_model_data):
        """测试基于F1的最优阈值"""
        model, X_test, y_test, _ = sample_model_data

        result = find_optimal_threshold(model, X_test, y_test, criterion='f1')

        assert 'optimal_threshold' in result
        assert result['f1'] >= 0

    def test_find_optimal_threshold_recall(self, sample_model_data):
        """测试基于召回率的最优阈值"""
        model, X_test, y_test, _ = sample_model_data

        result = find_optimal_threshold(model, X_test, y_test, criterion='recall')

        assert 'optimal_threshold' in result
        assert result['recall'] >= 0


class TestPlotFunctions:
    """测试绘图功能"""

    def test_plot_feature_importance(self, sample_model_data):
        """测试特征重要性绘图"""
        model, X_test, y_test, feature_names = sample_model_data

        importance_df = get_feature_importance(model, feature_names)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'feature_importance.svg')
            result_path = plot_feature_importance(importance_df, output_path, top_n=10)

            # 检查文件是否创建
            assert os.path.exists(result_path)
            assert result_path.endswith('.svg')

    def test_plot_roc_curve(self, sample_model_data):
        """测试ROC曲线绘图"""
        model, X_test, y_test, _ = sample_model_data

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'roc_curve.svg')
            result_path = plot_roc_curve(model, X_test, y_test, output_path)

            assert os.path.exists(result_path)
            assert result_path.endswith('.svg')

    def test_plot_precision_recall_curve(self, sample_model_data):
        """测试PR曲线绘图"""
        model, X_test, y_test, _ = sample_model_data

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'pr_curve.svg')
            result_path = plot_precision_recall_curve(model, X_test, y_test, output_path)

            assert os.path.exists(result_path)
            assert result_path.endswith('.svg')

    def test_plot_threshold_analysis(self, sample_model_data):
        """测试阈值分析图绘图"""
        model, X_test, y_test, _ = sample_model_data

        thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        results_df = evaluate_threshold(model, X_test, y_test, thresholds)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'threshold_analysis.svg')
            result_path = plot_threshold_analysis(results_df, output_path)

            assert os.path.exists(result_path)
            assert result_path.endswith('.svg')


class TestGenerateEvaluationReport:
    """测试完整评估报告生成"""

    def test_generate_evaluation_report(self, sample_model_data):
        """测试完整评估报告生成"""
        model, X_test, y_test, feature_names = sample_model_data

        with tempfile.TemporaryDirectory() as tmpdir:
            report = generate_evaluation_report(
                model, X_test, y_test, feature_names, tmpdir
            )

            # 检查返回的字典包含必要键
            assert 'metrics' in report
            assert 'feature_importance' in report
            assert 'threshold_results' in report
            assert 'optimal_threshold' in report
            assert 'charts' in report

            # 检查图表路径
            assert 'feature_importance' in report['charts']
            assert 'roc_curve' in report['charts']
            assert 'precision_recall_curve' in report['charts']
            assert 'threshold_analysis' in report['charts']

            # 检查所有图表文件是否存在
            for chart_path in report['charts'].values():
                assert os.path.exists(chart_path)

            # 检查CSV文件是否存在
            assert os.path.exists(os.path.join(tmpdir, 'feature_importance.csv'))
            assert os.path.exists(os.path.join(tmpdir, 'threshold_evaluation.csv'))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
