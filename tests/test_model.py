"""
LightGBM 模型训练模块测试
验证 split_data, compute_class_weight, get_default_params, train_lightgbm, save_model, load_model
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
import tempfile
import json

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model.trainer import (
    split_data,
    compute_class_weight,
    get_default_params,
    train_lightgbm,
    evaluate_model,
    save_model,
    load_model,
    train_and_evaluate
)
from model.risk_scorer import (
    predict_proba,
    stratify_risk,
    find_optimal_thresholds,
    build_risk_report,
    get_risk_summary,
    save_risk_report,
    save_high_risk_patients,
    save_risk_summary_json
)


class TestSplitData:
    """测试数据划分功能"""

    def test_split_data_basic(self):
        """测试基本划分功能"""
        np.random.seed(42)
        X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100)
        })
        y = pd.Series(np.random.randint(0, 2, 100))

        X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.2, seed=42)

        assert len(X_train) == 80
        assert len(X_test) == 20
        assert len(y_train) == 80
        assert len(y_test) == 20

    def test_split_data_stratify(self):
        """测试分层抽样保持类别比例"""
        np.random.seed(42)
        X = pd.DataFrame({'feature1': np.random.randn(100)})
        # 30% 正例，70% 负例
        y = pd.Series([1] * 30 + [0] * 70)

        X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.3, seed=42)

        # 检查训练集和测试集的类别比例
        train_ratio = y_train.mean()
        test_ratio = y_test.mean()
        assert abs(train_ratio - 0.3) < 0.1
        assert abs(test_ratio - 0.3) < 0.1

    def test_split_data_different_ratios(self):
        """测试不同划分比例"""
        X = pd.DataFrame({'f': np.random.randn(100)})
        y = pd.Series(np.random.randint(0, 2, 100))

        for ratio in [0.1, 0.2, 0.3, 0.5]:
            X_train, X_test, _, _ = split_data(X, y, test_ratio=ratio, seed=42)
            assert len(X_test) == int(100 * ratio)
            assert len(X_train) == 100 - int(100 * ratio)

    def test_split_data_reproducibility(self):
        """测试相同种子产生相同划分"""
        X = pd.DataFrame({'f': np.random.randn(100)})
        y = pd.Series(np.random.randint(0, 2, 100))

        X_train1, X_test1, _, _ = split_data(X, y, seed=42)
        X_train2, X_test2, _, _ = split_data(X, y, seed=42)

        pd.testing.assert_frame_equal(X_train1, X_train2)
        pd.testing.assert_frame_equal(X_test1, X_test2)


class TestComputeClassWeight:
    """测试类别权重计算"""

    def test_compute_class_weight_balanced(self):
        """测试平衡类别权重"""
        y = np.array([0, 0, 0, 0, 1, 1])  # 4 负例，2 正例
        weights = compute_class_weight(y)

        # 平衡权重：负例权重 = 6/(2*4) = 0.75，正例权重 = 6/(2*2) = 1.5
        assert weights[0] < weights[1]  # 正例权重应该更大
        assert weights[0] == 0.75
        assert weights[1] == 1.5

    def test_compute_class_weight_skewed(self):
        """测试严重不平衡情况"""
        y = np.array([0] * 90 + [1] * 10)  # 90 负例，10 正例
        weights = compute_class_weight(y)

        # 正例权重应该明显更大
        assert weights[1] > weights[0]
        assert weights[1] > 1.0
        assert weights[0] < 1.0

    def test_compute_class_weight_equal(self):
        """测试平衡数据集"""
        y = np.array([0, 0, 1, 1])  # 2 负例，2 正例
        weights = compute_class_weight(y)

        # 平衡数据集，权重应该相等
        assert abs(weights[0] - weights[1]) < 0.01


class TestGetDefaultParams:
    """测试默认参数"""

    def test_get_default_params_keys(self):
        """测试默认参数包含必要键"""
        params = get_default_params()

        required_keys = [
            'objective', 'metric', 'boosting_type', 'n_estimators',
            'max_depth', 'learning_rate', 'random_state'
        ]
        for key in required_keys:
            assert key in params

    def test_get_default_params_values(self):
        """测试默认参数值正确"""
        params = get_default_params()

        assert params['objective'] == 'binary'
        assert params['n_estimators'] == 200
        assert params['max_depth'] == 5
        assert params['learning_rate'] == 0.05
        assert params['random_state'] == 42


class TestTrainLightGBM:
    """测试 LightGBM 训练"""

    @pytest.fixture
    def sample_data(self):
        """生成样本数据"""
        np.random.seed(42)
        n_samples = 200

        X = pd.DataFrame({
            'age': np.random.randint(18, 80, n_samples),
            'los': np.random.randint(1, 30, n_samples),
            'total_cost': np.random.randint(1000, 50000, n_samples),
            'procedure_count': np.random.randint(0, 5, n_samples),
            'icu_flag': np.random.randint(0, 2, n_samples)
        })
        # 修复：使用 OR 替代加法，确保二分类（0 或 1）
        y = pd.Series(((X['los'] > 10) | (X['total_cost'] > 30000)).astype(int))

        return X, y

    def test_train_lightgbm_basic(self, sample_data):
        """测试基本训练功能"""
        X, y = sample_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.2, seed=42)

        model, metrics = train_lightgbm(X_train, y_train, X_test, y_test)

        assert model is not None
        assert 'accuracy' in metrics
        assert 'auc' in metrics
        assert 'f1' in metrics

    def test_train_lightgbm_evaluate(self, sample_data):
        """测试评估指标计算"""
        X, y = sample_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.2, seed=42)

        params = get_default_params()
        params['n_estimators'] = 50  # 减少迭代次数加速测试

        model, metrics = train_lightgbm(X_train, y_train, X_test, y_test, params)

        # 检查指标值在合理范围内
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1'] <= 1
        assert 0 <= metrics['auc'] <= 1

    def test_train_lightgbm_with_custom_params(self, sample_data):
        """测试自定义参数"""
        X, y = sample_data
        X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.2, seed=42)

        custom_params = {
            'objective': 'binary',
            'n_estimators': 100,
            'max_depth': 3,
            'learning_rate': 0.1,
            'random_state': 42
        }

        model, metrics = train_lightgbm(X_train, y_train, X_test, y_test, custom_params)

        assert model is not None
        assert model.max_depth == 3
        assert model.n_estimators == 100


class TestSaveAndLoadModel:
    """测试模型保存和加载"""

    @pytest.fixture
    def trained_model(self):
        """生成训练好的模型"""
        np.random.seed(42)
        n_samples = 200

        X = pd.DataFrame({
            'age': np.random.randint(18, 80, n_samples),
            'los': np.random.randint(1, 30, n_samples),
            'total_cost': np.random.randint(1000, 50000, n_samples),
        })
        y = pd.Series((X['los'] > 10).astype(int))

        X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.2, seed=42)
        model, _ = train_lightgbm(X_train, y_train, X_test, y_test, get_default_params())

        return model, X_test, y_test

    def test_save_and_load_model(self, trained_model):
        """测试模型保存和加载"""
        model, X_test, y_test = trained_model

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'model.pkl')

            # 保存模型
            save_model(model, model_path)
            assert os.path.exists(model_path)

            # 加载模型
            loaded_model, features = load_model(model_path)
            assert loaded_model is not None

            # 检查加载的模型可以正常预测
            y_pred = loaded_model.predict(X_test)
            assert len(y_pred) == len(y_test)

    def test_load_model_feature_names(self, trained_model):
        """测试加载模型时特征名称"""
        model, X_test, y_test = trained_model

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'model.pkl')

            # 保存带特征名的模型
            save_model(model, model_path)
            assert os.path.exists(model_path)

            # 加载并验证特征名
            loaded_model, features = load_model(model_path)
            assert isinstance(features, list)


class TestTrainAndEvaluate:
    """测试便捷训练评估封装"""

    def test_train_and_evaluate_basic(self):
        """测试基本训练评估流程"""
        np.random.seed(42)
        n_samples = 200

        X = pd.DataFrame({
            'age': np.random.randint(18, 80, n_samples),
            'los': np.random.randint(1, 30, n_samples),
            'total_cost': np.random.randint(1000, 50000, n_samples),
        })
        y = pd.Series((X['los'] > 10).astype(int))

        model, result = train_and_evaluate(X, y, test_ratio=0.2, seed=42)

        assert 'model' in result
        assert 'metrics' in result
        assert 'X_train' in result
        assert 'X_test' in result
        assert 'y_train' in result
        assert 'y_test' in result
        assert 0 <= result['metrics']['auc'] <= 1

    def test_train_and_evaluate_reproducibility(self):
        """测试相同数据产生相同结果"""
        np.random.seed(42)
        n_samples = 100

        X = pd.DataFrame({'f': np.random.randn(n_samples)})
        y = pd.Series(np.random.randint(0, 2, n_samples))

        _, result1 = train_and_evaluate(X, y, seed=42)
        _, result2 = train_and_evaluate(X, y, seed=42)

        assert result1['metrics']['auc'] == result2['metrics']['auc']


class TestPredictProba:
    """测试预测概率返回"""

    @pytest.fixture
    def trained_model_data(self):
        """生成训练好的模型和测试数据"""
        np.random.seed(42)
        n_samples = 200

        X = pd.DataFrame({
            'age': np.random.randint(18, 80, n_samples),
            'los': np.random.randint(1, 30, n_samples),
            'total_cost': np.random.randint(1000, 50000, n_samples),
        })
        y = pd.Series((X['los'] > 10).astype(int))

        X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.2, seed=42)
        model, _ = train_lightgbm(X_train, y_train, X_test, y_test)

        return model, X_test, y_test

    def test_predict_proba_shape(self, trained_model_data):
        """测试预测概率形状"""
        model, X_test, _ = trained_model_data
        proba = predict_proba(model, X_test)

        assert proba.shape[0] == len(X_test)
        assert len(proba.shape) == 1

    def test_predict_proba_range(self, trained_model_data):
        """测试预测概率范围在 [0, 1]"""
        model, X_test, _ = trained_model_data
        proba = predict_proba(model, X_test)

        assert proba.min() >= 0
        assert proba.max() <= 1


class TestStratifyRisk:
    """测试风险分层功能"""

    def test_stratify_risk_basic(self):
        """测试基本分层功能"""
        proba = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        risk_df = stratify_risk(proba)

        assert len(risk_df) == 5
        assert 'proba' in risk_df.columns
        assert 'risk_level' in risk_df.columns
        # proba=0.7 >= high threshold (0.7), so classified as high
        assert list(risk_df['risk_level']) == ['low', 'low', 'medium', 'high', 'high']

    def test_stratify_risk_default_thresholds(self):
        """测试默认阈值分层"""
        proba = np.array([0.39, 0.4, 0.69, 0.7, 0.9])
        risk_df = stratify_risk(proba)

        # medium=0.4, high=0.7
        assert risk_df['risk_level'].iloc[0] == 'low'
        assert risk_df['risk_level'].iloc[1] == 'medium'
        assert risk_df['risk_level'].iloc[2] == 'medium'
        assert risk_df['risk_level'].iloc[3] == 'high'
        assert risk_df['risk_level'].iloc[4] == 'high'

    def test_stratify_risk_custom_thresholds(self):
        """测试自定义阈值"""
        proba = np.array([0.2, 0.4, 0.6, 0.8])
        thresholds = {'high': 0.75, 'medium': 0.5}
        risk_df = stratify_risk(proba, thresholds)

        assert risk_df['risk_level'].iloc[0] == 'low'
        assert risk_df['risk_level'].iloc[1] == 'low'
        assert risk_df['risk_level'].iloc[2] == 'medium'
        assert risk_df['risk_level'].iloc[3] == 'high'

    def test_stratify_risk_counts(self):
        """测试各风险层人数统计"""
        np.random.seed(42)
        proba = np.random.rand(100)
        risk_df = stratify_risk(proba)

        counts = risk_df['risk_level'].value_counts()
        assert counts['high'] + counts['medium'] + counts['low'] == 100


class TestFindOptimalThresholds:
    """测试最优阈值搜索"""

    def test_find_optimal_thresholds_basic(self):
        """测试基本功能"""
        np.random.seed(42)
        n_samples = 200

        X = pd.DataFrame({
            'age': np.random.randint(18, 80, n_samples),
            'los': np.random.randint(1, 30, n_samples),
            'total_cost': np.random.randint(1000, 50000, n_samples),
        })
        y = pd.Series((X['los'] > 10).astype(int))

        X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.2, seed=42)
        model, _ = train_lightgbm(X_train, y_train, X_test, y_test)
        proba = predict_proba(model, X_test)

        result = find_optimal_thresholds(y_test, proba)

        assert 'high' in result
        assert 'medium' in result
        assert 'youden_index' in result
        assert 0 <= result['high'] <= 1
        assert 0 <= result['medium'] <= 1
        assert result['high'] > result['medium']
        assert -1 <= result['youden_index'] <= 1

    def test_find_optimal_thresholds_youden_valid(self):
        """测试 Youden Index 在有效范围内"""
        np.random.seed(42)
        n_samples = 100

        X = pd.DataFrame({'f': np.random.randn(n_samples)})
        y = pd.Series(np.random.randint(0, 2, n_samples))

        X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.2, seed=42)
        model, _ = train_lightgbm(X_train, y_train, X_test, y_test)
        proba = predict_proba(model, X_test)

        result = find_optimal_thresholds(y_test, proba)

        # Youden Index 范围 [-1, 1]
        assert -1 <= result['youden_index'] <= 1


class TestBuildRiskReport:
    """测试风险报告生成"""

    @pytest.fixture
    def sample_patients_df(self):
        """生成样本患者数据"""
        np.random.seed(42)
        n_samples = 100
        return pd.DataFrame({
            'patient_id': [f'P{i:04d}' for i in range(n_samples)],
            'age': np.random.randint(18, 80, n_samples),
            'gender': np.random.choice(['M', 'F'], n_samples),
            'los': np.random.randint(1, 30, n_samples),
            'total_cost': np.random.randint(1000, 50000, n_samples),
            'discharge_dept': np.random.choice(['内科', '外科', '儿科', '妇科'], n_samples)
        })

    def test_build_risk_report_basic(self, sample_patients_df):
        """测试基本报告生成"""
        proba = np.random.rand(100)
        risk_df = stratify_risk(proba)

        report_df = build_risk_report(sample_patients_df, risk_df, proba)

        assert 'risk_score' in report_df.columns
        assert 'risk_level' in report_df.columns
        assert 'risk_level_num' in report_df.columns
        assert len(report_df) == 100

    def test_build_risk_report_sorted(self, sample_patients_df):
        """测试报告按风险评分降序排列"""
        proba = np.array([0.1, 0.5, 0.9, 0.3, 0.7])
        risk_df = stratify_risk(proba)

        report_df = build_risk_report(sample_patients_df.head(5), risk_df, proba)

        # 验证按风险评分降序排列
        scores = report_df['risk_score'].values.tolist()
        assert scores == sorted(scores, reverse=True)

    def test_build_risk_report_risk_level_mapping(self, sample_patients_df):
        """测试风险等级数值映射正确"""
        proba = np.array([0.1, 0.5, 0.9])
        risk_df = stratify_risk(proba)

        report_df = build_risk_report(sample_patients_df.head(3), risk_df, proba)

        # low=1, medium=2, high=3
        assert report_df[report_df['risk_score'] == 0.1]['risk_level_num'].iloc[0] == 1
        assert report_df[report_df['risk_score'] == 0.5]['risk_level_num'].iloc[0] == 2
        assert report_df[report_df['risk_score'] == 0.9]['risk_level_num'].iloc[0] == 3


class TestGetRiskSummary:
    """测试风险汇总统计"""

    def test_get_risk_summary_basic(self):
        """测试基本汇总统计"""
        # proba=0.7 >= high threshold (0.7) → high
        proba = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        risk_df = stratify_risk(proba)

        summary = get_risk_summary(risk_df)

        assert summary['total'] == 5
        # 0.7 >= high threshold, so classified as high (not medium)
        assert summary['high_risk_count'] == 2
        assert summary['medium_risk_count'] == 1
        assert summary['low_risk_count'] == 2
        assert summary['high_risk_ratio'] == 40.0
        assert summary['medium_risk_ratio'] == 20.0
        assert summary['low_risk_ratio'] == 40.0

    def test_get_risk_summary_with_dept(self):
        """测试带科室分布的汇总"""
        # 0.9 >= 0.7 → high (P003), 0.8 >= 0.7 → high (P004)
        proba = np.array([0.1, 0.5, 0.9, 0.8, 0.6])
        risk_df = stratify_risk(proba)

        patients_df = pd.DataFrame({
            'patient_id': ['P001', 'P002', 'P003', 'P004', 'P005'],
            'discharge_dept': ['内科', '内科', '外科', '外科', '儿科']
        })

        summary = get_risk_summary(risk_df, patients_df)

        assert 'high_risk_by_dept' in summary
        # P003(0.9) and P004(0.8) are high risk, both in 外科
        assert '外科' in summary['high_risk_by_dept']
        assert summary['high_risk_by_dept']['外科'] == 2


class TestSaveRiskReport:
    """测试风险报告保存功能"""

    @pytest.fixture
    def sample_report_df(self):
        """生成样本报告数据"""
        np.random.seed(42)
        n_samples = 50
        patients_df = pd.DataFrame({
            'patient_id': [f'P{i:04d}' for i in range(n_samples)],
            'age': np.random.randint(18, 80, n_samples),
            'gender': np.random.choice(['M', 'F'], n_samples),
            'los': np.random.randint(1, 30, n_samples),
            'total_cost': np.random.randint(1000, 50000, n_samples),
        })
        proba = np.random.rand(n_samples)
        risk_df = stratify_risk(proba)
        return build_risk_report(patients_df, risk_df, proba)

    def test_save_risk_report(self, sample_report_df):
        """测试保存风险报告"""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = save_risk_report(sample_report_df, tmpdir, 'risk_report.csv')

            assert os.path.exists(filepath)
            loaded_df = pd.read_csv(filepath)
            assert len(loaded_df) == len(sample_report_df)
            assert 'risk_score' in loaded_df.columns

    def test_save_high_risk_patients(self, sample_report_df):
        """测试保存高风险患者清单"""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath, count = save_high_risk_patients(
                sample_report_df, tmpdir, limit=10, filename='high_risk.csv'
            )

            assert os.path.exists(filepath)
            loaded_df = pd.read_csv(filepath)
            assert len(loaded_df) <= 10
            # 验证都是高风险
            assert all(loaded_df['risk_level'] == 'high')

    def test_save_risk_summary_json(self, sample_report_df):
        """测试保存风险汇总 JSON"""
        with tempfile.TemporaryDirectory() as tmpdir:
            proba = sample_report_df['risk_score'].values
            risk_df = stratify_risk(proba)
            summary = get_risk_summary(risk_df)

            filepath = save_risk_summary_json(summary, tmpdir, 'summary.json')

            assert os.path.exists(filepath)
            with open(filepath, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
            assert loaded['total'] == 50
            assert 'high_risk_count' in loaded


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
