"""
严重度代理特征工程测试
验证 high_cost_flag, long_los_flag, complex_case_flag, severity_index 等函数
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from datetime import datetime

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from features.severity_features import (
    mark_high_cost,
    mark_long_los,
    mark_complex_diagnosis,
    mark_icu_transfer,
    mark_high_drug_ratio,
    extract_secondary_count,
    compute_severity_index,
    build_severity_proxies,
    get_feature_names,
    get_binary_feature_names
)
from features.engine import (
    build_feature_matrix,
    encode_categorical_features,
    handle_missing_values,
    get_feature_matrix,
    describe_feature_matrix
)


class TestMarkFunctions:
    """测试各项标记函数"""

    def test_mark_high_cost(self):
        assert mark_high_cost(49999) == 0
        assert mark_high_cost(50000) == 1
        assert mark_high_cost(100000) == 1
        # 自定义阈值
        assert mark_high_cost(30000, threshold=30000) == 1
        assert mark_high_cost(29999, threshold=30000) == 0

    def test_mark_long_los(self):
        assert mark_long_los(13) == 0
        assert mark_long_los(14) == 1
        assert mark_long_los(30) == 1
        # 自定义阈值
        assert mark_long_los(7, threshold=7) == 1
        assert mark_long_los(6, threshold=7) == 0

    def test_mark_complex_diagnosis(self):
        # 手术少 + 次诊少 = 普通
        assert mark_complex_diagnosis(0, 0) == 0
        assert mark_complex_diagnosis(1, 0) == 0
        assert mark_complex_diagnosis(1, 1) == 0
        # 手术多 = 复杂
        assert mark_complex_diagnosis(3, 0) == 1
        assert mark_complex_diagnosis(5, 1) == 1
        # 次诊多 = 复杂
        assert mark_complex_diagnosis(0, 2) == 1
        assert mark_complex_diagnosis(1, 3) == 1

    def test_mark_icu_transfer(self):
        assert mark_icu_transfer(0) == 0
        assert mark_icu_transfer(1) == 1
        assert mark_icu_transfer('0') == 0
        assert mark_icu_transfer('1') == 1
        assert mark_icu_transfer('是') == 1
        assert mark_icu_transfer('否') == 0
        assert mark_icu_transfer(None) == 0
        assert mark_icu_transfer(np.nan) == 0

    def test_mark_high_drug_ratio(self):
        assert mark_high_drug_ratio(0.5) == 0
        assert mark_high_drug_ratio(0.6) == 1
        assert mark_high_drug_ratio(0.8) == 1
        # 自定义阈值
        assert mark_high_drug_ratio(0.7, threshold=0.7) == 1
        assert mark_high_drug_ratio(0.69, threshold=0.7) == 0
        # NaN
        assert mark_high_drug_ratio(np.nan) == 0

    def test_extract_secondary_count(self):
        assert extract_secondary_count('感冒') == 0
        assert extract_secondary_count('感冒;发烧') == 1
        assert extract_secondary_count('感冒;发烧;咳嗽') == 2
        assert extract_secondary_count('') == 0
        assert extract_secondary_count(None) == 0


class TestComputeSeverityIndex:
    """测试严重度指数计算"""

    def test_severity_index_basic(self):
        # 普通患者：年轻、住院短、费用低、无ICU
        score = compute_severity_index(
            procedure_count=0,
            los=3,
            total_cost=5000,
            drug_cost_ratio=0.3,
            icu_flag=0,
            secondary_count=0
        )
        assert 0 <= score <= 1
        assert score < 0.25  # 普通患者分数较低

    def test_severity_index_high_severity(self):
        # 危重患者：高手术、长住院、高费用、有ICU
        score = compute_severity_index(
            procedure_count=6,
            los=30,
            total_cost=70000,
            drug_cost_ratio=0.7,
            icu_flag=1,
            secondary_count=3
        )
        assert 0 <= score <= 1
        assert score > 0.5  # 危重患者分数较高

    def test_severity_index_boundary(self):
        # 边界情况
        score_min = compute_severity_index(0, 1, 1000, 0.1, 0, 0)
        score_max = compute_severity_index(8, 45, 80000, 0.8, 1, 3)
        assert 0 <= score_min <= score_max <= 1


class TestBuildSeverityProxies:
    """测试 build_severity_proxies 函数"""

    def test_build_severity_proxies_basic(self):
        """测试基础严重度特征构建"""
        df = pd.DataFrame({
            'patient_id': ['P001', 'P002', 'P003'],
            'age': [25, 65, 45],
            'gender': ['男', '女', '男'],
            'diagnosis': ['感冒', '心脏病;糖尿病;高血压', '阑尾炎;腹膜炎'],
            'procedure_count': [0, 4, 2],
            'los': [3, 25, 10],
            'total_cost': [5000, 65000, 25000],
            'drug_cost_ratio': [0.3, 0.65, 0.5],
            'icu_flag': [0, 1, 0],
            'discharge_dept': ['内科', '心内科', '普外科']
        })

        result = build_severity_proxies(df)

        # 验证索引
        assert result.index.name == 'patient_id'

        # P001: 普通病例 - los=3, procedure=0, 无ICU
        assert result.loc['P001', 'high_cost_flag'] == 0
        assert result.loc['P001', 'long_los_flag'] == 0  # los=3 < 14
        assert result.loc['P001', 'complex_case_flag'] == 0  # procedure=0<3, secondary=0<2
        assert result.loc['P001', 'icu_transfer_flag'] == 0
        assert result.loc['P001', 'high_drug_ratio_flag'] == 0  # 0.3 < 0.6
        assert result.loc['P001', 'secondary_count'] == 0

        # P002: 危重病例 - los=25, procedure=4, 有ICU, 高费用
        assert result.loc['P002', 'high_cost_flag'] == 1
        assert result.loc['P002', 'long_los_flag'] == 1  # los=25 >= 14
        assert result.loc['P002', 'complex_case_flag'] == 1  # procedure=4 >= 3
        assert result.loc['P002', 'icu_transfer_flag'] == 1
        assert result.loc['P002', 'high_drug_ratio_flag'] == 1  # 0.65 >= 0.6
        assert result.loc['P002', 'secondary_count'] == 2

        # P003: 中等病例 - los=10, procedure=2, secondary=1
        assert result.loc['P003', 'high_cost_flag'] == 0
        assert result.loc['P003', 'long_los_flag'] == 0  # los=10 < 14
        assert result.loc['P003', 'complex_case_flag'] == 0  # procedure=2<3, secondary=1<2
        assert result.loc['P003', 'icu_transfer_flag'] == 0

    def test_build_severity_proxies_empty(self):
        """测试空 DataFrame"""
        df = pd.DataFrame(columns=[
            'patient_id', 'age', 'gender', 'diagnosis', 'procedure_count',
            'los', 'total_cost', 'drug_cost_ratio', 'icu_flag', 'discharge_dept'
        ])
        result = build_severity_proxies(df)
        assert result.empty
        assert 'severity_index' in result.columns


class TestFeatureNames:
    """测试特征名获取"""

    def test_get_feature_names(self):
        features = get_feature_names()
        assert 'high_cost_flag' in features
        assert 'long_los_flag' in features
        assert 'complex_case_flag' in features
        assert 'icu_transfer_flag' in features
        assert 'high_drug_ratio_flag' in features
        assert 'secondary_count' in features
        assert 'severity_index' in features

    def test_get_binary_feature_names(self):
        binary_features = get_binary_feature_names()
        assert 'high_cost_flag' in binary_features
        assert 'long_los_flag' in binary_features
        assert 'complex_case_flag' in binary_features
        assert 'icu_transfer_flag' in binary_features
        assert 'high_drug_ratio_flag' in binary_features
        assert 'secondary_count' not in binary_features
        assert 'severity_index' not in binary_features


class TestFeatureEngine:
    """测试特征合并与最终特征矩阵构建"""

    @pytest.fixture
    def sample_patients(self):
        """模拟患者数据"""
        return pd.DataFrame({
            'patient_id': ['P001', 'P002', 'P003', 'P004'],
            'age': [25, 65, 45, 35],
            'gender': ['男', '女', '男', '女'],
            'diagnosis': ['感冒', '心脏病;糖尿病;高血压', '阑尾炎', '肺炎;支气管炎'],
            'procedure_count': [0, 4, 2, 1],
            'los': [3, 25, 10, 7],
            'total_cost': [5000.0, 65000.0, 25000.0, 12000.0],
            'drug_cost_ratio': [0.3, 0.65, 0.5, 0.4],
            'icu_flag': [0, 1, 0, 0],
            'discharge_dept': ['内科', '心内科', '普外科', '呼吸内科']
        })

    @pytest.fixture
    def sample_followups(self):
        """模拟随访数据"""
        return pd.DataFrame({
            'patient_id': ['P001', 'P002', 'P003', 'P004'],
            'discharge_date': ['2024-01-01', '2024-01-05', '2024-01-10', '2024-01-15'],
            'followup_date': ['2024-01-15', '2024-02-01', '2024-02-01', '2024-02-20'],
            'followup_result': ['依从', '失访', '依从', '失访'],
            'followup_method': ['电话', '电话', '门诊', '短信'],
            'department': ['内科', '心内科', '普外科', '呼吸内科']
        })

    def test_build_feature_matrix_basic(self, sample_patients, sample_followups):
        """测试基础特征矩阵构建"""
        X, y = build_feature_matrix(sample_patients, sample_followups)

        # 验证样本数
        assert len(X) == 4
        assert len(y) == 4

        # 验证索引
        assert X.index.name == 'patient_id'
        assert list(X.index) == ['P001', 'P002', 'P003', 'P004']

        # 验证标签
        assert y['P001'] == 0  # 依从
        assert y['P002'] == 1  # 失访
        assert y['P003'] == 0  # 依从
        assert y['P004'] == 1  # 失访

    def test_build_feature_matrix_no_followups(self, sample_patients):
        """测试没有随访数据的情况"""
        empty_followups = pd.DataFrame(columns=[
            'patient_id', 'discharge_date', 'followup_date',
            'followup_result', 'followup_method', 'department'
        ])
        X, y = build_feature_matrix(sample_patients, empty_followups)

        # 验证样本数
        assert len(X) == 4
        assert len(y) == 4

        # 没有随访记录的患者标签应为 0（默认填充为"依从"）
        assert all(v == 0 for v in y.values)

    def test_encode_categorical_features(self, sample_patients):
        """测试类别特征编码"""
        result = encode_categorical_features(sample_patients)

        # gender_encoded 应存在，gender 不应存在
        assert 'gender_encoded' in result.columns
        assert 'gender' not in result.columns

        # discharge_dept_encoded 应存在，discharge_dept 不应存在
        assert 'discharge_dept_encoded' in result.columns
        assert 'discharge_dept' not in result.columns

        # 验证编码值
        assert result['gender_encoded'].dtype in [np.int64, np.int32]
        assert result['discharge_dept_encoded'].dtype in [np.int64, np.int32]

    def test_handle_missing_values(self):
        """测试缺失值处理"""
        df = pd.DataFrame({
            'patient_id': ['P001', 'P002', 'P003'],
            'age': [25, np.nan, 45],
            'gender': ['男', '女', None],
            'los': [3, 10, 5]
        })
        df = df.set_index('patient_id')

        result = handle_missing_values(df)

        # 数值型缺失值用中位数填充
        assert not pd.isna(result.loc['P002', 'age'])
        assert result.loc['P002', 'age'] == 35  # (25 + 45) / 2

    def test_feature_matrix_structure(self, sample_patients, sample_followups):
        """测试特征矩阵包含所有预期特征类型"""
        X, y = build_feature_matrix(sample_patients, sample_followups)

        # 验证数值型特征存在
        numeric_features = ['age', 'los', 'total_cost', 'procedure_count', 'drug_cost_ratio']
        for feat in numeric_features:
            assert feat in X.columns, f"Missing feature: {feat}"

        # 验证 one-hot 编码特征存在
        one_hot_features = [
            'age_group_<30', 'age_group_30-50', 'age_group_50-70', 'age_group_>=70',
            'los_group_1-3', 'los_group_4-7', 'los_group_8-14', 'los_group_>=15',
            'cost_group_<5000', 'cost_group_5000-20000', 'cost_group_20000-50000', 'cost_group_>=50000'
        ]
        for feat in one_hot_features:
            assert feat in X.columns, f"Missing one-hot feature: {feat}"

        # 验证严重度特征存在
        severity_features = ['high_cost_flag', 'long_los_flag', 'severity_index']
        for feat in severity_features:
            assert feat in X.columns, f"Missing severity feature: {feat}"

        # 验证随访历史特征存在
        followup_features = ['no_show_count', 'followup_response_rate']
        for feat in followup_features:
            assert feat in X.columns, f"Missing followup feature: {feat}"

        # 验证编码后的类别特征存在
        assert 'gender_encoded' in X.columns
        assert 'discharge_dept_encoded' in X.columns

    def test_describe_feature_matrix(self, sample_patients, sample_followups):
        """测试特征矩阵描述统计"""
        X, y = build_feature_matrix(sample_patients, sample_followups)
        desc = describe_feature_matrix(X, y)

        assert desc['n_samples'] == 4
        assert desc['n_features'] == X.shape[1]
        assert 'feature_names' in desc
        assert 0 <= desc['positive_rate'] <= 1
        assert desc['positive_count'] + desc['negative_count'] == 4


class TestEngineIntegration:
    """集成测试：使用真实生成的模拟数据"""

    def test_engine_with_real_data(self):
        """使用 data/sample_patients.csv 和 data/sample_followups.csv 测试"""
        data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        patients_path = os.path.join(data_dir, 'sample_patients.csv')
        followups_path = os.path.join(data_dir, 'sample_followups.csv')

        # 检查数据文件是否存在
        if not os.path.exists(patients_path) or not os.path.exists(followups_path):
            pytest.skip("Sample data files not found")

        # 使用固定参考日期确保可复现性
        reference_date = datetime(2024, 6, 1)

        X, y, feature_names = get_feature_matrix(
            patients_path, followups_path, reference_date
        )

        # 验证数据维度
        assert len(X) > 0, "Feature matrix should not be empty"
        assert len(y) == len(X), "Labels count should match samples"
        assert len(feature_names) == X.shape[1], "Feature names count should match columns"

        # 验证没有缺失值
        assert not X.isna().any().any(), "Feature matrix should not contain NaN values"

        # 验证标签分布
        positive_rate = y.mean()
        assert 0 <= positive_rate <= 1, "Positive rate should be between 0 and 1"

        # 验证特征名称类型
        assert all(isinstance(name, str) for name in feature_names)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])