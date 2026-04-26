"""
患者基础特征工程测试
验证 age_group, los_group, cost_group, procedure_level 等分段函数
"""

import pytest
import pandas as pd
import sys
import os

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from features.patient_features import (
    extract_age_group,
    extract_los_group,
    extract_cost_group,
    extract_procedure_level,
    extract_diagnosis_complexity,
    extract_high_cost_flag,
    extract_long_los_flag,
    extract_icu_flag_as_numeric,
    build_patient_features,
    get_feature_names,
    one_hot_encode_groups
)


class TestExtractFunctions:
    """测试各个分段提取函数"""

    def test_extract_age_group(self):
        assert extract_age_group(25) == '<30'
        assert extract_age_group(30) == '30-50'
        assert extract_age_group(49) == '30-50'
        assert extract_age_group(50) == '50-70'
        assert extract_age_group(69) == '50-70'
        assert extract_age_group(70) == '>=70'
        assert extract_age_group(90) == '>=70'

    def test_extract_los_group(self):
        assert extract_los_group(1) == '1-3'
        assert extract_los_group(3) == '1-3'
        assert extract_los_group(4) == '4-7'
        assert extract_los_group(7) == '4-7'
        assert extract_los_group(8) == '8-14'
        assert extract_los_group(14) == '8-14'
        assert extract_los_group(15) == '>=15'
        assert extract_los_group(30) == '>=15'

    def test_extract_cost_group(self):
        assert extract_cost_group(1000) == '<5000'
        assert extract_cost_group(4999) == '<5000'
        assert extract_cost_group(5000) == '5000-20000'
        assert extract_cost_group(19999) == '5000-20000'
        assert extract_cost_group(20000) == '20000-50000'
        assert extract_cost_group(49999) == '20000-50000'
        assert extract_cost_group(50000) == '>=50000'
        assert extract_cost_group(100000) == '>=50000'

    def test_extract_procedure_level(self):
        assert extract_procedure_level(0) == '0'
        assert extract_procedure_level(1) == '1-2'
        assert extract_procedure_level(2) == '1-2'
        assert extract_procedure_level(3) == '>=3'
        assert extract_procedure_level(8) == '>=3'

    def test_extract_diagnosis_complexity(self):
        assert extract_diagnosis_complexity('感冒') == 1
        assert extract_diagnosis_complexity('感冒;发烧') == 2
        assert extract_diagnosis_complexity('感冒;发烧;咳嗽;头痛') == 4
        assert extract_diagnosis_complexity('') == 0
        assert extract_diagnosis_complexity(None) == 0

    def test_extract_high_cost_flag(self):
        assert extract_high_cost_flag(49999) == 0
        assert extract_high_cost_flag(50000) == 1
        assert extract_high_cost_flag(100000) == 1

    def test_extract_long_los_flag(self):
        assert extract_long_los_flag(13) == 0
        assert extract_long_los_flag(14) == 1
        assert extract_long_los_flag(30) == 1

    def test_extract_icu_flag_as_numeric(self):
        assert extract_icu_flag_as_numeric(0) == 0
        assert extract_icu_flag_as_numeric(1) == 1
        assert extract_icu_flag_as_numeric('0') == 0
        assert extract_icu_flag_as_numeric('1') == 1
        assert extract_icu_flag_as_numeric('是') == 1
        assert extract_icu_flag_as_numeric('否') == 0
        assert extract_icu_flag_as_numeric(None) == 0


class TestBuildPatientFeatures:
    """测试 build_patient_features 函数"""

    def test_build_patient_features_basic(self):
        """测试基础特征构建"""
        df = pd.DataFrame({
            'patient_id': ['P001', 'P002'],
            'age': [25, 65],
            'gender': ['男', '女'],
            'diagnosis': ['感冒', '心脏病;糖尿病'],
            'procedure_count': [0, 3],
            'los': [3, 20],
            'total_cost': [5000, 60000],
            'drug_cost_ratio': [0.3, 0.5],
            'icu_flag': [0, 1],
            'discharge_dept': ['内科', '心内科']
        })

        result = build_patient_features(df)

        # 验证分段特征
        assert result.loc[0, 'age_group'] == '<30'
        assert result.loc[1, 'age_group'] == '50-70'
        assert result.loc[0, 'los_group'] == '1-3'
        assert result.loc[1, 'los_group'] == '>=15'
        assert result.loc[0, 'cost_group'] == '5000-20000'
        assert result.loc[1, 'cost_group'] == '>=50000'
        assert result.loc[0, 'procedure_level'] == '0'
        assert result.loc[1, 'procedure_level'] == '>=3'

        # 验证数值型派生特征
        assert result.loc[0, 'diagnosis_count'] == 1
        assert result.loc[1, 'diagnosis_count'] == 2
        assert result.loc[0, 'high_cost_flag'] == 0
        assert result.loc[1, 'high_cost_flag'] == 1
        assert result.loc[0, 'long_los_flag'] == 0
        assert result.loc[1, 'long_los_flag'] == 1
        assert result.loc[0, 'icu_flag_numeric'] == 0
        assert result.loc[1, 'icu_flag_numeric'] == 1


class TestOneHotEncode:
    """测试 one-hot 编码"""

    def test_one_hot_encode_groups(self):
        """测试 one-hot 编码"""
        df = pd.DataFrame({
            'patient_id': ['P001', 'P002', 'P003', 'P004'],
            'age_group': ['<30', '30-50', '50-70', '>=70'],
            'los_group': ['1-3', '4-7', '8-14', '>=15'],
            'cost_group': ['<5000', '5000-20000', '20000-50000', '>=50000'],
            'procedure_level': ['0', '1-2', '>=3', '0']
        })

        result = one_hot_encode_groups(df)

        # 验证年龄 one-hot
        assert result.loc[0, 'age_group_<30'] == 1
        assert result.loc[0, 'age_group_30-50'] == 0
        assert result.loc[1, 'age_group_30-50'] == 1

        # 验证住院天数 one-hot
        assert result.loc[0, 'los_group_1-3'] == 1
        assert result.loc[1, 'los_group_4-7'] == 1

        # 验证费用 one-hot
        assert result.loc[0, 'cost_group_<5000'] == 1
        assert result.loc[1, 'cost_group_5000-20000'] == 1

        # 验证手术等级 one-hot
        assert result.loc[0, 'procedure_level_0'] == 1
        assert result.loc[2, 'procedure_level_>=3'] == 1


class TestGetFeatureNames:
    """测试特征名获取"""

    def test_get_feature_names(self):
        """验证特征名列表"""
        features = get_feature_names()
        assert 'age' in features
        assert 'los' in features
        assert 'total_cost' in features
        assert 'procedure_count' in features
        assert 'drug_cost_ratio' in features
        assert 'age_group_<30' in features
        assert 'los_group_1-3' in features
        assert 'cost_group_<5000' in features
        assert 'procedure_level_0' in features
        assert 'diagnosis_count' in features
        assert 'high_cost_flag' in features
        assert 'long_los_flag' in features
        assert 'icu_flag_numeric' in features


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
