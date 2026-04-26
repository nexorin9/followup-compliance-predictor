"""
测试 — 随访历史特征工程
验证随访记录特征提取的正确性
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.features.followup_features import (
    extract_no_show_count,
    extract_death_count,
    extract_followup_response_rate,
    extract_followup_count,
    extract_days_since_last_followup,
    extract_first_followup_date,
    extract_last_followup_date,
    extract_followup_method_distribution,
    build_followup_features,
    get_feature_names
)


class TestExtractNoShowCount:
    """测试 extract_no_show_count 函数"""

    def test_no_show_count_basic(self):
        """基本失访计数测试"""
        followups = pd.DataFrame({
            'patient_id': ['P001', 'P001', 'P002', 'P002', 'P003'],
            'followup_result': ['依从', '失访', '依从', '依从', '失访']
        })

        result = extract_no_show_count(followups)

        assert result['P001'] == 1
        assert result['P002'] == 0
        assert result['P003'] == 1

    def test_no_show_count_all_compliant(self):
        """全部依从情况"""
        followups = pd.DataFrame({
            'patient_id': ['P001', 'P002'],
            'followup_result': ['依从', '依从']
        })

        result = extract_no_show_count(followups)

        assert result['P001'] == 0
        assert result['P002'] == 0

    def test_no_show_count_empty(self):
        """空 DataFrame"""
        followups = pd.DataFrame(columns=['patient_id', 'followup_result'])

        result = extract_no_show_count(followups)

        assert len(result) == 0


class TestExtractDeathCount:
    """测试 extract_death_count 函数"""

    def test_death_count_basic(self):
        """基本死亡计数测试"""
        followups = pd.DataFrame({
            'patient_id': ['P001', 'P001', 'P002', 'P003'],
            'followup_result': ['依从', '死亡', '依从', '死亡']
        })

        result = extract_death_count(followups)

        assert result['P001'] == 1
        assert result['P002'] == 0
        assert result['P003'] == 1


class TestExtractFollowupResponseRate:
    """测试 extract_followup_response_rate 函数"""

    def test_response_rate_full_compliant(self):
        """全部依从"""
        followups = pd.DataFrame({
            'patient_id': ['P001', 'P001'],
            'followup_result': ['依从', '依从']
        })

        result = extract_followup_response_rate(followups)

        assert result['P001'] == 1.0

    def test_response_rate_partial_compliant(self):
        """部分依从"""
        followups = pd.DataFrame({
            'patient_id': ['P001', 'P001', 'P001', 'P001'],
            'followup_result': ['依从', '依从', '失访', '死亡']
        })

        result = extract_followup_response_rate(followups)

        assert result['P001'] == 0.5

    def test_response_rate_empty(self):
        """空 DataFrame"""
        followups = pd.DataFrame(columns=['patient_id', 'followup_result'])

        result = extract_followup_response_rate(followups)

        assert len(result) == 0


class TestExtractFollowupCount:
    """测试 extract_followup_count 函数"""

    def test_followup_count_basic(self):
        """基本随访次数统计"""
        followups = pd.DataFrame({
            'patient_id': ['P001', 'P001', 'P001', 'P002', 'P002']
        })

        result = extract_followup_count(followups)

        assert result['P001'] == 3
        assert result['P002'] == 2


class TestExtractDaysSinceLastFollowup:
    """测试 extract_days_since_last_followup 函数"""

    def test_days_since_last_followup(self):
        """距上次随访天数计算"""
        today = datetime(2024, 6, 15)
        followups = pd.DataFrame({
            'patient_id': ['P001', 'P001', 'P002'],
            'followup_date': ['2024-06-01', '2024-06-10', '2024-05-20']
        })

        result = extract_days_since_last_followup(followups, today)

        # P001 最后随访是 2024-06-10，距今 5 天
        assert result['P001'] == 5
        # P002 最后随访是 2024-05-20，距今 26 天
        assert result['P002'] == 26

    def test_days_since_last_followup_empty(self):
        """空 DataFrame"""
        followups = pd.DataFrame(columns=['patient_id', 'followup_date'])

        result = extract_days_since_last_followup(followups)

        assert len(result) == 0


class TestExtractFollowupMethodDistribution:
    """测试 extract_followup_method_distribution 函数"""

    def test_method_distribution(self):
        """随访方式分布"""
        followups = pd.DataFrame({
            'patient_id': ['P001', 'P001', 'P001', 'P001'],
            'followup_method': ['电话', '电话', '门诊', '短信']
        })

        result = extract_followup_method_distribution(followups)

        assert result.loc['P001', 'phone_ratio'] == 0.5
        assert result.loc['P001', 'outpatient_ratio'] == 0.25
        assert result.loc['P001', 'sms_ratio'] == 0.25

    def test_method_distribution_empty(self):
        """空 DataFrame"""
        followups = pd.DataFrame(columns=['patient_id', 'followup_method'])

        result = extract_followup_method_distribution(followups)

        assert result.empty


class TestBuildFollowupFeatures:
    """测试 build_followup_features 主函数"""

    def test_build_followup_features_basic(self):
        """基本特征构建"""
        today = datetime(2024, 6, 15)
        followups = pd.DataFrame({
            'patient_id': ['P001', 'P001', 'P002', 'P003'],
            'followup_date': ['2024-06-01', '2024-06-10', '2024-06-10', '2024-06-10'],
            'followup_result': ['依从', '失访', '依从', '死亡'],
            'followup_method': ['电话', '短信', '门诊', '电话']
        })

        result = build_followup_features(followups, today)

        # 检查列存在
        expected_cols = [
            'no_show_count', 'death_count', 'total_followup_count',
            'followup_response_rate', 'days_since_last_followup',
            'first_followup_days_ago', 'phone_ratio', 'outpatient_ratio', 'sms_ratio'
        ]
        for col in expected_cols:
            assert col in result.columns

        # 检查 P001 特征
        assert result.loc['P001', 'no_show_count'] == 1
        assert result.loc['P001', 'total_followup_count'] == 2
        assert result.loc['P001', 'followup_response_rate'] == 0.5

        # P003 是死亡患者
        assert result.loc['P003', 'death_count'] == 1

    def test_build_followup_features_empty(self):
        """空 DataFrame 返回正确结构"""
        followups = pd.DataFrame(columns=[
            'patient_id', 'followup_date', 'followup_result', 'followup_method'
        ])

        result = build_followup_features(followups)

        # 应该返回空 DataFrame 但有正确的列结构
        expected_cols = [
            'no_show_count', 'death_count', 'total_followup_count',
            'followup_response_rate', 'days_since_last_followup',
            'first_followup_days_ago', 'phone_ratio', 'outpatient_ratio', 'sms_ratio'
        ]
        for col in expected_cols:
            assert col in result.columns
        assert len(result) == 0


class TestGetFeatureNames:
    """测试 get_feature_names 函数"""

    def test_get_feature_names(self):
        """验证特征名称列表"""
        result = get_feature_names()

        expected = [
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

        assert result == expected
        assert len(result) == 9


if __name__ == '__main__':
    pytest.main([__file__, '-v'])