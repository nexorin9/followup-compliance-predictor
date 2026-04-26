"""
图表生成模块测试
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.reports.charts import (
    generate_risk_distribution_chart,
    generate_feature_importance_chart,
    generate_risk_by_dept_chart,
    generate_age_risk_chart,
    generate_all_charts
)


class TestRiskDistributionChart:
    """测试风险分布饼图生成"""

    def test_generate_risk_distribution_chart(self, tmp_path):
        """测试正常风险分布图生成"""
        output_path = str(tmp_path / "risk_distribution.svg")

        risk_counts = {'high': 100, 'medium': 200, 'low': 300}
        result = generate_risk_distribution_chart(risk_counts, output_path)

        assert result.endswith('.svg')
        assert os.path.exists(result)

    def test_empty_risk_counts(self, tmp_path):
        """测试空数据的风险分布图"""
        output_path = str(tmp_path / "risk_distribution_empty.svg")

        risk_counts = {}
        result = generate_risk_distribution_chart(risk_counts, output_path)

        assert result.endswith('.svg')
        assert os.path.exists(result)

    def test_single_risk_level(self, tmp_path):
        """测试只有单一风险层级的分布图"""
        output_path = str(tmp_path / "risk_distribution_single.svg")

        risk_counts = {'high': 100}
        result = generate_risk_distribution_chart(risk_counts, output_path)

        assert result.endswith('.svg')
        assert os.path.exists(result)


class TestFeatureImportanceChart:
    """测试特征重要性图表生成"""

    def test_generate_feature_importance_chart(self, tmp_path):
        """测试正常特征重要性图生成"""
        output_path = str(tmp_path / "feature_importance.svg")

        importance_df = pd.DataFrame({
            'feature': ['age', 'los', 'cost', 'procedure_count', 'icu_flag'],
            'importance': [0.25, 0.20, 0.18, 0.15, 0.12]
        })

        result = generate_feature_importance_chart(importance_df, output_path, top_n=5)

        assert result.endswith('.svg')
        assert os.path.exists(result)

    def test_empty_importance_df(self, tmp_path):
        """测试空特征重要性 DataFrame"""
        output_path = str(tmp_path / "feature_importance_empty.svg")

        importance_df = pd.DataFrame(columns=['feature', 'importance'])
        result = generate_feature_importance_chart(importance_df, output_path)

        assert result.endswith('.svg')
        assert os.path.exists(result)

    def test_more_features_than_top_n(self, tmp_path):
        """测试特征数量大于 top_n 的情况"""
        output_path = str(tmp_path / "feature_importance_top10.svg")

        features = [f'feature_{i}' for i in range(20)]
        importances = np.random.rand(20)
        importance_df = pd.DataFrame({
            'feature': features,
            'importance': importances
        })

        result = generate_feature_importance_chart(importance_df, output_path, top_n=10)

        assert result.endswith('.svg')
        assert os.path.exists(result)


class TestRiskByDeptChart:
    """测试科室风险分布图表生成"""

    def test_generate_risk_by_dept_chart(self, tmp_path):
        """测试正常科室风险分布图生成"""
        output_path = str(tmp_path / "risk_by_dept.svg")

        dept_risk_data = {
            '心内科': {'high': 25, 'medium': 30, 'low': 45},
            '神经内科': {'high': 20, 'medium': 25, 'low': 35},
            '呼吸内科': {'high': 18, 'medium': 22, 'low': 40},
            '消化内科': {'high': 15, 'medium': 20, 'low': 35},
        }

        result = generate_risk_by_dept_chart(dept_risk_data, output_path, top_n=4)

        assert result.endswith('.svg')
        assert os.path.exists(result)

    def test_empty_dept_data(self, tmp_path):
        """测试空科室数据"""
        output_path = str(tmp_path / "risk_by_dept_empty.svg")

        dept_risk_data = {}
        result = generate_risk_by_dept_chart(dept_risk_data, output_path)

        assert result.endswith('.svg')
        assert os.path.exists(result)


class TestAgeRiskChart:
    """测试年龄段风险分布图表生成"""

    def test_generate_age_risk_chart(self, tmp_path):
        """测试正常年龄段风险分布图生成"""
        output_path = str(tmp_path / "age_risk.svg")

        # 创建模拟患者数据
        np.random.seed(42)
        n = 100
        patients_df = pd.DataFrame({
            'patient_id': [f'P{i:04d}' for i in range(n)],
            'age': np.random.randint(18, 85, n),
            'risk_level': np.random.choice(['high', 'medium', 'low'], n, p=[0.2, 0.3, 0.5])
        })

        result = generate_age_risk_chart(
            patients_df,
            risk_level_col='risk_level',
            age_col='age',
            output_path=output_path
        )

        assert result.endswith('.svg')
        assert os.path.exists(result)

    def test_empty_patients_df(self, tmp_path):
        """测试空患者 DataFrame"""
        output_path = str(tmp_path / "age_risk_empty.svg")

        patients_df = pd.DataFrame(columns=['patient_id', 'age', 'risk_level'])
        result = generate_age_risk_chart(
            patients_df,
            risk_level_col='risk_level',
            age_col='age',
            output_path=output_path
        )

        assert result.endswith('.svg')
        assert os.path.exists(result)


class TestGenerateAllCharts:
    """测试批量图表生成"""

    def test_generate_all_charts(self, tmp_path):
        """测试生成所有图表"""
        output_dir = str(tmp_path)

        # 准备数据
        risk_summary = {
            'high_risk_count': 100,
            'medium_risk_count': 200,
            'low_risk_count': 300,
            'high_risk_by_dept': {
                '心内科': 25,
                '神经内科': 20,
                '呼吸内科': 18,
                '消化内科': 15,
            }
        }

        importance_df = pd.DataFrame({
            'feature': ['age', 'los', 'cost', 'procedure_count', 'icu_flag'],
            'importance': [0.25, 0.20, 0.18, 0.15, 0.12]
        })

        np.random.seed(42)
        n = 100
        patients_df = pd.DataFrame({
            'patient_id': [f'P{i:04d}' for i in range(n)],
            'age': np.random.randint(18, 85, n),
            'risk_level': np.random.choice(['high', 'medium', 'low'], n, p=[0.2, 0.3, 0.5])
        })

        chart_paths = generate_all_charts(
            output_dir=output_dir,
            risk_summary=risk_summary,
            importance_df=importance_df,
            patients_df=patients_df,
            risk_level_col='risk_level'
        )

        # 验证图表路径
        assert 'risk_distribution' in chart_paths
        assert 'feature_importance' in chart_paths

        # 验证文件存在
        for name, path in chart_paths.items():
            assert os.path.exists(path), f"Chart {name} not found at {path}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
