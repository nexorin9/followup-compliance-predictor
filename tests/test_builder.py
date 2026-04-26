"""
报告构建模块测试
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.reports.builder import (
    build_summary_stats,
    build_patient_list,
    build_report_data,
    generate_report_from_existing_outputs
)


class TestBuildSummaryStats:
    """测试报告汇总统计生成"""

    def test_build_summary_stats(self):
        """测试正常汇总统计生成"""
        patients_df = pd.DataFrame({
            'patient_id': [f'P{i:04d}' for i in range(100)],
            'age': np.random.randint(18, 85, 100),
            'discharge_dept': np.random.choice(['心内科', '神经内科', '呼吸内科'], 100)
        })

        risk_df = pd.DataFrame({
            'proba': np.random.rand(100) * 0.5 + 0.2,
            'risk_level': np.random.choice(['high', 'medium', 'low'], 100, p=[0.2, 0.3, 0.5])
        })

        summary = build_summary_stats(patients_df, risk_df)

        assert 'total' in summary
        assert 'high_risk_count' in summary
        assert 'medium_risk_count' in summary
        assert 'low_risk_count' in summary
        assert 'high_risk_ratio' in summary
        assert summary['total'] == 100
        assert 'generated_at' in summary


class TestBuildPatientList:
    """测试高风险患者清单生成"""

    def test_build_patient_list_basic(self):
        """测试基本患者清单生成"""
        report_df = pd.DataFrame({
            'patient_id': [f'P{i:04d}' for i in range(10)],
            'age': [45, 55, 65, 75, 35, 50, 60, 70, 40, 48],
            'gender': ['M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', 'F'],
            'discharge_dept': ['心内科'] * 10,
            'los': [5, 7, 10, 3, 6, 8, 12, 4, 9, 5],
            'total_cost': [15000, 20000, 30000, 8000, 18000, 25000, 35000, 12000, 22000, 16000],
            'risk_score': [0.85, 0.72, 0.68, 0.55, 0.45, 0.82, 0.76, 0.61, 0.52, 0.78],
            'risk_level': ['high', 'medium', 'medium', 'low', 'low', 'high', 'high', 'medium', 'low', 'high']
        })

        patient_list = build_patient_list(report_df, limit=5)

        # 应该只返回高风险患者（共4个high风险）
        assert len(patient_list) == 4
        for p in patient_list:
            assert p['risk_level'] == 'high'

        # 验证字段完整性
        for p in patient_list:
            assert 'patient_id' in p
            assert 'age' in p
            assert 'gender' in p
            assert 'discharge_dept' in p
            assert 'los' in p
            assert 'total_cost' in p
            assert 'risk_score' in p
            assert 'risk_level' in p

    def test_build_patient_list_empty(self):
        """测试空数据"""
        report_df = pd.DataFrame(columns=[
            'patient_id', 'age', 'gender', 'discharge_dept',
            'los', 'total_cost', 'risk_score', 'risk_level'
        ])

        patient_list = build_patient_list(report_df, limit=100)
        assert len(patient_list) == 0

    def test_build_patient_list_no_high_risk(self):
        """测试没有高风险患者的情况"""
        report_df = pd.DataFrame({
            'patient_id': [f'P{i:04d}' for i in range(5)],
            'age': [45, 55, 65, 75, 35],
            'gender': ['M', 'F', 'M', 'F', 'M'],
            'discharge_dept': ['心内科'] * 5,
            'los': [5, 7, 10, 3, 6],
            'total_cost': [15000, 20000, 30000, 8000, 18000],
            'risk_score': [0.25, 0.32, 0.18, 0.15, 0.28],
            'risk_level': ['medium', 'medium', 'low', 'low', 'medium']
        })

        patient_list = build_patient_list(report_df, limit=100)
        assert len(patient_list) == 0


class TestBuildReportData:
    """测试报告数据整合"""

    def test_build_report_data_basic(self, tmp_path):
        """测试基本报告数据整合"""
        patients_df = pd.DataFrame({
            'patient_id': [f'P{i:04d}' for i in range(20)],
            'age': np.random.randint(18, 85, 20),
            'gender': np.random.choice(['M', 'F'], 20),
            'discharge_dept': np.random.choice(['心内科', '神经内科'], 20),
            'los': np.random.randint(1, 30, 20),
            'total_cost': np.random.randint(5000, 50000, 20),
            'no_show': np.random.choice([0, 1], 20, p=[0.7, 0.3])
        })

        risk_df = pd.DataFrame({
            'proba': np.random.rand(20) * 0.6 + 0.2,
            'risk_level': np.random.choice(['high', 'medium', 'low'], 20, p=[0.2, 0.3, 0.5])
        })

        importance_df = pd.DataFrame({
            'feature': ['age', 'los', 'cost', 'procedure_count'],
            'importance': [0.25, 0.20, 0.18, 0.15]
        })

        output_dir = str(tmp_path)

        report_data = build_report_data(
            patients_df=patients_df,
            risk_df=risk_df,
            importance_df=importance_df,
            output_dir=output_dir
        )

        # 验证数据结构
        assert 'summary' in report_data
        assert 'high_risk_patients' in report_data
        assert 'feature_importance' in report_data
        assert 'charts' in report_data
        assert 'reference_date' in report_data

        # 验证汇总统计
        summary = report_data['summary']
        assert summary['total'] == 20
        assert 'high_risk_count' in summary
        assert 'medium_risk_count' in summary
        assert 'low_risk_count' in summary

        # 验证特征重要性
        feature_importance = report_data['feature_importance']
        assert len(feature_importance) == 4
        assert feature_importance[0]['rank'] == 1

        # 验证图表目录创建
        charts_dir = os.path.join(output_dir, 'charts')
        assert os.path.exists(charts_dir)


class TestGenerateReportFromExistingOutputs:
    """测试从已存在输出生成报告"""

    def test_generate_report_from_existing_outputs(self, tmp_path):
        """测试从已有文件生成报告"""
        import json

        output_dir = str(tmp_path)

        # 创建风险汇总文件
        summary = {
            'total': 100,
            'high_risk_count': 20,
            'medium_risk_count': 30,
            'low_risk_count': 50,
            'high_risk_ratio': 20.0,
            'medium_risk_ratio': 30.0,
            'low_risk_ratio': 50.0
        }

        with open(os.path.join(output_dir, 'risk_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        # 创建高风险患者文件
        high_risk_df = pd.DataFrame({
            'patient_id': [f'P{i:04d}' for i in range(10)],
            'age': np.random.randint(18, 85, 10),
            'gender': np.random.choice(['M', 'F'], 10),
            'discharge_dept': np.random.choice(['心内科', '神经内科'], 10),
            'los': np.random.randint(1, 30, 10),
            'total_cost': np.random.randint(5000, 50000, 10),
            'risk_score': np.random.rand(10) * 0.3 + 0.7,
            'risk_level': ['high'] * 10
        })
        high_risk_df.to_csv(os.path.join(output_dir, 'high_risk_patients.csv'), index=False, encoding='utf-8-sig')

        # 创建特征重要性文件
        importance_df = pd.DataFrame({
            'feature': ['age', 'los', 'cost'],
            'importance': [0.30, 0.25, 0.20]
        })
        importance_df.to_csv(os.path.join(output_dir, 'feature_importance.csv'), index=False, encoding='utf-8-sig')

        # 生成报告
        result_path = generate_report_from_existing_outputs(output_dir)

        # 验证报告生成
        assert os.path.exists(result_path)
        assert result_path.endswith('report.html')

        # 验证报告内容
        with open(result_path, 'r', encoding='utf-8') as f:
            content = f.read()
            assert '出院患者失访风险预测报告' in content
            assert '总患者数' in content


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
