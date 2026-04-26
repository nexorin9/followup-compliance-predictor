"""
HTML 报告生成器测试
"""

import os
import sys
import tempfile
import shutil

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.reports.html_generator import (
    render_report,
    build_report_data_from_files,
    generate_html_report
)


def test_render_report_basic():
    """测试基本报告渲染功能"""
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()

    try:
        # 创建模板文件
        template_path = os.path.join(temp_dir, 'test_template.html')
        with open(template_path, 'w', encoding='utf-8') as f:
            f.write("""
<!DOCTYPE html>
<html>
<head><title>测试报告</title></head>
<body>
    <h1>出院患者失访风险预测报告</h1>
    <p>生成时间：{{ report_date }}</p>
    <p>参考日期：{{ reference_date }}</p>

    <h2>汇总统计</h2>
    <p>总患者数：{{ summary.total }}</p>
    <p>高风险患者：{{ summary.high_risk_count }} ({{ summary.high_risk_ratio }}%)</p>
    <p>中风险患者：{{ summary.medium_risk_count }} ({{ summary.medium_risk_ratio }}%)</p>
    <p>低风险患者：{{ summary.low_risk_count }} ({{ summary.low_risk_ratio }}%)</p>

    <h2>高风险患者清单</h2>
    <table>
        <tr>
            <th>患者ID</th><th>年龄</th><th>风险评分</th>
        </tr>
        {% for patient in high_risk_patients[:5] %}
        <tr>
            <td>{{ patient.patient_id }}</td>
            <td>{{ patient.age }}</td>
            <td>{{ "%.4f"|format(patient.risk_score) }}</td>
        </tr>
        {% endfor %}
    </table>
</body>
</html>
""")

        # 准备报告数据
        report_data = {
            'report_date': '2026-04-18 10:00:00',
            'reference_date': '2026-04-18',
            'summary': {
                'total': 1000,
                'high_risk_count': 300,
                'medium_risk_count': 200,
                'low_risk_count': 500,
                'high_risk_ratio': 30.0,
                'medium_risk_ratio': 20.0,
                'low_risk_ratio': 50.0,
                'high_risk_by_dept': {
                    '神经内科': 30,
                    '心内科': 25,
                    '消化内科': 20
                }
            },
            'high_risk_patients': [
                {'patient_id': 'P001', 'age': 65, 'risk_score': 0.95},
                {'patient_id': 'P002', 'age': 72, 'risk_score': 0.92},
                {'patient_id': 'P003', 'age': 58, 'risk_score': 0.88},
            ]
        }

        # 输出文件路径
        output_path = os.path.join(temp_dir, 'report.html')

        # 执行渲染
        result_path = render_report(report_data, template_path, output_path)

        # 验证结果
        assert os.path.exists(result_path), "报告文件未生成"
        assert result_path == output_path, "返回路径不正确"

        # 验证内容
        with open(result_path, 'r', encoding='utf-8') as f:
            content = f.read()

        assert '出院患者失访风险预测报告' in content
        assert '2026-04-18 10:00:00' in content
        assert '1000' in content
        assert '300' in content
        assert 'P001' in content
        assert '0.9500' in content

        print("test_render_report_basic: PASSED")

    finally:
        # 清理临时目录
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_generate_html_report():
    """测试 generate_html_report 函数"""
    temp_dir = tempfile.mkdtemp()

    try:
        # 创建模板目录和模板文件
        template_dir = os.path.join(temp_dir, 'templates')
        os.makedirs(template_dir)

        template_path = os.path.join(template_dir, 'report_template.html')
        with open(template_path, 'w', encoding='utf-8') as f:
            f.write("""
<!DOCTYPE html>
<html>
<body>
    <h1>失访风险报告</h1>
    <p>总患者：{{ summary.total }}</p>
    <p>高风险：{{ summary.high_risk_count }}</p>
    {% if high_risk_patients %}
    <h2>高风险患者</h2>
    <ul>
    {% for patient in high_risk_patients %}
    <li>{{ patient.patient_id }} - 年龄{{ patient.age }} - 科室{{ patient.discharge_dept }}</li>
    {% endfor %}
    </ul>
    {% endif %}
</body>
</html>
""")

        # 准备数据
        risk_summary = {
            'total': 1000,
            'high_risk_count': 300,
            'medium_risk_count': 200,
            'low_risk_count': 500,
            'high_risk_ratio': 30.0,
            'medium_risk_ratio': 20.0,
            'low_risk_ratio': 50.0
        }

        high_risk_patients = [
            {'patient_id': 'P001', 'age': 65, 'gender': '男', 'discharge_dept': '神经内科',
             'los': 7, 'total_cost': 15000.0, 'risk_score': 0.95, 'risk_level': 'high'},
        ]

        feature_importance = [
            {'rank': 1, 'feature': 'no_show_count', 'importance': 150.5},
            {'rank': 2, 'feature': 'age_group_50_70', 'importance': 120.3},
        ]

        metrics = {
            'auc': 0.95,
            'accuracy': 0.88,
            'precision': 0.85,
            'recall': 0.82,
            'f1': 0.83,
            'specificity': 0.91
        }

        # 生成报告
        output_dir = os.path.join(temp_dir, 'output')
        os.makedirs(output_dir)

        result_path = generate_html_report(
            output_dir=output_dir,
            template_path=template_path,
            risk_summary=risk_summary,
            high_risk_patients=high_risk_patients,
            feature_importance=feature_importance,
            metrics=metrics,
            reference_date='2026-04-18'
        )

        # 验证
        assert os.path.exists(result_path), "报告未生成"
        assert result_path == os.path.join(output_dir, 'report.html')

        with open(result_path, 'r', encoding='utf-8') as f:
            content = f.read()

        assert '失访风险报告' in content
        assert '1000' in content
        assert '300' in content
        assert 'P001' in content

        print("test_generate_html_report: PASSED")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_render_report_with_optional_data():
    """测试带可选数据的报告渲染"""
    temp_dir = tempfile.mkdtemp()

    try:
        # 创建模板
        template_path = os.path.join(temp_dir, 'test_template.html')
        with open(template_path, 'w', encoding='utf-8') as f:
            f.write("""
<!DOCTYPE html>
<html>
<body>
    <h1>报告</h1>
    {% if metrics %}
    <p>AUC: {{ "%.4f"|format(metrics.auc) }}</p>
    {% endif %}
    {% if optimal_threshold %}
    <p>高风险阈值: {{ "%.2f"|format(optimal_threshold.high) }}</p>
    {% endif %}
    {% if summary.high_risk_by_dept %}
    <ul>
    {% for dept, count in summary.high_risk_by_dept.items() %}
    <li>{{ dept }}: {{ count }}</li>
    {% endfor %}
    </ul>
    {% endif %}
</body>
</html>
""")

        # 测试只有 summary 的情况
        report_data = {
            'summary': {
                'total': 500,
                'high_risk_count': 100,
                'medium_risk_count': 0,
                'low_risk_count': 400,
                'high_risk_ratio': 20.0,
                'medium_risk_ratio': 0.0,
                'low_risk_ratio': 80.0,
                'high_risk_by_dept': {
                    '神经内科': 15,
                    '心内科': 12
                }
            }
        }

        output_path = os.path.join(temp_dir, 'report.html')
        result_path = render_report(report_data, template_path, output_path)

        with open(result_path, 'r', encoding='utf-8') as f:
            content = f.read()

        assert 'AUC' not in content  # 未提供 metrics，不应渲染
        assert '神经内科: 15' in content

        # 测试提供 metrics 和 optimal_threshold
        report_data['metrics'] = {'auc': 0.9523}
        report_data['optimal_threshold'] = {'high': 0.70, 'medium': 0.40}

        result_path = render_report(report_data, template_path, output_path)

        with open(result_path, 'r', encoding='utf-8') as f:
            content = f.read()

        assert 'AUC: 0.9523' in content
        assert '高风险阈值: 0.70' in content

        print("test_render_report_with_optional_data: PASSED")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def run_all_tests():
    """运行所有测试"""
    test_render_report_basic()
    test_generate_html_report()
    test_render_report_with_optional_data()
    print("\n所有 HTML 报告生成器测试通过!")


if __name__ == '__main__':
    run_all_tests()
