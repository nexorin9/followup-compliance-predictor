"""
SHAP 可解释性分析模块
使用 SHAP 对 LightGBM 模型进行可解释性分析
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import os
from typing import Tuple, Optional, List, Dict, Any

# 配置中文字体（如果可用）
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except Exception:
    pass  # 忽略字体配置失败


def compute_shap_values(
    model,
    X: pd.DataFrame,
    sample_size: Optional[int] = None
) -> Tuple[shap.Explanation, pd.DataFrame]:
    """
    计算 SHAP 值

    Args:
        model: 训练好的 LightGBM 模型
        X: 特征矩阵 DataFrame
        sample_size: 采样大小，用于加速计算（若为 None 则使用全部数据）

    Returns:
        Tuple[shap.Explanation, pd.DataFrame]:
            (shap_values: SHAP 解释对象, X_sample: 采样后的特征矩阵)
    """
    # 如果数据量太大，进行采样以加速计算
    if sample_size is not None and len(X) > sample_size:
        indices = np.random.choice(len(X), sample_size, replace=False)
        X_sample = X.iloc[indices].copy()
    else:
        X_sample = X.copy()

    # 使用 LightGBM 原生 explainer（TreeExplainer）
    explainer = shap.TreeExplainer(model)

    # 计算 SHAP 值
    shap_values = explainer.shap_values(X_sample)

    # shap_values 可能是 list（对于二分类，返回 [class_0, class_1]）
    # 我们关注正类（失访=1）的 SHAP 值
    if isinstance(shap_values, list):
        shap_values_class1 = shap_values[1]  # 正类的 SHAP 值
    else:
        shap_values_class1 = shap_values

    # 构建 SHAP Explanation 对象
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = base_value[1] if len(base_value) > 1 else base_value[0]

    explanation = shap.Explanation(
        values=shap_values_class1,
        base_values=np.full(len(X_sample), base_value),
        data=X_sample.values,
        feature_names=list(X_sample.columns)
    )

    return explanation, X_sample


def plot_shap_summary(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    feature_names: List[str],
    output_path: str,
    plot_type: str = 'bar',
    max_display: int = 20
) -> str:
    """
    生成 SHAP summary plot

    Args:
        shap_values: SHAP 解释对象
        X: 特征矩阵
        feature_names: 特征名称列表
        output_path: 输出路径
        plot_type: 图表类型 ('bar', 'dot', 'violin', 'beeswarm')
        max_display: 最大显示特征数

    Returns:
        str: 保存的文件路径
    """
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    plt.figure(figsize=(12, 8))

    # 根据 plot_type 选择合适的绘图方式
    if plot_type == 'bar':
        shap.plots.bar(shap_values, show=False, max_display=max_display)
    elif plot_type == 'dot':
        shap.plots.dot(shap_values, show=False, max_display=max_display)
    elif plot_type == 'violin':
        shap.plots.violin(shap_values, show=False, max_display=max_display)
    else:  # beeswarm (default)
        shap.plots.beeswarm(shap_values, show=False, max_display=max_display)

    plt.title('SHAP 特征重要性 Summary Plot', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


def plot_shap_feature_dependence(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    feature_name: str,
    output_path: str,
    interaction_index: Optional[str] = None
) -> str:
    """
    生成单个特征的 SHAP dependence plot

    Args:
        shap_values: SHAP 解释对象
        X: 特征矩阵
        feature_name: 特征名称
        output_path: 输出路径
        interaction_index: 交互特征名称（可选，已废弃）

    Returns:
        str: 保存的文件路径
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    plt.figure(figsize=(10, 6))
    # 直接绘制散点图，不使用 interaction_index（shap 0.49 不支持此参数）
    feat_idx = list(shap_values.feature_names).index(feature_name)
    plt.scatter(X[feature_name].values, shap_values.values[:, feat_idx], alpha=0.5, s=10)
    plt.xlabel(feature_name)
    plt.ylabel(f'SHAP value for {feature_name}')
    plt.title(f'SHAP Dependence: {feature_name}', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


def generate_shap_report(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    feature_names: List[str],
    output_dir: str
) -> Dict[str, Any]:
    """
    生成完整 SHAP 报告

    Args:
        shap_values: SHAP 解释对象
        X: 特征矩阵
        feature_names: 特征名称列表
        output_dir: 输出目录

    Returns:
        Dict[str, Any]: 报告数据字典
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. 计算平均 SHAP 重要性（按绝对值）
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': mean_abs_shap
    }).sort_values('mean_abs_shap', ascending=False)

    # 保存特征重要性 CSV
    importance_csv_path = os.path.join(output_dir, 'shap_feature_importance.csv')
    importance_df.to_csv(importance_csv_path, index=False, encoding='utf-8-sig')

    # 2. 生成 bar chart（条形图）
    bar_svg_path = os.path.join(output_dir, 'shap_summary_bar.svg')
    plot_shap_summary(shap_values, X, feature_names, bar_svg_path, plot_type='bar', max_display=20)

    # 3. 生成 beeswarm chart（蜂群图，显示方向性）
    beeswarm_svg_path = os.path.join(output_dir, 'shap_summary_beeswarm.svg')
    plot_shap_summary(shap_values, X, feature_names, beeswarm_svg_path, plot_type='beeswarm', max_display=20)

    # 4. 生成 top 5 特征的 dependence plots
    top_features = importance_df.head(5)['feature'].tolist()
    dependence_paths = {}
    for feat in top_features:
        if feat in X.columns:
            dep_path = os.path.join(output_dir, f'shap_dependence_{feat}.svg')
            plot_shap_feature_dependence(shap_values, X, feat, dep_path)
            dependence_paths[feat] = dep_path

    # 5. 生成 HTML 报告
    html_path = os.path.join(output_dir, 'shap_report.html')
    _generate_shap_html_report(
        importance_df=importance_df,
        bar_svg_path=bar_svg_path,
        beeswarm_svg_path=beeswarm_svg_path,
        dependence_paths=dependence_paths,
        output_path=html_path
    )

    # 6. 构建报告数据
    report_data = {
        'feature_importance': importance_df.to_dict('records'),
        'top_5_features': top_features,
        'mean_abs_shap': float(mean_abs_shap.mean()),
        'paths': {
            'importance_csv': importance_csv_path,
            'bar_chart': bar_svg_path,
            'beeswarm_chart': beeswarm_svg_path,
            'html_report': html_path,
            'dependence_plots': dependence_paths
        }
    }

    return report_data


def _generate_shap_html_report(
    importance_df: pd.DataFrame,
    bar_svg_path: str,
    beeswarm_svg_path: str,
    dependence_paths: Dict[str, str],
    output_path: str
) -> None:
    """
    生成 SHAP HTML 报告

    Args:
        importance_df: 特征重要性 DataFrame
        bar_svg_path: 条形图路径
        beeswarm_svg_path: 蜂群图路径
        dependence_paths: 依赖图路径字典
        output_path: HTML 输出路径
    """
    # 读取 SVG 文件内容
    def read_svg(path):
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return f.read()
        return ""

    bar_svg = read_svg(bar_svg_path)
    beeswarm_svg = read_svg(beeswarm_svg_path)
    dependence_svgs = {k: read_svg(v) for k, v in dependence_paths.items()}

    # 构建 HTML
    importance_rows = ""
    for _, row in importance_df.head(20).iterrows():
        importance_rows += f"""
        <tr>
            <td>{row['feature']}</td>
            <td>{row['mean_abs_shap']:.4f}</td>
        </tr>
        """

    dependence_section = ""
    for feat, svg in dependence_svgs.items():
        dependence_section += f"""
        <div class="dependence-plot">
            <h3>特征: {feat}</h3>
            <div class="svg-container">{svg}</div>
        </div>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SHAP 可解释性分析报告</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            margin: 0 0 10px 0;
        }}
        .section {{
            background: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .section h2 {{
            margin-top: 0;
            color: #333;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #f8f9fa;
            font-weight: 600;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .svg-container {{
            text-align: center;
            margin: 20px 0;
        }}
        .svg-container svg {{
            max-width: 100%;
            height: auto;
        }}
        .dependence-plot {{
            margin-bottom: 30px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 8px;
        }}
        .dependence-plot h3 {{
            margin-top: 0;
            color: #667eea;
        }}
        .chart-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }}
        @media (max-width: 768px) {{
            .chart-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        .legend {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 5px;
            margin-bottom: 20px;
        }}
        .legend h4 {{
            margin: 0 0 10px 0;
        }}
        .legend ul {{
            margin: 0;
            padding-left: 20px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>SHAP 可解释性分析报告</h1>
        <p>失访风险预测模型 - 特征贡献度分析</p>
    </div>

    <div class="section">
        <h2>📊 特征重要性排名</h2>
        <div class="legend">
            <h4>指标说明</h4>
            <ul>
                <li><strong>mean_abs_shap</strong>: 该特征对模型预测的平均绝对贡献度（SHAP 影响力）</li>
                <li>数值越大表示该特征对失访预测的影响越显著</li>
            </ul>
        </div>
        <table>
            <thead>
                <tr>
                    <th>特征名称</th>
                    <th>平均绝对 SHAP 值</th>
                </tr>
            </thead>
            <tbody>
                {importance_rows}
            </tbody>
        </table>
    </div>

    <div class="section">
        <h2>📈 SHAP Summary 图表</h2>
        <div class="chart-grid">
            <div>
                <h3>条形图（Bar Chart）</h3>
                <p style="color: #666; font-size: 14px;">显示各特征的平均绝对贡献度</p>
                <div class="svg-container">{bar_svg}</div>
            </div>
            <div>
                <h3>蜂群图（Beeswarm Chart）</h3>
                <p style="color: #666; font-size: 14px;">显示各特征的影响方向（正向/负向）</p>
                <div class="svg-container">{beeswarm_svg}</div>
            </div>
        </div>
    </div>

    <div class="section">
        <h2>🎯 Top 5 特征依赖图</h2>
        <p style="color: #666; margin-bottom: 20px;">展示各高影响力特征与 SHAP 值的关系</p>
        {dependence_section}
    </div>

    <div style="text-align: center; color: #999; padding: 20px;">
        <p>由 followup-compliance-predictor 自动生成 | SHAP v0.40+</p>
    </div>
</body>
</html>
"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)


def get_top_risk_factors(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    patient_id: str,
    feature_names: List[str],
    top_n: int = 5
) -> List[Dict[str, Any]]:
    """
    获取指定患者的主要风险因子

    Args:
        shap_values: SHAP 解释对象
        X: 特征矩阵
        patient_id: 患者 ID
        feature_names: 特征名称列表
        top_n: 返回前 N 个风险因子

    Returns:
        List[Dict[str, Any]]: 风险因子列表
    """
    # 找到患者在 X 中的索引
    if 'patient_id' in X.columns:
        patient_idx = X[X['patient_id'] == patient_id].index[0]
        patient_local_idx = list(X.index).index(patient_idx)
    else:
        # 假设 patient_id 是 X 的索引
        patient_local_idx = list(X.index).index(patient_id)

    # 获取该患者的 SHAP 值
    patient_shap = shap_values.values[patient_local_idx]

    # 构建特征贡献度列表
    contributions = []
    for feat, shap_val in zip(feature_names, patient_shap):
        contributions.append({
            'feature': feat,
            'shap_value': float(shap_val),
            'feature_value': float(X.iloc[patient_local_idx][feat]) if feat in X.columns else None,
            'abs_contribution': abs(shap_val)
        })

    # 按绝对贡献度排序
    contributions.sort(key=lambda x: x['abs_contribution'], reverse=True)

    return contributions[:top_n]


def save_shap_for_patients(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    feature_names: List[str],
    output_dir: str,
    top_n_per_patient: int = 5
) -> str:
    """
    为每个患者保存其 SHAP 贡献因子

    Args:
        shap_values: SHAP 解释对象
        X: 特征矩阵
        feature_names: 特征名称列表
        output_dir: 输出目录
        top_n_per_patient: 每个患者保存前 N 个贡献因子

    Returns:
        str: 输出文件路径
    """
    os.makedirs(output_dir, exist_ok=True)

    results = []
    for i in range(len(X)):
        patient_id = X.index[i] if X.index.name == 'patient_id' else f"P{i:04d}"

        # 获取该患者的 SHAP 值
        patient_shap = shap_values.values[i]

        # 构建特征贡献度列表
        contributions = []
        for feat, shap_val in zip(feature_names, patient_shap):
            contributions.append({
                'feature': feat,
                'shap_value': float(shap_val),
                'feature_value': float(X.iloc[i][feat]) if feat in X.columns else None,
                'abs_contribution': abs(shap_val)
            })

        # 按绝对贡献度排序
        contributions.sort(key=lambda x: x['abs_contribution'], reverse=True)
        top_contributions = contributions[:top_n_per_patient]

        results.append({
            'patient_id': patient_id,
            'base_value': float(shap_values.base_values[i]),
            'top_factors': top_contributions
        })

    # 保存为 JSON
    import json
    output_path = os.path.join(output_dir, 'patient_shap_details.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return output_path