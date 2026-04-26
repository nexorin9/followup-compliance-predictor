"""
CLI 子命令实现
将训练、预测、报告生成拆分为独立模块
"""

import os
import sys
import json
from datetime import datetime
from typing import Dict, Any, Tuple, Optional

# 添加项目根目录到 path
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载配置文件

    Args:
        config_path: 配置文件路径 (JSON 格式)

    Returns:
        配置字典
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f'配置文件不存在: {config_path}')

    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    return config


def train_command(args) -> Tuple[Any, Dict[str, float]]:
    """
    训练子命令实现

    Args:
        args: 命令行参数解析结果

    Returns:
        (model, metrics) 元组
    """
    from src.data.loader import detect_and_load
    from src.features.engine import build_feature_matrix, get_feature_names_with_types
    from src.model.trainer import train_and_evaluate, save_model
    from src.model.evaluator import evaluate_classification, get_feature_importance, plot_feature_importance

    print('=' * 60)
    print('子命令: 训练模型')
    print('=' * 60)

    data_dir = args.data_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据
    patients_path = os.path.join(data_dir, 'sample_patients.csv')
    followups_path = os.path.join(data_dir, 'sample_followups.csv')

    if not os.path.exists(patients_path):
        raise FileNotFoundError(f'患者数据文件不存在: {patients_path}')

    if not os.path.exists(followups_path):
        raise FileNotFoundError(f'随访数据文件不存在: {followups_path}')

    print(f'加载患者数据: {patients_path}')
    patients_df = detect_and_load(patients_path)

    print(f'加载随访数据: {followups_path}')
    followups_df = detect_and_load(followups_path)

    # 参考日期
    if args.reference_date:
        reference_date = datetime.strptime(args.reference_date, '%Y-%m-%d')
    else:
        reference_date = datetime.now()

    print(f'参考日期: {reference_date.strftime("%Y-%m-%d")}')

    # 构建特征矩阵
    print('构建特征矩阵...')
    X, y = build_feature_matrix(patients_df, followups_df, reference_date)
    print(f'特征矩阵形状: {X.shape} (样本数 × 特征数)')
    print(f'正样本(失访)比例: {y.mean():.2%}')

    # 构建模型参数
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'n_estimators': args.n_estimators,
        'max_depth': args.max_depth,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'min_child_samples': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }

    print(f'模型参数: n_estimators={args.n_estimators}, max_depth={args.max_depth}')

    # 训练模型
    print('开始训练 LightGBM 模型...')
    model, result = train_and_evaluate(
        X, y,
        test_ratio=args.test_ratio,
        seed=42,
        params=params
    )

    metrics = result['metrics']
    X_test = result['X_test']
    y_test = result['y_test']

    # 输出评估指标
    print('')
    print('模型评估指标:')
    print(f'  AUC:      {metrics["auc"]:.4f}')
    print(f'  准确率:   {metrics["accuracy"]:.4f}')
    print(f'  精确率:   {metrics["precision"]:.4f}')
    print(f'  召回率:   {metrics["recall"]:.4f}')
    print(f'  F1:       {metrics["f1"]:.4f}')

    # 特征重要性
    print('')
    print('计算特征重要性...')
    feature_names = list(X.columns)
    importance_df = get_feature_importance(model, feature_names, importance_type='gain')

    # 保存特征重要性图
    importance_svg = os.path.join(output_dir, 'feature_importance.svg')
    plot_feature_importance(importance_df, importance_svg, top_n=20)
    print(f'特征重要性图已保存: {importance_svg}')

    # 保存模型
    model_path = args.model_path or os.path.join(output_dir, 'model.pkl')
    save_model(model, model_path)
    print(f'模型已保存: {model_path}')

    # 保存特征列表
    features_json_path = os.path.join(output_dir, 'model_features.json')
    with open(features_json_path, 'w', encoding='utf-8') as f:
        json.dump(feature_names, f, ensure_ascii=False, indent=2)
    print(f'特征列表已保存: {features_json_path}')

    print('')
    print('训练完成!')

    return model, metrics


def predict_command(args) -> Tuple[Any, Any]:
    """
    预测子命令实现

    Args:
        args: 命令行参数解析结果

    Returns:
        (report_df, summary) 元组
    """
    from src.data.loader import detect_and_load
    from src.features.engine import build_feature_matrix
    from src.model.trainer import load_model
    from src.model.risk_scorer import (
        predict_proba, stratify_risk, find_optimal_thresholds,
        build_risk_report, get_risk_summary,
        save_risk_report, save_high_risk_patients, save_risk_summary_json,
        save_high_risk_details_json, save_dept_risk_summary_json
    )
    from src.model.evaluator import plot_roc_curve, plot_precision_recall_curve

    print('=' * 60)
    print('子命令: 预测')
    print('=' * 60)

    data_dir = args.data_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # 加载模型
    model_path = args.model_path
    if model_path is None:
        model_path = os.path.join(output_dir, 'model.pkl')

    print(f'加载模型: {model_path}')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'模型文件不存在: {model_path}')

    model, feature_names = load_model(model_path)
    print(f'模型加载成功，特征数: {len(feature_names)}')

    # 加载数据
    patients_path = os.path.join(data_dir, 'sample_patients.csv')
    followups_path = os.path.join(data_dir, 'sample_followups.csv')

    if not os.path.exists(patients_path):
        raise FileNotFoundError(f'患者数据文件不存在: {patients_path}')

    if not os.path.exists(followups_path):
        raise FileNotFoundError(f'随访数据文件不存在: {followups_path}')

    print(f'加载患者数据: {patients_path}')
    patients_df = detect_and_load(patients_path)

    print(f'加载随访数据: {followups_path}')
    followups_df = detect_and_load(followups_path)

    # 参考日期
    if args.reference_date:
        reference_date = datetime.strptime(args.reference_date, '%Y-%m-%d')
    else:
        reference_date = datetime.now()

    # 构建特征矩阵
    print('构建特征矩阵...')
    X, y = build_feature_matrix(patients_df, followups_df, reference_date)

    # 预测概率
    print('计算失访风险概率...')
    proba = predict_proba(model, X)

    # 风险分层
    print('风险分层...')
    risk_df = stratify_risk(proba)
    summary = get_risk_summary(risk_df, patients_df)

    # 输出汇总
    print('')
    print('风险分层汇总:')
    print(f'  高风险: {summary["high_risk_count"]} 人 ({summary["high_risk_ratio"]:.1f}%)')
    print(f'  中风险: {summary["medium_risk_count"]} 人 ({summary["medium_risk_ratio"]:.1f}%)')
    print(f'  低风险: {summary["low_risk_count"]} 人 ({summary["low_risk_ratio"]:.1f}%)')

    # 生成风险报告
    report_df = build_risk_report(patients_df, risk_df, proba)

    # 保存报告
    risk_csv = save_risk_report(report_df, output_dir, 'risk_report.csv')
    print(f'风险报告: {risk_csv}')

    high_risk_csv, high_count = save_high_risk_patients(report_df, output_dir, limit=100)
    print(f'高风险患者清单: {high_risk_csv} ({high_count} 条)')

    summary_json = save_risk_summary_json(summary, output_dir)
    print(f'风险汇总JSON: {summary_json}')

    # 生成科室维度风险汇总
    print('生成科室维度风险汇总...')
    dept_summary_json = save_dept_risk_summary_json(patients_df, risk_df, output_dir)
    print(f'科室风险汇总JSON: {dept_summary_json}')

    # 生成评估图表（如果有真实标签）
    if y is not None and len(y) > 0:
        print('')
        print('生成评估图表...')
        try:
            roc_svg = plot_roc_curve(model, X, y, os.path.join(output_dir, 'roc_curve.svg'))
            pr_svg = plot_precision_recall_curve(model, X, y, os.path.join(output_dir, 'precision_recall_curve.svg'))
            print(f'ROC曲线: {roc_svg}')
            print(f'PR曲线: {pr_svg}')
        except Exception as e:
            print(f'图表生成跳过: {e}')

    # 生成 HTML 报告
    print('')
    print('生成 HTML 报告...')
    try:
        from src.reports.builder import generate_report_from_existing_outputs
        html_report_path = generate_report_from_existing_outputs(output_dir)
        print(f'HTML 报告: {html_report_path}')
    except Exception as e:
        print(f'HTML 报告生成失败: {e}')

    print('')
    print('预测完成!')

    return report_df, summary


def report_command(args) -> str:
    """
    报告生成子命令实现

    Args:
        args: 命令行参数解析结果

    Returns:
        报告文件路径
    """
    from src.data.loader import detect_and_load
    from src.features.engine import build_feature_matrix
    from src.model.trainer import load_model
    from src.model.risk_scorer import (
        predict_proba, stratify_risk,
        build_risk_report, get_risk_summary
    )
    from src.model.evaluator import get_feature_importance

    print('=' * 60)
    print('子命令: 生成报告')
    print('=' * 60)

    data_dir = args.data_dir
    output_dir = args.output_dir

    # 加载模型
    model_path = args.model_path
    if model_path is None:
        model_path = os.path.join(output_dir, 'model.pkl')

    print(f'加载模型: {model_path}')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'模型文件不存在: {model_path}')

    model, feature_names = load_model(model_path)

    # 加载数据
    patients_path = os.path.join(data_dir, 'sample_patients.csv')
    followups_path = os.path.join(data_dir, 'sample_followups.csv')

    print(f'加载患者数据: {patients_path}')
    patients_df = detect_and_load(patients_path)

    print(f'加载随访数据: {followups_path}')
    followups_df = detect_and_load(followups_path)

    # 参考日期
    if args.reference_date:
        reference_date = datetime.strptime(args.reference_date, '%Y-%m-%d')
    else:
        reference_date = datetime.now()

    # 构建特征矩阵
    print('构建特征矩阵...')
    X, y = build_feature_matrix(patients_df, followups_df, reference_date)

    # 预测与分层
    print('风险分层...')
    proba = predict_proba(model, X)
    risk_df = stratify_risk(proba)
    summary = get_risk_summary(risk_df, patients_df)

    # 生成报告数据
    print('生成报告...')
    report_df = build_risk_report(patients_df, risk_df, proba)
    feature_importance = get_feature_importance(model, list(X.columns), importance_type='gain')

    # 输出汇总
    print('')
    print('报告汇总:')
    print(f'  总患者数: {len(patients_df)}')
    print(f'  高风险: {summary["high_risk_count"]} 人 ({summary["high_risk_ratio"]:.1f}%)')
    print(f'  中风险: {summary["medium_risk_count"]} 人 ({summary["medium_risk_ratio"]:.1f}%)')
    print(f'  低风险: {summary["low_risk_count"]} 人 ({summary["low_risk_ratio"]:.1f}%)')

    # 输出前5个重要特征
    print('')
    print('Top 5 重要特征:')
    for i, row in feature_importance.head(5).iterrows():
        print(f'  {i+1}. {row["feature"]}: {row["importance"]:.4f}')

    # 生成 HTML 报告
    print('')
    print('生成 HTML 报告...')
    try:
        from src.reports.builder import generate_report_from_existing_outputs
        html_report_path = generate_report_from_existing_outputs(output_dir)
        print(f'HTML 报告: {html_report_path}')
    except Exception as e:
        print(f'HTML 报告生成失败: {e}')

    print('')
    print('报告生成完成!')

    return output_dir


def explain_command(args) -> Dict[str, Any]:
    """
    SHAP 可解释性分析子命令实现

    Args:
        args: 命令行参数解析结果

    Returns:
        SHAP 报告数据字典
    """
    from src.data.loader import detect_and_load
    from src.features.engine import build_feature_matrix
    from src.model.trainer import load_model
    from src.model.risk_scorer import (
        predict_proba, stratify_risk, build_risk_report,
        save_high_risk_details_json
    )
    from src.model.explainer import (
        compute_shap_values,
        generate_shap_report,
        save_shap_for_patients
    )
    import json

    print('=' * 60)
    print('子命令: SHAP 可解释性分析')
    print('=' * 60)

    data_dir = args.data_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # 加载模型
    model_path = args.model_path
    if model_path is None:
        model_path = os.path.join(output_dir, 'model.pkl')

    print(f'加载模型: {model_path}')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'模型文件不存在: {model_path}')

    model, feature_names = load_model(model_path)
    print(f'模型加载成功，特征数: {len(feature_names)}')

    # 加载数据
    patients_path = os.path.join(data_dir, 'sample_patients.csv')
    followups_path = os.path.join(data_dir, 'sample_followups.csv')

    if not os.path.exists(patients_path):
        raise FileNotFoundError(f'患者数据文件不存在: {patients_path}')

    if not os.path.exists(followups_path):
        raise FileNotFoundError(f'随访数据文件不存在: {followups_path}')

    print(f'加载患者数据: {patients_path}')
    patients_df = detect_and_load(patients_path)

    print(f'加载随访数据: {followups_path}')
    followups_df = detect_and_load(followups_path)

    # 参考日期
    if args.reference_date:
        reference_date = datetime.strptime(args.reference_date, '%Y-%m-%d')
    else:
        reference_date = datetime.now()

    # 构建特征矩阵
    print('构建特征矩阵...')
    X, y = build_feature_matrix(patients_df, followups_df, reference_date)
    print(f'特征矩阵形状: {X.shape}')

    # 计算 SHAP 值
    print('')
    print('计算 SHAP 值（使用 TreeExplainer）...')
    sample_size = getattr(args, 'shap_sample_size', 500) if hasattr(args, 'shap_sample_size') else 500
    shap_exp, X_sample = compute_shap_values(model, X, sample_size=sample_size)
    print(f'SHAP 分析样本数: {len(X_sample)}')

    # 生成 SHAP 报告
    print('')
    print('生成 SHAP 报告...')
    shap_output_dir = os.path.join(output_dir, 'shap')
    report_data = generate_shap_report(shap_exp, X_sample, feature_names, shap_output_dir)

    # 保存每个患者的 SHAP 详情
    print('')
    print('保存患者级别 SHAP 详情...')
    patient_shap_path = save_shap_for_patients(
        shap_exp, X_sample, feature_names,
        shap_output_dir, top_n_per_patient=5
    )
    print(f'患者 SHAP 详情: {patient_shap_path}')

    # 生成高风险患者详情 JSON（用于 CLI 风险因子解读）
    print('')
    print('生成高风险患者详情...')
    try:
        # 计算风险分层
        proba = predict_proba(model, X)
        risk_df = stratify_risk(proba)
        report_df = build_risk_report(patients_df, risk_df, proba)

        # 读取 patient_shap_details.json
        shap_details_path = os.path.join(shap_output_dir, 'patient_shap_details.json')
        if os.path.exists(shap_details_path):
            with open(shap_details_path, 'r', encoding='utf-8') as f:
                shap_details = json.load(f)

            # 生成 high_risk_details.json 到主 output 目录
            high_risk_details_path = save_high_risk_details_json(
                report_df, shap_details, output_dir,
                filename='high_risk_details.json', top_n_factors=5
            )
            print(f'高风险患者详情: {high_risk_details_path}')
        else:
            print('警告: patient_shap_details.json 不存在，跳过高风险详情生成')
    except Exception as e:
        print(f'生成高风险患者详情时出错: {e}')

    # 输出汇总
    print('')
    print('=' * 60)
    print('SHAP 分析完成!')
    print('=' * 60)
    print('')
    print('输出文件:')
    print(f'  SHAP 特征重要性: {report_data["paths"]["importance_csv"]}')
    print(f'  Bar Chart: {report_data["paths"]["bar_chart"]}')
    print(f'  Beeswarm Chart: {report_data["paths"]["beeswarm_chart"]}')
    print(f'  HTML 报告: {report_data["paths"]["html_report"]}')
    print(f'  患者 SHAP 详情: {patient_shap_path}')
    print(f'  高风险患者详情: {os.path.join(output_dir, "high_risk_details.json")}')
    print('')
    print('Top 5 重要特征:')
    for i, feat in enumerate(report_data['top_5_features'], 1):
        print(f'  {i}. {feat}')

    return report_data