"""
Python CLI 主入口
串联数据加载→特征工程→模型预测→报告生成的完整流程

支持模式:
  --generate-data   生成模拟数据
  --train           单独训练模型
  --predict         单独进行预测
  --report          仅生成报告（基于已有模型和预测结果）
  --full            完整流程（生成数据→训练→预测→报告）

运行方式:
  python -m src.cli.main --full --data-dir ./data --output-dir ./output
  python -m src.cli.main --train --data-dir ./data --output-dir ./output
  python -m src.cli.main --predict --data-dir ./data --model-path ./output/model.pkl --output-dir ./output
  python -m src.cli.main --report --data-dir ./data --model-path ./output/model.pkl --output-dir ./output
"""

import argparse
import sys
import os
from datetime import datetime

# 添加项目根目录到 path（支持 python -m src.cli.main 调用）
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='出院随访依从性预测系统 CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # 完整流程（生成数据→训练→预测→报告）
  python -m src.cli.main --full --data-dir ./data --output-dir ./output

  # 仅生成模拟数据
  python -m src.cli.main --generate-data --output-dir ./data

  # 仅训练模型
  python -m src.cli.main --train --data-dir ./data --output-dir ./output

  # 仅预测
  python -m src.cli.main --predict --data-dir ./data --model-path ./output/model.pkl --output-dir ./output

  # 仅生成报告（基于已有模型）
  python -m src.cli.main --report --data-dir ./data --model-path ./output/model.pkl --output-dir ./output

  # 带详细日志的完整流程
  python -m src.cli.main --full --data-dir ./data --output-dir ./output --verbose

  # SHAP 可解释性分析
  python -m src.cli.main --explain --model-path ./output/model.pkl --data-dir ./data --output-dir ./output
        '''
    )

    # 模式选择（互斥）
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        '--generate-data',
        action='store_true',
        help='生成模拟随访数据'
    )
    mode_group.add_argument(
        '--train',
        action='store_true',
        help='训练 LightGBM 模型'
    )
    mode_group.add_argument(
        '--predict',
        action='store_true',
        help='使用已有模型进行预测'
    )
    mode_group.add_argument(
        '--full',
        action='store_true',
        help='完整流程：生成数据→训练→预测→报告'
    )
    mode_group.add_argument(
        '--report',
        action='store_true',
        help='仅生成报告（基于已有模型和预测结果）'
    )
    mode_group.add_argument(
        '--explain',
        action='store_true',
        help='SHAP 可解释性分析'
    )

    # 数据与输出路径
    parser.add_argument(
        '--data-dir',
        type=str,
        default='./data',
        help='数据目录路径 (默认: ./data)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./output',
        help='输出目录路径 (默认: ./output)'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help='模型文件路径 (默认: <output-dir>/model.pkl)'
    )
    parser.add_argument(
        '--reference-date',
        type=str,
        default=None,
        help='参考日期，格式 YYYY-MM-DD (默认: 今天)'
    )

    # 数据生成参数
    parser.add_argument(
        '--n-patients',
        type=int,
        default=1000,
        help='生成患者数量 (默认: 1000)'
    )
    parser.add_argument(
        '--no-show-rate',
        type=float,
        default=0.3,
        help='失访率 0-1 (默认: 0.3)'
    )

    # 训练参数
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.2,
        help='测试集比例 (默认: 0.2)'
    )
    parser.add_argument(
        '--n-estimators',
        type=int,
        default=200,
        help='LightGBM 树数量 (默认: 200)'
    )
    parser.add_argument(
        '--max-depth',
        type=int,
        default=5,
        help='LightGBM 最大深度 (默认: 5)'
    )

    # 日志
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='输出详细日志'
    )

    return parser.parse_args()


def log(msg: str, verbose_only: bool = False):
    """打印日志（仅在 verbose 模式下输出）"""
    if not verbose_only:
        print(msg)


def run_generate_data(args):
    """执行数据生成"""
    from src.data.synthetic_data import generate_and_save

    log('=' * 60)
    log('模式: 生成模拟数据')
    log('=' * 60)

    output_dir = args.data_dir
    os.makedirs(output_dir, exist_ok=True)

    log(f'输出目录: {output_dir}')
    log(f'患者数量: {args.n_patients}')
    log(f'失访率: {args.no_show_rate:.1%}')

    patients_df, followups_df = generate_and_save(
        output_dir=output_dir,
        n_patients=args.n_patients,
        no_show_rate=args.no_show_rate
    )

    log(f'患者数据: {len(patients_df)} 条')
    log(f'随访数据: {len(followups_df)} 条')
    log('数据生成完成!')

    return patients_df, followups_df


def run_train(args):
    """执行模型训练（委托给 commands.py）"""
    from src.cli.commands import train_command
    return train_command(args)


def run_predict(args):
    """执行预测（委托给 commands.py）"""
    from src.cli.commands import predict_command
    return predict_command(args)


def run_report(args):
    """执行报告生成（委托给 commands.py）"""
    from src.cli.commands import report_command
    return report_command(args)


def run_explain(args):
    """执行 SHAP 可解释性分析（委托给 commands.py）"""
    from src.cli.commands import explain_command
    return explain_command(args)


def run_full(args):
    """执行完整流程"""
    from src.data.synthetic_data import generate_and_save
    from src.data.loader import detect_and_load
    from src.features.engine import build_feature_matrix, get_feature_names_with_types
    from src.model.trainer import train_and_evaluate, save_model, load_model
    from src.model.evaluator import (
        evaluate_classification, get_feature_importance,
        plot_feature_importance, plot_roc_curve, plot_precision_recall_curve
    )
    from src.model.risk_scorer import (
        predict_proba, stratify_risk, find_optimal_thresholds,
        build_risk_report, get_risk_summary,
        save_risk_report, save_high_risk_patients, save_risk_summary_json,
        save_dept_risk_summary_json
    )

    log('=' * 60)
    log('模式: 完整流程 (生成数据→训练→预测→报告)')
    log('=' * 60)

    data_dir = args.data_dir
    output_dir = args.output_dir
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: 生成数据
    log('')
    log('>>> Step 1: 生成模拟数据')
    log('-' * 40)
    patients_df, followups_df = generate_and_save(
        output_dir=data_dir,
        n_patients=args.n_patients,
        no_show_rate=args.no_show_rate
    )
    log(f'患者数据: {len(patients_df)} 条')
    log(f'随访数据: {len(followups_df)} 条')

    # Step 2: 构建特征
    log('')
    log('>>> Step 2: 构建特征矩阵')
    log('-' * 40)

    if args.reference_date:
        reference_date = datetime.strptime(args.reference_date, '%Y-%m-%d')
    else:
        reference_date = datetime.now()

    X, y = build_feature_matrix(patients_df, followups_df, reference_date)
    log(f'特征矩阵: {X.shape[0]} 样本 × {X.shape[1]} 特征')
    log(f'失访标签比例: {y.mean():.2%}')

    # Step 3: 训练模型
    log('')
    log('>>> Step 3: 训练 LightGBM 模型')
    log('-' * 40)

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

    model, result = train_and_evaluate(X, y, test_ratio=args.test_ratio, seed=42, params=params)
    metrics = result['metrics']
    X_test = result['X_test']
    y_test = result['y_test']

    log(f'AUC: {metrics["auc"]:.4f}  |  F1: {metrics["f1"]:.4f}  |  召回: {metrics["recall"]:.4f}')

    # 保存模型
    model_path = args.model_path or os.path.join(output_dir, 'model.pkl')
    save_model(model, model_path)
    log(f'模型已保存: {model_path}')

    # 特征重要性
    feature_names = list(X.columns)
    importance_df = get_feature_importance(model, feature_names, importance_type='gain')
    importance_svg = os.path.join(output_dir, 'feature_importance.svg')
    plot_feature_importance(importance_df, importance_svg, top_n=20)
    log(f'特征重要性图: {importance_svg}')

    # 评估图表
    roc_svg = plot_roc_curve(model, X_test, y_test, os.path.join(output_dir, 'roc_curve.svg'))
    pr_svg = plot_precision_recall_curve(model, X_test, y_test, os.path.join(output_dir, 'precision_recall_curve.svg'))
    log(f'ROC曲线: {roc_svg}')
    log(f'PR曲线: {pr_svg}')

    # Step 4: 预测与风险分层
    log('')
    log('>>> Step 4: 失访风险预测与分层')
    log('-' * 40)

    proba = predict_proba(model, X)
    risk_df = stratify_risk(proba)
    summary = get_risk_summary(risk_df, patients_df)

    log(f'高风险: {summary["high_risk_count"]} 人 ({summary["high_risk_ratio"]:.1f}%)')
    log(f'中风险: {summary["medium_risk_count"]} 人 ({summary["medium_risk_ratio"]:.1f}%)')
    log(f'低风险: {summary["low_risk_count"]} 人 ({summary["low_risk_ratio"]:.1f}%)')

    # 生成并保存报告
    report_df = build_risk_report(patients_df, risk_df, proba)

    risk_csv = save_risk_report(report_df, output_dir, 'risk_report.csv')
    high_risk_csv, high_count = save_high_risk_patients(report_df, output_dir, limit=100)
    summary_json = save_risk_summary_json(summary, output_dir)
    dept_summary_json = save_dept_risk_summary_json(patients_df, risk_df, output_dir)

    log(f'风险报告: {risk_csv}')
    log(f'高风险清单: {high_risk_csv} ({high_count} 条)')
    log(f'汇总JSON: {summary_json}')
    log(f'科室风险汇总JSON: {dept_summary_json}')

    # 生成 HTML 报告
    log('')
    log('生成 HTML 报告...')
    try:
        from src.reports.builder import generate_report_from_existing_outputs
        html_report_path = generate_report_from_existing_outputs(output_dir)
        log(f'HTML 报告: {html_report_path}')
    except Exception as e:
        log(f'HTML 报告生成失败: {e}')

    # 保存模型特征列表
    import json
    features_json_path = os.path.join(output_dir, 'model_features.json')
    with open(features_json_path, 'w', encoding='utf-8') as f:
        json.dump(feature_names, f, ensure_ascii=False, indent=2)

    log('')
    log('=' * 60)
    log('完整流程执行完毕!')
    log(f'输出目录: {os.path.abspath(output_dir)}')
    log('=' * 60)

    return model, report_df, summary


def main():
    """CLI 主入口"""
    args = parse_args()

    if args.verbose:
        print(f'Python: {sys.version}')
        print(f'工作目录: {os.getcwd()}')
        print(f'项目根目录: {_ROOT_DIR}')
        print('')

    try:
        if args.generate_data:
            run_generate_data(args)
        elif args.train:
            run_train(args)
        elif args.predict:
            run_predict(args)
        elif args.report:
            run_report(args)
        elif args.full:
            run_full(args)
        elif args.explain:
            run_explain(args)
    except FileNotFoundError as e:
        log(f'错误: 数据文件不存在 - {e}')
        log('请先运行 --generate-data 生成数据，或检查 --data-dir 路径是否正确')
        sys.exit(1)
    except Exception as e:
        import traceback
        log(f'错误: {e}')
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
