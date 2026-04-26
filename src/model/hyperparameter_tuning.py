"""
LightGBM 超参数网格搜索与交叉验证模块
使用 5 折交叉验证评估不同超参数组合的性能
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score
import lightgbm as lgb
import json
import os


def get_param_grid() -> Dict[str, List[Any]]:
    """
    返回默认的超参数搜索网格

    Returns:
        Dict[str, List[Any]]: 超参数字典
    """
    return {
        'max_depth': [3, 5, 7],
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1]
    }


def compute_class_weight(y: np.ndarray) -> np.ndarray:
    """
    计算类别权重，处理失访样本不足问题

    Args:
        y: 标签数组

    Returns:
        np.ndarray: 类别权重数组
    """
    classes = np.unique(y)
    class_counts = np.bincount(y)
    n_samples = len(y)
    n_classes = len(classes)

    weights = np.zeros(n_classes)
    for i, c in enumerate(classes):
        weights[i] = n_samples / (n_classes * class_counts[c])

    return weights


def evaluate_fold(
    params: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series
) -> Dict[str, float]:
    """
    在单个折叠上评估模型

    Args:
        params: LightGBM 参数
        X_train: 训练特征
        y_train: 训练标签
        X_val: 验证特征
        y_val: 验证标签

    Returns:
        Dict[str, float]: 评估指标
    """
    # 创建模型
    model = lgb.LGBMClassifier(**params, random_state=42, verbose=-1, n_jobs=-1)

    # 计算类别权重
    unique_classes = np.unique(y_train)
    if len(unique_classes) > 1:
        class_weights = compute_class_weight(y_train.values)
        class_to_weight = {cls: w for cls, w in zip(unique_classes, class_weights)}
        sample_weights = np.array([class_to_weight[label] for label in y_train])
    else:
        sample_weights = None

    # 训练
    if sample_weights is not None:
        model.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        model.fit(X_train, y_train)

    # 预测
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]

    # 计算指标
    metrics = {
        'accuracy': accuracy_score(y_val, y_pred),
        'precision': precision_score(y_val, y_pred, zero_division=0),
        'recall': recall_score(y_val, y_pred, zero_division=0),
        'f1': f1_score(y_val, y_pred, zero_division=0),
        'auc': roc_auc_score(y_val, y_proba)
    }

    return metrics


def grid_search_cv(
    X: pd.DataFrame,
    y: pd.Series,
    param_grid: Optional[Dict[str, List[Any]]] = None,
    n_folds: int = 5,
    seed: int = 42,
    base_params: Optional[Dict[str, Any]] = None
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]:
    """
    网格搜索交叉验证

    Args:
        X: 特征矩阵
        y: 标签向量
        param_grid: 超参数网格，若为 None 则使用默认网格
        n_folds: 折数，默认 5
        seed: 随机种子，默认 42
        base_params: 基础参数，会与网格参数合并

    Returns:
        Tuple[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]:
            (最优参数, 所有结果列表, 结果 DataFrame)
    """
    if param_grid is None:
        param_grid = get_param_grid()

    # 基础参数
    if base_params is None:
        base_params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'min_child_samples': 20,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1
        }

    # 生成参数组合
    from itertools import product

    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    combinations = list(product(*values))

    print(f"共 {len(combinations)} 组参数组合，{n_folds} 折交叉验证...")

    # 存储所有结果
    all_results = []

    # 交叉验证器
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    best_score = -1
    best_params = None
    best_idx = -1

    for idx, combo in enumerate(combinations):
        # 构建当前参数
        current_params = base_params.copy()
        for k, v in zip(keys, combo):
            current_params[k] = v

        # 存储每折的结果
        fold_scores = {
            'accuracy': [],
            'precision': [],
            'recall': [],
            'f1': [],
            'auc': []
        }

        # 5 折交叉验证
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]
            X_val = X.iloc[val_idx]
            y_val = y.iloc[val_idx]

            metrics = evaluate_fold(current_params, X_train, y_train, X_val, y_val)

            for k, v in metrics.items():
                fold_scores[k].append(v)

        # 计算平均指标
        avg_metrics = {k: np.mean(v) for k, v in fold_scores.items()}
        std_metrics = {k: np.std(v) for k, v in fold_scores.items()}

        # 构建结果记录
        result = {
            'idx': idx,
            'params': {k: v for k, v in zip(keys, combo)},
            'auc_mean': avg_metrics['auc'],
            'auc_std': std_metrics['auc'],
            'f1_mean': avg_metrics['f1'],
            'f1_std': std_metrics['f1'],
            'accuracy_mean': avg_metrics['accuracy'],
            'precision_mean': avg_metrics['precision'],
            'recall_mean': avg_metrics['recall']
        }
        all_results.append(result)

        # 更新最优参数（基于 AUC）
        if avg_metrics['auc'] > best_score:
            best_score = avg_metrics['auc']
            best_params = current_params.copy()
            best_idx = idx

        # 打印进度
        print(f"  [{idx+1}/{len(combinations)}] "
              f"max_depth={current_params['max_depth']}, "
              f"n_estimators={current_params['n_estimators']}, "
              f"learning_rate={current_params['learning_rate']} "
              f"-> AUC={avg_metrics['auc']:.4f} (±{std_metrics['auc']:.4f})")

    # 转换为 DataFrame
    results_df = pd.DataFrame([{
        'max_depth': r['params']['max_depth'],
        'n_estimators': r['params']['n_estimators'],
        'learning_rate': r['params']['learning_rate'],
        'auc_mean': r['auc_mean'],
        'auc_std': r['auc_std'],
        'f1_mean': r['f1_mean'],
        'f1_std': r['f1_std']
    } for r in all_results])

    # 按 AUC 降序排列
    results_df = results_df.sort_values('auc_mean', ascending=False).reset_index(drop=True)

    print(f"\n最优参数: max_depth={best_params['max_depth']}, "
          f"n_estimators={best_params['n_estimators']}, "
          f"learning_rate={best_params['learning_rate']}")
    print(f"最优 AUC: {best_score:.4f}")

    return best_params, all_results, results_df


def save_best_params(params: Dict[str, Any], path: str) -> None:
    """
    将最优参数保存到 JSON 文件

    Args:
        params: 最优参数字典
        path: 保存路径
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(params, f, ensure_ascii=False, indent=2)

    print(f"最优参数已保存到: {path}")


def load_best_params(path: str) -> Dict[str, Any]:
    """
    从 JSON 文件加载最优参数

    Args:
        path: 文件路径

    Returns:
        Dict[str, Any]: 最优参数字典
    """
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def tune_and_save(
    X: pd.DataFrame,
    y: pd.Series,
    output_dir: str = './config',
    n_folds: int = 5
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    执行超参数调优并保存结果

    Args:
        X: 特征矩阵
        y: 标签向量
        output_dir: 输出目录
        n_folds: 交叉验证折数

    Returns:
        Tuple[Dict[str, Any], pd.DataFrame]:
            (最优参数, 结果 DataFrame)
    """
    # 执行网格搜索
    best_params, all_results, results_df = grid_search_cv(X, y, n_folds=n_folds)

    # 保存最优参数
    os.makedirs(output_dir, exist_ok=True)
    best_params_path = os.path.join(output_dir, 'best_params.json')
    save_best_params(best_params, best_params_path)

    # 保存完整结果
    results_path = os.path.join(output_dir, 'tuning_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"调优结果已保存到: {results_path}")

    return best_params, results_df
