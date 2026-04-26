"""
LightGBM 模型训练模块
实现二分类模型训练、评估、模型保存与加载功能
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import json
import os
import joblib


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_ratio: float = 0.2,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    将特征矩阵和标签向量划分为训练集和测试集

    Args:
        X: 特征矩阵 DataFrame
        y: 标签向量 Series
        test_ratio: 测试集比例，默认为 0.2
        seed: 随机种子，默认为 42

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
            (X_train, X_test, y_train, y_test)
    """
    return train_test_split(
        X, y,
        test_size=test_ratio,
        random_state=seed,
        stratify=y  # 分层抽样保持类别比例
    )


def compute_class_weight(y: np.ndarray) -> np.ndarray:
    """
    计算类别权重，处理失访样本不足问题

    Args:
        y: 标签数组

    Returns:
        np.ndarray: 类别权重数组，索引对应类别标签
    """
    classes = np.unique(y)
    class_counts = np.bincount(y)

    # 平衡权重公式: n_samples / (n_classes * n_samples_for_class)
    n_samples = len(y)
    n_classes = len(classes)

    weights = np.zeros(n_classes)
    for i, c in enumerate(classes):
        weights[i] = n_samples / (n_classes * class_counts[i])

    return weights


def get_default_params() -> Dict[str, Any]:
    """
    返回 LightGBM 默认参数配置

    Returns:
        Dict[str, Any]: LightGBM 参数字典
    """
    return {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'n_estimators': 200,
        'max_depth': 5,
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


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: Optional[Dict[str, Any]] = None
) -> Tuple[lgb.LGBMClassifier, Dict[str, float]]:
    """
    使用 LightGBM 训练二分类模型

    Args:
        X_train: 训练特征矩阵
        y_train: 训练标签
        X_test: 测试特征矩阵
        y_test: 测试标签
        params: LightGBM 参数，若为 None 则使用默认参数

    Returns:
        Tuple[lgb.LGBMClassifier, Dict[str, float]]:
            (训练好的模型, 评估指标字典)
    """
    if params is None:
        params = get_default_params()

    # 创建模型
    model = lgb.LGBMClassifier(**params)

    # 检查训练数据的类别多样性
    unique_classes = np.unique(y_train)
    has_multiple_classes = len(unique_classes) > 1

    # 计算类别权重并映射到每个样本（仅在多类别时）
    if has_multiple_classes:
        class_weights = compute_class_weight(y_train.values)
        class_to_weight = {cls: w for cls, w in zip(unique_classes, class_weights)}
        sample_weights = np.array([class_to_weight[label] for label in y_train])
    else:
        sample_weights = None

    # 训练模型
    if sample_weights is not None:
        model.fit(
            X_train, y_train,
            sample_weight=sample_weights
        )
    else:
        model.fit(X_train, y_train)

    # 评估模型
    metrics = evaluate_model(model, X_test, y_test)

    return model, metrics


def evaluate_model(
    model: lgb.LGBMClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, float]:
    """
    评估模型性能

    Args:
        model: 训练好的 LightGBM 模型
        X_test: 测试特征矩阵
        y_test: 测试标签

    Returns:
        Dict[str, float]: 评估指标字典
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score
    )

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'auc': roc_auc_score(y_test, y_proba)
    }

    return metrics


def save_model(model: lgb.LGBMClassifier, path: str) -> None:
    """
    将模型保存到磁盘

    Args:
        model: 训练好的 LightGBM 模型
        path: 保存路径（.pkl 文件）
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

    # 使用 joblib 保存整个模型
    joblib.dump(model, path)

    # 同时保存特征名称到同名的 .json 文件
    feature_path = path.replace('.pkl', '_features.json')
    with open(feature_path, 'w', encoding='utf-8') as f:
        json.dump(model.feature_name_, f, ensure_ascii=False, indent=2)


def load_model(path: str) -> Tuple[lgb.LGBMClassifier, list]:
    """
    从磁盘加载模型

    Args:
        path: 模型文件路径（.pkl 文件）

    Returns:
        Tuple[lgb.LGBMClassifier, list]:
            (加载的模型, 特征名称列表)
    """
    # 使用 joblib 加载模型
    model = joblib.load(path)

    # 加载特征名称
    feature_path = path.replace('.pkl', '_features.json')
    features = []
    if os.path.exists(feature_path):
        with open(feature_path, 'r', encoding='utf-8') as f:
            features = json.load(f)

    return model, features


def train_and_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    test_ratio: float = 0.2,
    seed: int = 42,
    params: Optional[Dict[str, Any]] = None
) -> Tuple[lgb.LGBMClassifier, Dict[str, Any]]:
    """
    便捷封装：数据划分 → 训练 → 评估

    Args:
        X: 特征矩阵
        y: 标签向量
        test_ratio: 测试集比例
        seed: 随机种子
        params: LightGBM 参数

    Returns:
        Tuple[lgb.LGBMClassifier, Dict[str, Any]]:
            (模型, 包含指标和数据的字典)
    """
    # 划分数据
    X_train, X_test, y_train, y_test = split_data(X, y, test_ratio, seed)

    # 训练模型
    model, metrics = train_lightgbm(X_train, y_train, X_test, y_test, params)

    # 组装结果
    result = {
        'model': model,
        'metrics': metrics,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }

    return model, result
