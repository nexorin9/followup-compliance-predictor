"""
多格式数据加载器 — 支持 CSV、Excel、JSON 三种格式
提供统一的 DataFrame 接口，带列名标准化功能
"""

import os
import json
import pandas as pd
from typing import Union, Literal


def load_csv(path: str) -> pd.DataFrame:
    """
    加载 CSV 文件

    Args:
        path: CSV 文件路径

    Returns:
        pd.DataFrame: 加载的数据
    """
    return pd.read_csv(path, encoding='utf-8-sig')


def load_excel(path: str, sheet_name: Union[str, int] = 0) -> pd.DataFrame:
    """
    加载 Excel 文件

    Args:
        path: Excel 文件路径
        sheet_name: 工作表名称或索引，默认为第一个工作表

    Returns:
        pd.DataFrame: 加载的数据
    """
    return pd.read_excel(path, sheet_name=sheet_name, engine='openpyxl')


def load_json(path: str) -> pd.DataFrame:
    """
    加载 JSON 文件（支持平面化 JSON 数组）

    Args:
        path: JSON 文件路径

    Returns:
        pd.DataFrame: 加载的数据
    """
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, list):
        return pd.DataFrame(data)
    elif isinstance(data, dict):
        # 尝试提取常见的 JSON 结构
        if 'data' in data:
            return pd.DataFrame(data['data'])
        elif 'records' in data:
            return pd.DataFrame(data['records'])
        else:
            return pd.DataFrame([data])
    else:
        raise ValueError(f"不支持的 JSON 格式: {type(data)}")


def detect_and_load(path: str, **kwargs) -> pd.DataFrame:
    """
    自动识别文件格式并加载

    Args:
        path: 文件路径
        **kwargs: 传递给具体加载函数的额外参数

    Returns:
        pd.DataFrame: 加载的数据
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == '.csv':
        return load_csv(path)
    elif ext in ['.xlsx', '.xls']:
        sheet_name = kwargs.get('sheet_name', 0)
        return load_excel(path, sheet_name=sheet_name)
    elif ext == '.json':
        return load_json(path)
    else:
        if not os.path.exists(path):
            raise FileNotFoundError(f"文件不存在: {path}")
        raise ValueError(f"不支持的文件格式: {ext}，支持: .csv, .xlsx, .xls, .json")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    列名标准化：统一字段名大小写、空格去除

    Args:
        df: 原始 DataFrame

    Returns:
        pd.DataFrame: 列名标准化后的 DataFrame
    """
    result = df.copy()

    # 去除列名首尾空格
    result.columns = result.columns.str.strip()

    # 将列名转为小写（保持一致性）
    result.columns = result.columns.str.lower()

    # 替换空格为下划线（兼容多种命名风格）
    result.columns = result.columns.str.replace(r'\s+', '_', regex=True)

    # 去除多余的下划线
    result.columns = result.columns.str.replace(r'_+', '_', regex=True)

    # 去除首尾下划线
    result.columns = result.columns.str.strip('_')

    return result


def load_and_normalize(path: str, **kwargs) -> pd.DataFrame:
    """
    加载文件并自动标准化列名

    Args:
        path: 文件路径
        **kwargs: 传递给加载函数的额外参数

    Returns:
        pd.DataFrame: 加载并标准化后的数据
    """
    df = detect_and_load(path, **kwargs)
    return normalize_columns(df)
