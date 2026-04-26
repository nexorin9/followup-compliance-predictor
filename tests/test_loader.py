"""
测试数据加载器模块
验证 CSV、Excel、JSON 三种格式加载和列名标准化功能
"""

import os
import sys
import pytest
import pandas as pd

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data.loader import (
    load_csv,
    load_excel,
    load_json,
    detect_and_load,
    normalize_columns,
    load_and_normalize
)
from src.data.schema import (
    PATIENT_SCHEMA,
    FOLLOWUP_SCHEMA,
    ValidationError,
    get_missing_fields,
    validate_patient_record,
    validate_followup_record,
    validate_records,
    merge_records,
    get_schema_info
)


# 测试数据目录
TEST_DATA_DIR = os.path.join(os.path.dirname(__file__), 'test_data')


class TestLoadCSV:
    """CSV 加载测试"""

    def test_load_csv_basic(self):
        """测试基本 CSV 加载"""
        path = os.path.join(TEST_DATA_DIR, 'sample_patients.csv')
        df = load_csv(path)

        assert len(df) == 5
        assert 'patient_id' in df.columns
        assert df['Age'].tolist() == [45, 62, 38, 71, 55]

    def test_load_csv_nonexistent(self):
        """测试加载不存在的文件"""
        with pytest.raises(FileNotFoundError):
            load_csv(os.path.join(TEST_DATA_DIR, 'nonexistent.csv'))


class TestLoadExcel:
    """Excel 加载测试"""

    def test_load_excel_basic(self):
        """测试基本 Excel 加载"""
        path = os.path.join(TEST_DATA_DIR, 'sample_patients.xlsx')
        df = load_excel(path)

        assert len(df) == 5
        assert 'patient_id' in df.columns
        assert df['Age'].tolist() == [45, 62, 38, 71, 55]

    def test_load_excel_nonexistent(self):
        """测试加载不存在的 Excel 文件"""
        with pytest.raises(FileNotFoundError):
            load_excel(os.path.join(TEST_DATA_DIR, 'nonexistent.xlsx'))


class TestLoadJSON:
    """JSON 加载测试"""

    def test_load_json_basic(self):
        """测试基本 JSON 加载"""
        path = os.path.join(TEST_DATA_DIR, 'sample_patients.json')
        df = load_json(path)

        assert len(df) == 5
        assert 'patient_id' in df.columns
        assert df['Age'].tolist() == [45, 62, 38, 71, 55]

    def test_load_json_nonexistent(self):
        """测试加载不存在的 JSON 文件"""
        with pytest.raises(FileNotFoundError):
            load_json(os.path.join(TEST_DATA_DIR, 'nonexistent.json'))


class TestDetectAndLoad:
    """自动格式检测加载测试"""

    def test_detect_and_load_csv(self):
        """测试自动识别 CSV"""
        path = os.path.join(TEST_DATA_DIR, 'sample_patients.csv')
        df = detect_and_load(path)

        assert len(df) == 5
        assert 'patient_id' in df.columns

    def test_detect_and_load_excel(self):
        """测试自动识别 Excel"""
        path = os.path.join(TEST_DATA_DIR, 'sample_patients.xlsx')
        df = detect_and_load(path)

        assert len(df) == 5
        assert 'patient_id' in df.columns

    def test_detect_and_load_json(self):
        """测试自动识别 JSON"""
        path = os.path.join(TEST_DATA_DIR, 'sample_patients.json')
        df = detect_and_load(path)

        assert len(df) == 5
        assert 'patient_id' in df.columns

    def test_detect_and_load_unsupported_format(self):
        """测试不支持的文件格式"""
        with pytest.raises(ValueError) as exc_info:
            detect_and_load(os.path.join(TEST_DATA_DIR, 'test.txt'))
        assert '不支持的文件格式' in str(exc_info.value)

    def test_detect_and_load_nonexistent(self):
        """测试加载不存在的文件"""
        with pytest.raises(FileNotFoundError):
            detect_and_load(os.path.join(TEST_DATA_DIR, 'nonexistent.csv'))


class TestNormalizeColumns:
    """列名标准化测试"""

    def test_normalize_columns_lowercase(self):
        """测试列名转小写"""
        import pandas as pd
        df = pd.DataFrame({'Patient_ID': [1], 'AGE': [30], 'Gender': ['男']})
        result = normalize_columns(df)

        assert 'patient_id' in result.columns
        assert 'age' in result.columns
        assert 'gender' in result.columns

    def test_normalize_columns_strip_spaces(self):
        """测试去除空格"""
        import pandas as pd
        df = pd.DataFrame({' patient id ': [1], ' age ': [30]})
        result = normalize_columns(df)

        assert 'patient_id' in result.columns
        assert 'age' in result.columns

    def test_normalize_columns_replace_spaces_with_underscore(self):
        """测试空格替换为下划线"""
        import pandas as pd
        df = pd.DataFrame({'patient id': [1], 'age group': [30]})
        result = normalize_columns(df)

        assert 'patient_id' in result.columns
        assert 'age_group' in result.columns

    def test_normalize_columns_multiple_underscores(self):
        """测试多个连续下划线合并"""
        import pandas as pd
        df = pd.DataFrame({'patient___id': [1], 'age__group': [30]})
        result = normalize_columns(df)

        assert 'patient_id' in result.columns
        assert 'age_group' in result.columns

    def test_normalize_columns_no_change(self):
        """测试已经标准化的列名"""
        import pandas as pd
        df = pd.DataFrame({'patient_id': [1], 'age': [30], 'gender': ['男']})
        result = normalize_columns(df)

        assert 'patient_id' in result.columns
        assert 'age' in result.columns
        assert 'gender' in result.columns


class TestLoadAndNormalize:
    """加载并标准化测试"""

    def test_load_and_normalize_csv(self):
        """测试 CSV 加载并标准化"""
        path = os.path.join(TEST_DATA_DIR, 'sample_patients.csv')
        df = load_and_normalize(path)

        # 列名应该已经标准化
        assert 'patient_id' in df.columns
        assert 'age' in df.columns
        assert 'gender' in df.columns
        assert 'procedure_count' in df.columns

    def test_load_and_normalize_excel(self):
        """测试 Excel 加载并标准化"""
        path = os.path.join(TEST_DATA_DIR, 'sample_patients.xlsx')
        df = load_and_normalize(path)

        assert 'patient_id' in df.columns
        assert 'age' in df.columns

    def test_load_and_normalize_json(self):
        """测试 JSON 加载并标准化"""
        path = os.path.join(TEST_DATA_DIR, 'sample_patients.json')
        df = load_and_normalize(path)

        assert 'patient_id' in df.columns
        assert 'age' in df.columns


class TestSchemaDefinitions:
    """数据模型定义测试"""

    def test_patient_schema_contains_required_fields(self):
        """测试患者 Schema 包含所有必要字段"""
        required = {'patient_id', 'age', 'gender', 'diagnosis', 'procedure_count',
                    'los', 'total_cost', 'drug_cost_ratio', 'icu_flag', 'discharge_dept'}
        assert PATIENT_SCHEMA == required

    def test_followup_schema_contains_required_fields(self):
        """测试随访 Schema 包含所有必要字段"""
        required = {'patient_id', 'discharge_date', 'followup_date',
                    'followup_result', 'followup_method', 'department'}
        assert FOLLOWUP_SCHEMA == required


class TestGetMissingFields:
    """字段缺失检测测试"""

    def test_no_missing_fields(self):
        """测试完整数据无缺失"""
        df = pd.DataFrame({'patient_id': ['P001'], 'age': [45], 'gender': ['男']})
        missing = get_missing_fields(df, {'patient_id', 'age', 'gender'})
        assert missing == set()

    def test_some_missing_fields(self):
        """测试部分字段缺失"""
        df = pd.DataFrame({'patient_id': ['P001'], 'age': [45]})
        missing = get_missing_fields(df, {'patient_id', 'age', 'gender'})
        assert missing == {'gender'}

    def test_all_missing_fields(self):
        """测试全部字段缺失"""
        df = pd.DataFrame({'other': ['value']})
        missing = get_missing_fields(df, {'patient_id', 'age'})
        assert missing == {'patient_id', 'age'}


class TestValidatePatientRecord:
    """患者数据验证测试"""

    def test_validate_patient_record_valid(self):
        """测试有效患者数据验证通过"""
        df = pd.DataFrame({
            'patient_id': ['P001'], 'age': [45], 'gender': ['男'],
            'diagnosis': ['肺炎'], 'procedure_count': [1], 'los': [7],
            'total_cost': [15000.0], 'drug_cost_ratio': [0.35],
            'icu_flag': ['否'], 'discharge_dept': ['呼吸内科']
        })
        assert validate_patient_record(df) is True

    def test_validate_patient_record_invalid_strict_false(self):
        """测试无效患者数据（strict=False）返回 False"""
        df = pd.DataFrame({'patient_id': ['P001'], 'age': [45]})
        assert validate_patient_record(df, strict=False) is False

    def test_validate_patient_record_invalid_strict_true(self):
        """测试无效患者数据（strict=True）抛出异常"""
        df = pd.DataFrame({'patient_id': ['P001'], 'age': [45]})
        with pytest.raises(ValidationError) as exc_info:
            validate_patient_record(df, strict=True)
        assert '缺少必要字段' in str(exc_info.value)


class TestValidateFollowupRecord:
    """随访数据验证测试"""

    def test_validate_followup_record_valid(self):
        """测试有效随访数据验证通过"""
        df = pd.DataFrame({
            'patient_id': ['P001'], 'discharge_date': ['2024-01-01'],
            'followup_date': ['2024-01-15'], 'followup_result': ['依从'],
            'followup_method': ['电话'], 'department': ['呼吸内科']
        })
        assert validate_followup_record(df) is True

    def test_validate_followup_record_invalid(self):
        """测试无效随访数据返回 False"""
        df = pd.DataFrame({'patient_id': ['P001'], 'followup_result': ['依从']})
        assert validate_followup_record(df) is False


class TestValidateRecords:
    """同时验证患者和随访数据"""

    def test_validate_records_both_valid(self):
        """测试患者和随访数据都有效"""
        patients_df = pd.DataFrame({
            'patient_id': ['P001'], 'age': [45], 'gender': ['男'],
            'diagnosis': ['肺炎'], 'procedure_count': [1], 'los': [7],
            'total_cost': [15000.0], 'drug_cost_ratio': [0.35],
            'icu_flag': ['否'], 'discharge_dept': ['呼吸内科']
        })
        followups_df = pd.DataFrame({
            'patient_id': ['P001'], 'discharge_date': ['2024-01-01'],
            'followup_date': ['2024-01-15'], 'followup_result': ['依从'],
            'followup_method': ['电话'], 'department': ['呼吸内科']
        })
        result = validate_records(patients_df, followups_df)
        assert result['patients_valid'] is True
        assert result['followups_valid'] is True
        assert result['missing_patient_fields'] == set()
        assert result['missing_followup_fields'] == set()


class TestMergeRecords:
    """数据合并测试"""

    def test_merge_records_left_join(self):
        """测试左连接合并"""
        patients_df = pd.DataFrame({
            'patient_id': ['P001', 'P002'],
            'age': [45, 62],
            'gender': ['男', '女'],
            'diagnosis': ['肺炎', '冠心病'],
            'procedure_count': [1, 2],
            'los': [7, 12],
            'total_cost': [15000.0, 38000.0],
            'drug_cost_ratio': [0.35, 0.45],
            'icu_flag': ['否', '是'],
            'discharge_dept': ['呼吸内科', '心内科']
        })
        followups_df = pd.DataFrame({
            'patient_id': ['P001'],
            'discharge_date': ['2024-01-01'],
            'followup_date': ['2024-01-15'],
            'followup_result': ['依从'],
            'followup_method': ['电话'],
            'department': ['呼吸内科']
        })
        result = merge_records(patients_df, followups_df, how='left')
        assert len(result) == 2
        assert 'followup_result' in result.columns

    def test_merge_records_inner_join(self):
        """测试内连接合并"""
        patients_df = pd.DataFrame({
            'patient_id': ['P001', 'P002'],
            'age': [45, 62],
            'gender': ['男', '女'],
            'diagnosis': ['肺炎', '冠心病'],
            'procedure_count': [1, 2],
            'los': [7, 12],
            'total_cost': [15000.0, 38000.0],
            'drug_cost_ratio': [0.35, 0.45],
            'icu_flag': ['否', '是'],
            'discharge_dept': ['呼吸内科', '心内科']
        })
        followups_df = pd.DataFrame({
            'patient_id': ['P001'],
            'discharge_date': ['2024-01-01'],
            'followup_date': ['2024-01-15'],
            'followup_result': ['依从'],
            'followup_method': ['电话'],
            'department': ['呼吸内科']
        })
        result = merge_records(patients_df, followups_df, how='inner')
        assert len(result) == 1
        assert result.iloc[0]['patient_id'] == 'P001'

    def test_merge_records_invalid_method(self):
        """测试不支持的合并方式"""
        patients_df = pd.DataFrame({
            'patient_id': ['P001'],
            'age': [45],
            'gender': ['男'],
            'diagnosis': ['肺炎'],
            'procedure_count': [1],
            'los': [7],
            'total_cost': [15000.0],
            'drug_cost_ratio': [0.35],
            'icu_flag': ['否'],
            'discharge_dept': ['呼吸内科']
        })
        followups_df = pd.DataFrame({
            'patient_id': ['P001'],
            'discharge_date': ['2024-01-01'],
            'followup_date': ['2024-01-15'],
            'followup_result': ['依从'],
            'followup_method': ['电话'],
            'department': ['呼吸内科']
        })
        with pytest.raises(ValueError) as exc_info:
            merge_records(patients_df, followups_df, how='outer')
        assert '不支持的合并方式' in str(exc_info.value)


class TestGetSchemaInfo:
    """Schema 信息获取测试"""

    def test_get_schema_info(self):
        """测试获取 Schema 信息"""
        info = get_schema_info()
        assert 'patient_schema' in info
        assert 'followup_schema' in info
        assert isinstance(info['patient_schema'], set)
        assert isinstance(info['followup_schema'], set)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
