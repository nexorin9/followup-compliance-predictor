"""
模拟数据生成器
生成模拟的 HIS 出院患者数据和随访记录数据，用于开发和演示
"""

import os
import random
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import numpy as np

# 科室列表
DEPARTMENTS = [
    '心内科', '呼吸内科', '消化内科', '神经内科', '内分泌科',
    '普外科', '骨科', '泌尿外科', '神经外科', '心外科',
    '妇产科', '儿科', '眼科', '耳鼻喉科', '皮肤科'
]

# 主要诊断列表
MAIN_DIAGNOSES = [
    '肺炎', '支气管炎', '胃炎', '肠炎', '肝炎',
    '高血压', '冠心病', '心律失常', '心力衰竭',
    '脑梗死', '脑出血', '癫痫', '帕金森病',
    '糖尿病', '甲亢', '甲减',
    '胆囊炎', '阑尾炎', '腹膜炎', '肠梗阻',
    '骨折', '腰椎间盘突出', '颈椎病', '关节炎',
    '子宫肌瘤', '卵巢囊肿', '乳腺炎', '宫颈炎',
    '白内障', '青光眼', '中耳炎', '鼻炎', '咽炎', '湿疹'
]

# 次要诊断列表
SECONDARY_DIAGNOSES = [
    '贫血', '电解质紊乱', '酸碱平衡失调', '低蛋白血症',
    '脂肪肝', '肝囊肿', '肾囊肿', '胆结石', '肾结石',
    '骨质疏松', '退行性病变', '椎间盘退变',
    '动脉粥样硬化', '静脉曲张', '血栓形成',
    '焦虑状态', '抑郁状态', '睡眠障碍',
    '便秘', '腹泻', '腹胀', '恶心', '呕吐'
]

# 性别列表
GENDERS = ['男', '女']

# 随访方式列表
FOLLOWUP_METHODS = ['电话', '门诊', '短信']

# 随访结果列表
FOLLOWUP_RESULTS = ['依从', '失访', '死亡']


def generate_patient_records(n: int = 1000, seed: Optional[int] = 42) -> pd.DataFrame:
    """
    生成模拟患者数据

    Args:
        n: 生成患者数量，默认为 1000
        seed: 随机种子，用于复现

    Returns:
        pd.DataFrame: 模拟患者数据
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    patients = []

    for i in range(n):
        # 年龄：18-90 岁，符合正态分布，均值约 55
        age = int(np.random.normal(55, 20))
        age = max(18, min(90, age))  # 限制在 18-90

        # 性别
        gender = random.choice(GENDERS)

        # 诊断
        main_diagnosis = random.choice(MAIN_DIAGNOSES)
        secondary_count = random.randint(0, 3)
        secondary_diagnoses = random.sample(
            SECONDARY_DIAGNOSES,
            min(secondary_count, len(SECONDARY_DIAGNOSES))
        )
        diagnosis = main_diagnosis
        if secondary_diagnoses:
            diagnosis += ';' + ';'.join(secondary_diagnoses)

        # 手术数量：0-8
        procedure_count = min(8, int(np.random.exponential(1.5)))

        # 住院天数：1-45，符合右偏分布
        los = int(np.random.exponential(8))
        los = max(1, min(45, los))

        # 总费用：1000-80000，符合对数正态分布
        base_cost = np.random.lognormal(9, 1.5)  # 约 8000-60000
        total_cost = max(1000, min(80000, int(base_cost)))

        # 药品费用比例：0.1-0.8
        drug_cost_ratio = round(random.uniform(0.1, 0.8), 3)

        # ICU 标记：约 15% 的患者
        icu_flag = 1 if random.random() < 0.15 else 0

        # 出院科室
        discharge_dept = random.choice(DEPARTMENTS)

        patient = {
            'patient_id': f'P{str(i+1).zfill(8)}',
            'age': age,
            'gender': gender,
            'diagnosis': diagnosis,
            'procedure_count': procedure_count,
            'los': los,
            'total_cost': total_cost,
            'drug_cost_ratio': drug_cost_ratio,
            'icu_flag': icu_flag,
            'discharge_dept': discharge_dept
        }
        patients.append(patient)

    return pd.DataFrame(patients)


def generate_followup_records(
    patients_df: pd.DataFrame,
    no_show_rate: float = 0.3,
    death_rate: float = 0.02,
    seed: Optional[int] = 42
) -> pd.DataFrame:
    """
    为每位患者生成随访记录

    Args:
        patients_df: 患者 DataFrame
        no_show_rate: 失访率，默认为 0.3（30%）
        death_rate: 死亡率，默认为 0.02（2%）
        seed: 随机种子，用于复现

    Returns:
        pd.DataFrame: 模拟随访数据
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    followups = []
    base_date = datetime(2024, 1, 1)

    for _, patient in patients_df.iterrows():
        # 出院日期：基准日期后 0-365 天
        discharge_days = random.randint(0, 365)
        discharge_date = base_date + timedelta(days=discharge_days)

        # 随访日期：出院后 7-90 天
        followup_days = random.randint(7, 90)
        followup_date = discharge_date + timedelta(days=followup_days)

        # 随访结果：根据概率分布
        rand_val = random.random()
        if rand_val < death_rate:
            followup_result = '死亡'
        elif rand_val < death_rate + no_show_rate:
            followup_result = '失访'
        else:
            followup_result = '依从'

        # 随访方式：根据结果分布
        if followup_result == '死亡':
            followup_method = random.choice(['电话', '门诊'])
        elif followup_result == '失访':
            # 失访多为电话未接通
            followup_method = random.choice(['电话', '电话', '短信'])
        else:
            followup_method = random.choice(FOLLOWUP_METHODS)

        followup = {
            'patient_id': patient['patient_id'],
            'discharge_date': discharge_date.strftime('%Y-%m-%d'),
            'followup_date': followup_date.strftime('%Y-%m-%d'),
            'followup_result': followup_result,
            'followup_method': followup_method,
            'department': patient['discharge_dept']
        }
        followups.append(followup)

    return pd.DataFrame(followups)


def generate_and_save(
    output_dir: str = './data',
    n_patients: int = 1000,
    no_show_rate: float = 0.3
) -> tuple:
    """
    生成数据并保存到指定目录

    Args:
        output_dir: 输出目录
        n_patients: 患者数量
        no_show_rate: 失访率

    Returns:
        tuple: (patients_df, followups_df)
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 生成数据
    patients_df = generate_patient_records(n=n_patients)
    followups_df = generate_followup_records(patients_df, no_show_rate=no_show_rate)

    # 保存到 CSV
    patients_path = os.path.join(output_dir, 'sample_patients.csv')
    followups_path = os.path.join(output_dir, 'sample_followups.csv')

    patients_df.to_csv(patients_path, index=False, encoding='utf-8-sig')
    followups_df.to_csv(followups_path, index=False, encoding='utf-8-sig')

    print(f"患者数据已保存到: {patients_path}")
    print(f"随访数据已保存到: {followups_path}")
    print(f"共生成 {len(patients_df)} 条患者记录")
    print(f"共生成 {len(followups_df)} 条随访记录")
    print(f"失访率: {(followups_df['followup_result'] == '失访').mean():.1%}")

    return patients_df, followups_df


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='生成模拟随访数据')
    parser.add_argument('--output', '-o', default='./data', help='输出目录')
    parser.add_argument('--n', '-n', type=int, default=1000, help='患者数量')
    parser.add_argument('--no-show-rate', type=float, default=0.3, help='失访率 (0-1)')

    args = parser.parse_args()

    generate_and_save(
        output_dir=args.output,
        n_patients=args.n,
        no_show_rate=args.no_show_rate
    )