/**
 * CLI 数据模型类型定义
 * 统一管理所有数据结构类型
 */

// ============================================================
// 风险相关类型
// ============================================================

/**
 * 风险因子
 */
export interface RiskFactor {
  feature: string;
  shap_value: number;
  feature_value: number | null;
  abs_contribution: number;
}

/**
 * 患者详情（用于 SHAP 分析）
 */
export interface PatientDetail {
  patient_id: string;
  risk_score: number;
  risk_level: string;
  age: number;
  gender: string;
  discharge_dept: string;
  los: number;
  total_cost: number;
  top_factors: RiskFactor[];
}

/**
 * 风险患者
 */
export interface RiskPatient {
  patient_id: string;
  age: number;
  gender: string;
  diagnosis: string;
  procedure_count: number;
  los: number;
  total_cost: number;
  drug_cost_ratio: number;
  icu_flag: number;
  discharge_dept: string;
  risk_score: number;
  risk_level: string;
}

/**
 * 风险分层级别
 */
export type RiskLevel = 'high' | 'medium' | 'low';

/**
 * 风险汇总
 */
export interface RiskSummary {
  total: number;
  high_risk_count: number;
  medium_risk_count: number;
  low_risk_count: number;
  high_risk_ratio: number;
  medium_risk_ratio: number;
  low_risk_ratio: number;
  high_risk_by_dept?: Record<string, number>;
}

// ============================================================
// 科室相关类型
// ============================================================

/**
 * 科室风险明细项
 */
export interface DeptRiskItem {
  rank: number;
  department: string;
  total_patients: number;
  high_risk_count: number;
  medium_risk_count: number;
  low_risk_count: number;
  high_risk_ratio: number;
  medium_risk_ratio: number;
  low_risk_ratio: number;
  avg_risk_score: number;
}

/**
 * 科室风险汇总
 */
export interface DeptRiskSummary {
  total_departments: number;
  total_patients: number;
  departments: DeptRiskItem[];
  high_risk_top5: DeptRiskItem[];
  low_risk_top5: DeptRiskItem[];
}

// ============================================================
// 优先随访相关类型
// ============================================================

/**
 * 优先随访项
 */
export interface PriorityItem {
  patient_id: string;
  department: string;
  risk_score: number;
  risk_level: string;
  recommended_followup_date: string;
  age: number;
  gender: string;
  diagnosis: string;
}

/**
 * 优先随访选项
 */
export interface PriorityListOptions {
  limit?: number;
  dept?: string;
  output?: string;
}

// ============================================================
// 模型评估相关类型
// ============================================================

/**
 * 模型评估指标
 */
export interface ModelMetrics {
  auc?: number;
  accuracy?: number;
  recall?: number;
  f1?: number;
}

/**
 * 特征重要性项
 */
export interface FeatureImportanceItem {
  rank: number;
  feature: string;
  importance: number;
}

// ============================================================
// 表格格式化相关类型
// ============================================================

/**
 * 表格列定义
 */
export interface TableColumn {
  header: string;
  width: number;
  align?: 'left' | 'center' | 'right';
}

/**
 * 表格行
 */
export interface TableRow {
  cells: string[];
  color?: (text: string) => string;
}

/**
 * 列定义（tableFormatter 用）
 */
export interface ColumnDef {
  header: string;
  key: string;
  width?: number;
  align?: 'left' | 'center' | 'right';
  truncate?: boolean;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  color?: (value: any) => any;
}

/**
 * 表格选项
 */
export interface TableOptions {
  columns: ColumnDef[];
  showHeader?: boolean;
  showBorder?: boolean;
  maxRows?: number;
  truncate?: boolean;
}

// ============================================================
// 文件验证相关类型
// ============================================================

/**
 * 文件验证结果
 */
export interface ValidationResult {
  valid: boolean;
  message?: string;
}

/**
 * 特征中文名称映射
 */
export const FEATURE_NAME_MAP: Record<string, string> = {
  'no_show_count': '历史失访次数',
  'followup_response_rate': '随访响应率',
  'outpatient_ratio': '门诊随访占比',
  'phone_ratio': '电话随访占比',
  'drug_cost_ratio': '药品费用占比',
  'total_cost': '总费用',
  'los': '住院天数',
  'age': '年龄',
  'procedure_count': '手术数量',
  'icu_flag': 'ICU转入标记',
  'secondary_count': '次要诊断数量',
  'high_cost_flag': '高费用标记',
  'long_los_flag': '超长住院标记',
  'complex_diagnosis_flag': '复杂诊断标记',
  'high_drug_ratio_flag': '高药品比例标记',
  'age_group_<30': '年龄<30',
  'age_group_30-50': '年龄30-50',
  'age_group_50-70': '年龄50-70',
  'age_group_>=70': '年龄>=70',
  'los_group_1-3': '住院1-3天',
  'los_group_4-7': '住院4-7天',
  'los_group_8-14': '住院8-14天',
  'los_group_>=15': '住院>=15天',
  'cost_group_<5000': '费用<5000',
  'cost_group_5000-20000': '费用5000-20000',
  'cost_group_20000-50000': '费用20000-50000',
  'cost_group_>=50000': '费用>=50000',
  'procedure_level_0': '无手术',
  'procedure_level_1-2': '手术1-2次',
  'procedure_level_>=3': '手术>=3次',
  'gender': '性别',
  'discharge_dept': '出院科室',
  'first_followup_days': '首访间隔天数',
  'last_followup_days': '末次随访间隔',
  'followup_count': '随访总次数',
  'severity_index': '严重度指数',
};
