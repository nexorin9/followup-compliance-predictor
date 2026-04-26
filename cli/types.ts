/**
 * CLI 类型定义
 * CLI 命令参数和返回类型
 */

import type { PriorityListOptions } from './models/types';

// ============================================================
// 命令选项类型
// ============================================================

/**
 * view-report 命令选项
 */
export interface ViewReportOptions {
  html: string;
}

/**
 * export-csv 命令选项
 */
export interface ExportCsvOptions {
  output: string;
}

/**
 * summary 命令选项
 */
export interface SummaryOptions {
  dataDir: string;
}

/**
 * explain-patient 命令选项
 */
export interface ExplainPatientOptions {
  dataDir: string;
  patientId: string;
}

/**
 * list-high-risk 命令选项
 */
export interface ListHighRiskOptions {
  dataDir: string;
  limit: number;
}

/**
 * dept-summary 命令选项
 */
export interface DeptSummaryOptions {
  dataDir: string;
}

/**
 * priority-list 命令选项
 */
export interface PriorityListCommandOptions {
  dataDir: string;
  limit: number;
  dept?: string;
  output?: string;
}

// ============================================================
// 命令返回类型
// ============================================================

/**
 * 命令执行结果
 */
export interface CommandResult {
  success: boolean;
  message?: string;
  error?: Error;
}

/**
 * 查看报告命令返回
 */
export interface ViewReportResult extends CommandResult {
  filePath: string;
  fileSize?: string;
}

/**
 * 导出 CSV 命令返回
 */
export interface ExportCsvResult extends CommandResult {
  recordCount: number;
  filePath: string;
}

/**
 * 汇总统计命令返回
 */
export interface SummaryResult extends CommandResult {
  totalPatients?: number;
  highRiskCount?: number;
  mediumRiskCount?: number;
  lowRiskCount?: number;
}

/**
 * 风险因子解读返回
 */
export interface ExplainPatientResult extends CommandResult {
  patientId: string;
  riskScore?: number;
  riskLevel?: string;
  factors?: string[];
}

/**
 * 优先随访清单返回
 */
export interface PriorityListResult extends CommandResult {
  items: PriorityListOptions[];
  totalCount: number;
  outputPath?: string;
}

// ============================================================
// 交互式菜单类型
// ============================================================

/**
 * 菜单项
 */
export interface MenuItem {
  id: number;
  label: string;
  description: string;
  command: string;
}

/**
 * 菜单选项类型
 */
export type MenuChoice = '1' | '2' | '3' | '4' | '5' | '6' | '7' | '8';

// ============================================================
// 工具函数类型
// ============================================================

/**
 * Chalk 颜色函数类型
 */
export type ChalkFn = (text: string) => string;

/**
 * 验证函数类型
 */
export type ValidatorFn = (value: string) => ValidationResult;

import type { ValidationResult } from './models/types';

export { type PriorityListOptions };
