import chalk from 'chalk';
import * as fs from 'fs';
import * as path from 'path';
import type { PatientDetail } from '../models/types';
import { FEATURE_NAME_MAP } from '../models/types';

/**
 * 获取特征的中文名称
 */
function getFeatureName(feature: string): string {
  return FEATURE_NAME_MAP[feature] || feature;
}

/**
 * 格式化特征值
 */
function formatFeatureValue(feature: string, value: number | null): string {
  if (value === null || value === undefined) {
    return 'N/A';
  }

  // 百分比类特征
  if (['followup_response_rate', 'outpatient_ratio', 'phone_ratio', 'drug_cost_ratio'].includes(feature)) {
    return `${(value * 100).toFixed(1)}%`;
  }

  // 费用
  if (['total_cost'].includes(feature)) {
    return `¥${value.toFixed(0)}`;
  }

  // 天数/次数
  if (['los', 'no_show_count', 'procedure_count', 'secondary_count', 'followup_count',
       'first_followup_days', 'last_followup_days'].includes(feature)) {
    return `${value.toFixed(0)}`;
  }

  // 布尔值
  if (['icu_flag', 'high_cost_flag', 'long_los_flag', 'complex_diagnosis_flag', 'high_drug_ratio_flag'].includes(feature)) {
    return value === 1 ? '是' : '否';
  }

  // 默认
  if (Number.isInteger(value)) {
    return `${value}`;
  }
  return `${value.toFixed(2)}`;
}

/**
 * 获取风险等级颜色
 */
type ChalkFunction = (text: string) => string;

function getRiskLevelColor(level: string): ChalkFunction {
  switch (level.toLowerCase()) {
    case 'high':
      return chalk.red;
    case 'medium':
      return chalk.yellow;
    case 'low':
      return chalk.green;
    default:
      return chalk.white;
  }
}

/**
 * 解释单个患者的失访风险因子
 */
export async function explainPatient(
  dataDir: string,
  patientId: string
): Promise<void> {
  const resolvedDir = path.resolve(dataDir);
  const detailsPath = path.join(resolvedDir, 'high_risk_details.json');

  if (!fs.existsSync(resolvedDir)) {
    throw new Error(`数据目录不存在: ${resolvedDir}`);
  }

  if (!fs.existsSync(detailsPath)) {
    throw new Error(
      `高风险患者详情文件不存在: ${detailsPath}\n` +
      `请先运行 SHAP 分析: python -m src.cli.main --explain --data-dir ./data --output-dir ./output`
    );
  }

  // 读取详情
  const content = fs.readFileSync(detailsPath, 'utf-8');
  const patients: PatientDetail[] = JSON.parse(content);

  // 查找患者
  const patient = patients.find(p => p.patient_id === patientId);

  if (!patient) {
    console.log(chalk.yellow(`\n⚠ 未找到患者 ${patientId} 的详情`));
    console.log(chalk.gray(`\n目录中共有 ${patients.length} 位高风险患者\n`));

    // 显示前5位患者供选择
    console.log(chalk.cyan('前 5 位高风险患者:'));
    console.log(chalk.gray('─'.repeat(60)));
    patients.slice(0, 5).forEach((p, idx) => {
      const riskColor = getRiskLevelColor(p.risk_level);
      console.log(
        `  ${chalk.white(String(idx + 1).padStart(2, ' '))}) ` +
        `${chalk.cyan(p.patient_id)} ` +
        `${riskColor(p.risk_level.padEnd(6))} ` +
        `评分: ${chalk.yellow(p.risk_score.toFixed(3))} ` +
        `${chalk.gray(p.discharge_dept)}`
      );
    });
    console.log('');
    return;
  }

  // 显示患者详情
  const riskColor = getRiskLevelColor(patient.risk_level);

  console.log(chalk.cyan('═'.repeat(60)));
  console.log(chalk.white.bold(`         患者失访风险因子解读`));
  console.log(chalk.cyan('═'.repeat(60)));
  console.log('');

  // 基本信息
  console.log(chalk.white.bold('  📋 基本信息'));
  console.log(chalk.gray('  ' + '─'.repeat(50)));
  console.log(`    ${chalk.gray('患者ID:')} ${chalk.cyan(patient.patient_id)}`);
  console.log(`    ${chalk.gray('风险等级:')} ${riskColor(patient.risk_level.toUpperCase())}`);
  console.log(`    ${chalk.gray('风险评分:')} ${chalk.yellow(patient.risk_score.toFixed(4))}`);
  console.log(`    ${chalk.gray('年龄/性别:')} ${patient.age}岁 / ${patient.gender}`);
  console.log(`    ${chalk.gray('出院科室:')} ${patient.discharge_dept}`);
  console.log(`    ${chalk.gray('住院天数:')} ${patient.los} 天`);
  console.log(`    ${chalk.gray('总费用:')} ¥${patient.total_cost.toFixed(0)}`);
  console.log('');

  // 风险因子
  console.log(chalk.white.bold('  🔍 失访驱动因子（Top 5）'));
  console.log(chalk.gray('  ' + '─'.repeat(50)));

  if (patient.top_factors && patient.top_factors.length > 0) {
    patient.top_factors.forEach((factor, idx) => {
      const isPositive = factor.shap_value > 0;
      const impactColor = isPositive ? chalk.red : chalk.green;
      const impactLabel = isPositive ? '↑ 增加失访风险' : '↓ 降低失访风险';
      const impactIcon = isPositive ? '🔴' : '🟢';

      // 特征名称
      const featureName = getFeatureName(factor.feature);

      console.log(
        `    ${chalk.white(String(idx + 1) + '.')} ` +
        `${chalk.white(featureName.padEnd(20))} ` +
        `${impactColor(`(${impactLabel})`)}`
      );
      console.log(
        `       ${chalk.gray('特征值:')} ${chalk.white(formatFeatureValue(factor.feature, factor.feature_value))} ` +
        `${chalk.gray('贡献度:')} ${impactColor(Math.abs(factor.shap_value).toFixed(3))}`
      );
      console.log('');
    });
  } else {
    console.log(chalk.gray('    暂无风险因子数据'));
    console.log('');
  }

  // 风险解读
  console.log(chalk.white.bold('  📝 风险解读'));
  console.log(chalk.gray('  ' + '─'.repeat(50)));

  if (patient.top_factors && patient.top_factors.length > 0) {
    const positiveFactors = patient.top_factors.filter(f => f.shap_value > 0);
    const negativeFactors = patient.top_factors.filter(f => f.shap_value <= 0);

    if (positiveFactors.length > 0) {
      const topPositive = positiveFactors.slice(0, 2).map(f => getFeatureName(f.feature)).join('、');
      console.log(chalk.red(`    ⚠ 该患者因 ${topPositive} 等因素，失访风险较高`));
    }

    if (negativeFactors.length > 0) {
      const topNegative = negativeFactors.slice(0, 2).map(f => getFeatureName(f.feature)).join('、');
      console.log(chalk.green(`    ✓ 该患者因 ${topNegative} 等因素，依从性较好`));
    }
  }

  console.log('');
  console.log(chalk.cyan('═'.repeat(60)));
  console.log('');

  // 随访建议
  if (patient.risk_level === 'high') {
    console.log(chalk.yellow('  💡 随访建议:'));
    console.log(chalk.gray('  ' + '─'.repeat(50)));
    console.log(chalk.white('    建议优先安排电话随访，缩短随访间隔，加强用药提醒'));
    console.log('');
  }
}

/**
 * 列出高风险患者及其风险因子摘要
 */
export async function listHighRiskWithFactors(
  dataDir: string,
  limit: number = 20
): Promise<void> {
  const resolvedDir = path.resolve(dataDir);
  const detailsPath = path.join(resolvedDir, 'high_risk_details.json');

  if (!fs.existsSync(detailsPath)) {
    throw new Error(
      `高风险患者详情文件不存在: ${detailsPath}\n` +
      `请先运行 SHAP 分析: python -m src.cli.main --explain --data-dir ./data --output-dir ./output`
    );
  }

  const content = fs.readFileSync(detailsPath, 'utf-8');
  const patients: PatientDetail[] = JSON.parse(content);

  console.log(chalk.cyan('═'.repeat(60)));
  console.log(chalk.white.bold(`     高风险患者清单及主要失访因子 (共 ${patients.length} 人)`));
  console.log(chalk.cyan('═'.repeat(60)));
  console.log('');

  console.log(chalk.gray('─'.repeat(80)));
  console.log(
    chalk.white('  ID'.padEnd(12)) +
    chalk.white('风险评分'.padEnd(10)) +
    chalk.white('主要风险因子'.padEnd(40)) +
    chalk.white('科室')
  );
  console.log(chalk.gray('─'.repeat(80)));

  patients.slice(0, limit).forEach((patient) => {
    // 获取前3个正向风险因子
    const topRisks = patient.top_factors
      .filter(f => f.shap_value > 0)
      .slice(0, 3)
      .map(f => getFeatureName(f.feature))
      .join('、') || '无';

    console.log(
      chalk.cyan(patient.patient_id.padEnd(12)) +
      chalk.yellow(patient.risk_score.toFixed(3).padEnd(10)) +
      chalk.red(topRisks.substring(0, 18).padEnd(18)) +
      chalk.gray(patient.discharge_dept.substring(0, 10))
    );
  });

  if (patients.length > limit) {
    console.log(chalk.gray(`\n  ... 还有 ${patients.length - limit} 位患者\n`));
  }

  console.log(chalk.gray('─'.repeat(80)));
  console.log('');
  console.log(chalk.green(`  使用 explain-patient <patient_id> 查看详细风险因子解读\n`));
}