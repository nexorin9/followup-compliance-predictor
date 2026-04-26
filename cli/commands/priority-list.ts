import chalk from 'chalk';
import * as fs from 'fs';
import * as path from 'path';
import type { RiskPatient, PriorityItem, PriorityListOptions } from '../models/types';

/**
 * 格式化日期为 YYYY-MM-DD
 */
function formatDate(date: Date): string {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, '0');
  const day = String(date.getDate()).padStart(2, '0');
  return `${year}-${month}-${day}`;
}

/**
 * 计算推荐随访日期（本周内，高风险患者优先安排靠前）
 */
function calculateRecommendedDate(riskScore: number, index: number): Date {
  const today = new Date();
  const dayOfWeek = today.getDay();
  // 计算到本周一的天数
  const daysToMonday = dayOfWeek === 0 ? 6 : dayOfWeek - 1;
  const thisMonday = new Date(today);
  thisMonday.setDate(today.getDate() - daysToMonday);

  // 高风险患者安排在本周一到周三，中风险安排在周四到周五，低风险安排在下周
  let targetDay: number;
  if (riskScore >= 0.7) {
    targetDay = 0 + Math.floor(index / 10); // 每10人一组，依次安排在周一、周二、周三
    targetDay = Math.min(targetDay, 2); // 最多到周三
  } else if (riskScore >= 0.4) {
    targetDay = 3 + Math.floor(index / 15); // 每15人一组，安排在周四、周五
    targetDay = Math.min(targetDay, 4);
  } else {
    targetDay = 5 + Math.floor(index / 20); // 低风险安排在下周
  }

  const result = new Date(thisMonday);
  result.setDate(thisMonday.getDate() + targetDay);
  return result;
}

/**
 * 生成优先随访清单
 */
export async function priorityList(
  dataDir: string,
  options: { limit?: number; dept?: string; output?: string }
): Promise<void> {
  const resolvedDir = path.resolve(dataDir);
  const limit = options.limit ?? 50;

  if (!fs.existsSync(resolvedDir)) {
    throw new Error(`数据目录不存在: ${resolvedDir}`);
  }

  console.log(chalk.green(`\n📋 正在读取数据目录: ${resolvedDir}\n`));

  // 读取高风险患者数据
  const riskReportPath = path.join(resolvedDir, 'risk_report.csv');

  if (!fs.existsSync(riskReportPath)) {
    throw new Error(`风险报告文件不存在: ${riskReportPath}\n请先运行预测命令生成报告数据。`);
  }

  const content = fs.readFileSync(riskReportPath, 'utf-8');
  const lines = content.trim().split('\n');

  if (lines.length < 2) {
    throw new Error('风险报告文件中没有患者数据');
  }

  // 解析CSV
  const headers = lines[0].split(',');
  const patients: RiskPatient[] = [];

  for (let i = 1; i < lines.length; i++) {
    const values = lines[i].split(',');
    if (values.length >= headers.length) {
      const patient: RiskPatient = {
        patient_id: values[0],
        age: parseInt(values[1], 10),
        gender: values[2],
        diagnosis: values[3],
        procedure_count: parseInt(values[4], 10),
        los: parseInt(values[5], 10),
        total_cost: parseFloat(values[6]),
        drug_cost_ratio: parseFloat(values[7]),
        icu_flag: parseInt(values[8], 10),
        discharge_dept: values[9],
        risk_score: parseFloat(values[10]),
        risk_level: values[11],
      };
      patients.push(patient);
    }
  }

  // 按风险评分降序排序
  patients.sort((a, b) => b.risk_score - a.risk_score);

  // 按科室过滤
  let filteredPatients = patients;
  if (options.dept) {
    const deptName = options.dept.trim();
    filteredPatients = patients.filter(
      (p) => p.discharge_dept === deptName || p.discharge_dept.includes(deptName)
    );
    if (filteredPatients.length === 0) {
      throw new Error(`未找到科室 "${deptName}" 的患者数据`);
    }
    console.log(chalk.cyan(`  科室过滤: ${deptName}，共 ${filteredPatients.length} 位高风险患者`));
  }

  // 取前 N 条
  const topPatients = filteredPatients.slice(0, limit);

  // 生成优先随访清单
  const priorityList: PriorityItem[] = topPatients.map((patient, index) => {
    const recommendedDate = calculateRecommendedDate(patient.risk_score, index);
    return {
      patient_id: patient.patient_id,
      department: patient.discharge_dept,
      risk_score: patient.risk_score,
      risk_level: patient.risk_level,
      recommended_followup_date: formatDate(recommendedDate),
      age: patient.age,
      gender: patient.gender,
      diagnosis: patient.diagnosis,
    };
  });

  // 输出到终端
  console.log(chalk.cyan('═'.repeat(80)));
  console.log(chalk.white.bold('              出院随访 — 本周优先随访清单'));
  console.log(chalk.cyan('═'.repeat(80)));
  console.log('');

  // 表头
  const headerLine = '  ' +
    '序号'.padStart(4) + ' ' +
    '患者ID'.padEnd(12) + ' ' +
    '科室'.padEnd(10) + ' ' +
    '风险评分'.padStart(10) + ' ' +
    '风险等级'.padStart(8) + ' ' +
    '推荐随访日期'.padStart(14) + ' ' +
    '年龄'.padStart(4) + ' ' +
    '性别'.padStart(4);

  console.log(chalk.gray(headerLine));
  console.log(chalk.gray('  ' + '─'.repeat(76)));

  // 数据行
  priorityList.forEach((item, idx) => {
    const idxStr = (idx + 1).toString().padStart(4);
    const patientId = item.patient_id.substring(0, 12).padEnd(12);
    const dept = item.department.substring(0, 8).padEnd(10);
    const riskScore = item.risk_score.toFixed(4).padStart(10);
    const riskLevel = item.risk_level.padStart(8);
    const followupDate = item.recommended_followup_date.padStart(14);
    const ageStr = item.age.toString().padStart(4);
    const genderStr = item.gender.padStart(4);

    // 根据风险等级选择颜色
    let color = chalk.green;
    if (item.risk_level === 'high') {
      color = chalk.red;
    } else if (item.risk_level === 'medium') {
      color = chalk.yellow;
    }

    console.log(
      `  ${color(idxStr)} ${color(patientId)} ${color(dept)} ${color(riskScore)} ${color(riskLevel)} ${color(followupDate)} ${color(ageStr)} ${color(genderStr)}`
    );
  });

  console.log('');
  console.log(chalk.cyan('═'.repeat(80)));
  console.log('');

  // 统计信息
  const highRiskCount = priorityList.filter((p) => p.risk_level === 'high').length;
  const mediumRiskCount = priorityList.filter((p) => p.risk_level === 'medium').length;
  const lowRiskCount = priorityList.filter((p) => p.risk_level === 'low').length;

  console.log(chalk.white.bold('  📊 清单统计'));
  console.log(chalk.gray('  ' + '─'.repeat(50)));
  console.log(
    chalk.white('    清单总人数   : ') + chalk.cyan(`${priorityList.length}`)
  );
  console.log(
    chalk.white('    高风险人数   : ') + chalk.red(`${highRiskCount}`)
  );
  console.log(
    chalk.white('    中风险人数   : ') + chalk.yellow(`${mediumRiskCount}`)
  );
  console.log(
    chalk.white('    低风险人数   : ') + chalk.green(`${lowRiskCount}`)
  );
  console.log('');

  // 导出CSV
  if (options.output) {
    const outputPath = path.resolve(options.output);
    const csvHeaders = 'patient_id,department,risk_score,risk_level,recommended_followup_date,age,gender,diagnosis\n';
    const csvRows = priorityList
      .map(
        (item) =>
          `${item.patient_id},${item.department},${item.risk_score.toFixed(6)},${item.risk_level},${item.recommended_followup_date},${item.age},${item.gender},"${item.diagnosis}"`
      )
      .join('\n');

    fs.writeFileSync(outputPath, csvHeaders + csvRows, 'utf-8');
    console.log(chalk.green(`  ✅ 优先随访清单已导出至: ${outputPath}`));
  } else {
    // 默认导出到数据目录
    const defaultOutputPath = path.join(resolvedDir, 'priority_followup_list.csv');
    const csvHeaders = 'patient_id,department,risk_score,risk_level,recommended_followup_date,age,gender,diagnosis\n';
    const csvRows = priorityList
      .map(
        (item) =>
          `${item.patient_id},${item.department},${item.risk_score.toFixed(6)},${item.risk_level},${item.recommended_followup_date},${item.age},${item.gender},"${item.diagnosis}"`
      )
      .join('\n');

    fs.writeFileSync(defaultOutputPath, csvHeaders + csvRows, 'utf-8');
    console.log(chalk.green(`  ✅ 优先随访清单已导出至: ${defaultOutputPath}`));
  }

  console.log('');
}

/**
 * 生成优先随访清单（命令行接口）
 */
export async function generatePriorityList(
  dataDir: string,
  limit: number,
  dept?: string,
  outputPath?: string
): Promise<void> {
  await priorityList(dataDir, { limit, dept, output: outputPath });
}