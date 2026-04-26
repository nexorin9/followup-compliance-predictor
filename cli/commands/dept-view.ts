import chalk from 'chalk';
import * as fs from 'fs';
import * as path from 'path';
import type { DeptRiskSummary } from '../models/types';

/**
 * 生成终端进度条（条形图形式）
 */
function generateBarChart(value: number, maxValue: number, width: number, color: (s: string) => string): string {
  const filledWidth = Math.round((value / maxValue) * width);
  return color('█'.repeat(filledWidth)) + chalk.gray('░'.repeat(width - filledWidth));
}

/**
 * 格式化数字为千分位
 */
function formatNumber(num: number): string {
  return num.toLocaleString('zh-CN');
}

/**
 * 输出科室维度失访风险汇总视图
 */
export async function deptSummary(dataDir: string): Promise<void> {
  const resolvedDir = path.resolve(dataDir);

  if (!fs.existsSync(resolvedDir)) {
    throw new Error(`数据目录不存在: ${resolvedDir}`);
  }

  console.log(chalk.green(`\n📊 正在读取数据目录: ${resolvedDir}\n`));

  // 读取 dept_risk_summary.json
  const deptSummaryPath = path.join(resolvedDir, 'dept_risk_summary.json');

  if (!fs.existsSync(deptSummaryPath)) {
    throw new Error(`科室风险汇总文件不存在: ${deptSummaryPath}\n请先运行预测命令生成汇总数据。`);
  }

  const content = fs.readFileSync(deptSummaryPath, 'utf-8');
  const deptSummary: DeptRiskSummary = JSON.parse(content);

  // 打印标题
  console.log(chalk.cyan('═'.repeat(70)));
  console.log(chalk.white.bold('              出院随访失访风险 — 科室维度视图'));
  console.log(chalk.cyan('═'.repeat(70)));
  console.log('');

  // 总体概况
  console.log(chalk.white.bold('  📌 总体概况'));
  console.log(chalk.gray('  ' + '─'.repeat(60)));
  console.log(
    chalk.white('    科室总数   : ') + chalk.cyan(`${deptSummary.total_departments}`)
  );
  console.log(
    chalk.white('    患者总数   : ') + chalk.cyan(`${formatNumber(deptSummary.total_patients)}`)
  );
  console.log('');

  // 高风险科室 TOP 5
  if (deptSummary.high_risk_top5 && deptSummary.high_risk_top5.length > 0) {
    console.log(chalk.white.bold('  🚨 高风险科室 TOP 5（失访高风险比例最高）'));
    console.log(chalk.gray('  ' + '─'.repeat(60)));

    const barWidth = 30;
    const maxRatio = Math.max(...deptSummary.high_risk_top5.map(d => d.high_risk_ratio), 100);

    deptSummary.high_risk_top5.forEach((dept, idx) => {
      const rankStr = `  ${dept.rank}`.padStart(4);
      const deptName = dept.department.substring(0, 8).padEnd(8);
      const highCount = `[高:${dept.high_risk_count}人]`.padEnd(12);
      const ratioStr = `${dept.high_risk_ratio.toFixed(1)}%`;

      process.stdout.write(chalk.red(`${rankStr}`) + ' ');
      process.stdout.write(chalk.red(deptName) + ' ');
      process.stdout.write(chalk.red(highCount) + ' ');
      process.stdout.write(chalk.red(generateBarChart(dept.high_risk_ratio, maxRatio, barWidth, chalk.red)) + ' ');
      console.log(chalk.red(ratioStr));
    });
    console.log('');
  }

  // 低风险科室 TOP 5
  if (deptSummary.low_risk_top5 && deptSummary.low_risk_top5.length > 0) {
    console.log(chalk.white.bold('  ✅ 低风险科室 TOP 5（失访高风险比例最低）'));
    console.log(chalk.gray('  ' + '─'.repeat(60)));

    const barWidth = 30;
    const maxRatio = Math.max(...deptSummary.low_risk_top5.map(d => d.high_risk_ratio), 100);

    deptSummary.low_risk_top5.forEach((dept, idx) => {
      const rankStr = `  ${dept.rank}`.padStart(4);
      const deptName = dept.department.substring(0, 8).padEnd(8);
      const highCount = `[高:${dept.high_risk_count}人]`.padEnd(12);
      const ratioStr = `${dept.high_risk_ratio.toFixed(1)}%`;

      process.stdout.write(chalk.green(`${rankStr}`) + ' ');
      process.stdout.write(chalk.green(deptName) + ' ');
      process.stdout.write(chalk.green(highCount) + ' ');
      process.stdout.write(chalk.green(generateBarChart(dept.high_risk_ratio, maxRatio, barWidth, chalk.green)) + ' ');
      console.log(chalk.green(ratioStr));
    });
    console.log('');
  }

  // 全科室明细表
  console.log(chalk.white.bold('  📋 全科室风险分布明细'));
  console.log(chalk.gray('  ' + '─'.repeat(60)));

  // 表头
  const headerLine = '  ' +
    '排名'.padStart(4) + ' ' +
    '科室'.padEnd(10) + ' ' +
    '总人数'.padStart(6) + ' ' +
    '高风险'.padStart(8) + ' ' +
    '中风险'.padStart(8) + ' ' +
    '低风险'.padStart(8) + ' ' +
    '高风险率'.padStart(10);

  console.log(chalk.gray(headerLine));
  console.log(chalk.gray('  ' + '─'.repeat(66)));

  deptSummary.departments.forEach((dept) => {
    const rankStr = dept.rank.toString().padStart(4);
    const deptName = dept.department.substring(0, 8).padEnd(10);
    const totalStr = dept.total_patients.toString().padStart(6);
    const highStr = dept.high_risk_count.toString().padStart(8);
    const mediumStr = dept.medium_risk_count.toString().padStart(8);
    const lowStr = dept.low_risk_count.toString().padStart(8);
    const ratioStr = `${dept.high_risk_ratio.toFixed(1)}%`.padStart(10);

    // 根据风险等级选择颜色
    let color = chalk.green;
    if (dept.high_risk_ratio >= 40) {
      color = chalk.red;
    } else if (dept.high_risk_ratio >= 25) {
      color = chalk.yellow;
    }

    console.log(
      `  ${color(rankStr)} ${color(deptName)} ${color(totalStr)} ${color(highStr)} ${color(mediumStr)} ${color(lowStr)} ${color(ratioStr)}`
    );
  });

  console.log('');
  console.log(chalk.cyan('═'.repeat(70)));
  console.log('');

  // 文件输出提示
  console.log(chalk.gray(`  📁 完整数据已保存至: ${deptSummaryPath}`));
  console.log('');
}
