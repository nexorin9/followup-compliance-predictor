import chalk from 'chalk';
import * as fs from 'fs';
import * as path from 'path';
import type { RiskSummary } from '../models/types';

/**
 * 输出终端汇总统计
 */
export async function summary(dataDir: string): Promise<void> {
  const resolvedDir = path.resolve(dataDir);

  if (!fs.existsSync(resolvedDir)) {
    throw new Error(`数据目录不存在: ${resolvedDir}`);
  }

  console.log(chalk.green(`\n📊 正在读取数据目录: ${resolvedDir}\n`));

  // 读取 risk_summary.json
  const riskSummaryPath = path.join(resolvedDir, 'risk_summary.json');
  let riskSummary: RiskSummary | null = null;

  if (fs.existsSync(riskSummaryPath)) {
    const content = fs.readFileSync(riskSummaryPath, 'utf-8');
    riskSummary = JSON.parse(content) as RiskSummary;
  }

  // 读取 risk_report.csv 获取详细信息
  const riskReportPath = path.join(resolvedDir, 'risk_report.csv');
  let riskData: string[][] = [];

  if (fs.existsSync(riskReportPath)) {
    const content = fs.readFileSync(riskReportPath, 'utf-8');
    const lines = content.trim().split('\n');
    riskData = lines.slice(1).map((line) => line.split(','));
  }

  // 读取 high_risk_patients.csv
  const highRiskPath = path.join(resolvedDir, 'high_risk_patients.csv');
  let highRiskCount = 0;

  if (fs.existsSync(highRiskPath)) {
    const content = fs.readFileSync(highRiskPath, 'utf-8');
    highRiskCount = content.trim().split('\n').length - 1;
  }

  // 打印标题
  console.log(chalk.cyan('═'.repeat(60)));
  console.log(chalk.white.bold('           出院随访失访风险分层汇总报告'));
  console.log(chalk.cyan('═'.repeat(60)));
  console.log('');

  if (riskSummary) {
    // 总患者数
    console.log(chalk.white.bold('  📌 总体概况'));
    console.log(chalk.gray('  ' + '─'.repeat(50)));
    console.log(
      chalk.white('    总患者数   : ') + chalk.cyan(`${riskSummary.total}`)
    );
    console.log('');
  }

  if (riskData.length > 0) {
    // 按风险分层统计
    const riskLevels: Record<string, number> = { high: 0, medium: 0, low: 0 };

    riskData.forEach((row) => {
      const riskLevelIdx = row.length - 1; // risk_level 通常是最后一列
      const level = row[riskLevelIdx]?.trim().toLowerCase();
      if (level in riskLevels) {
        riskLevels[level]++;
      }
    });

    const total = riskData.length;

    console.log(chalk.white.bold('  📈 风险分层分布'));
    console.log(chalk.gray('  ' + '─'.repeat(50)));

    const highCount = riskLevels.high;
    const mediumCount = riskLevels.medium;
    const lowCount = riskLevels.low;

    const highPct = total > 0 ? ((highCount / total) * 100).toFixed(1) : '0.0';
    const mediumPct = total > 0 ? ((mediumCount / total) * 100).toFixed(1) : '0.0';
    const lowPct = total > 0 ? ((lowCount / total) * 100).toFixed(1) : '0.0';

    // 高风险
    process.stdout.write(chalk.red('    高风险 (High)  : '));
    process.stdout.write(chalk.red(`${highCount} 人 (${highPct}%)`));
    process.stdout.write(' ');
    console.log(chalk.red('█'.repeat(Math.floor(Number(highPct) / 5))) + chalk.gray('█'.repeat(20 - Math.floor(Number(highPct) / 5))));

    // 中风险
    process.stdout.write(chalk.yellow('    中风险 (Medium): '));
    process.stdout.write(chalk.yellow(`${mediumCount} 人 (${mediumPct}%)`));
    process.stdout.write(' ');
    console.log(chalk.yellow('█'.repeat(Math.floor(Number(mediumPct) / 5))) + chalk.gray('█'.repeat(20 - Math.floor(Number(mediumPct) / 5))));

    // 低风险
    process.stdout.write(chalk.green('    低风险 (Low)   : '));
    process.stdout.write(chalk.green(`${lowCount} 人 (${lowPct}%)`));
    process.stdout.write(' ');
    console.log(chalk.green('█'.repeat(Math.floor(Number(lowPct) / 5))) + chalk.gray('█'.repeat(20 - Math.floor(Number(lowPct) / 5))));

    console.log('');
  }

  // 高风险患者清单
  if (highRiskCount > 0) {
    console.log(chalk.white.bold('  🚨 高风险患者预警'));
    console.log(chalk.gray('  ' + '─'.repeat(50)));
    console.log(
      chalk.red(`    共有 `) +
        chalk.red.bold(`${highRiskCount}`) +
        chalk.red(` 位高风险患者需要优先随访干预`)
    );
    console.log('');
  }

  // 输出文件列表
  console.log(chalk.white.bold('  📁 输出文件'));
  console.log(chalk.gray('  ' + '─'.repeat(50)));

  const outputFiles = [
    { name: 'report.html', desc: 'HTML 风险报告' },
    { name: 'high_risk_patients.csv', desc: '高风险患者清单' },
    { name: 'risk_report.csv', desc: '完整风险报告' },
    { name: 'risk_summary.json', desc: '风险汇总 JSON' },
    { name: 'feature_importance.svg', desc: '特征重要性图表' },
    { name: 'roc_curve.svg', desc: 'ROC 曲线' },
    { name: 'precision_recall_curve.svg', desc: '精确率-召回率曲线' },
  ];

  outputFiles.forEach((file) => {
    const filePath = path.join(resolvedDir, file.name);
    const exists = fs.existsSync(filePath);
    const status = exists ? chalk.green('✓') : chalk.gray('✗');
    const desc = exists ? chalk.white(file.desc) : chalk.gray(file.desc);
    console.log(`    ${status} ${chalk.cyan(file.name.padEnd(30))} ${desc}`);
  });

  console.log('');
  console.log(chalk.cyan('═'.repeat(60)));
  console.log('');
}
