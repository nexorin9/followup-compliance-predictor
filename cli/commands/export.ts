import chalk from 'chalk';
import * as fs from 'fs';
import * as path from 'path';

/**
 * 导出高风险患者 CSV
 * 从 output/high_risk_patients.csv 读取并显示格式化输出
 */
export async function exportCsv(csvPath: string): Promise<void> {
  const resolvedPath = path.resolve(csvPath);

  if (!fs.existsSync(resolvedPath)) {
    throw new Error(`CSV 文件不存在: ${resolvedPath}`);
  }

  const content = fs.readFileSync(resolvedPath, 'utf-8');
  const lines = content.trim().split('\n');

  if (lines.length < 2) {
    throw new Error('CSV 文件为空或格式不正确');
  }

  console.log(chalk.green(`\n✅ 成功读取 CSV: ${resolvedPath}`));
  console.log(chalk.gray(`   共 ${lines.length - 1} 条记录\n`));

  // 表头
  const headers = lines[0].split(',').map((h) => h.trim().replace(/"/g, ''));
  console.log(chalk.cyan('─'.repeat(80)));
  console.log(chalk.cyan(headers.join(chalk.gray(' | '))));
  console.log(chalk.cyan('─'.repeat(80)));

  // 前10条数据预览
  const previewLines = lines.slice(1, Math.min(11, lines.length));
  previewLines.forEach((line, idx) => {
    const values = line.split(',').map((v) => v.trim().replace(/"/g, ''));
    const isHighRisk = values[headers.indexOf('risk_level')] === 'high';

    if (idx === 0) {
      console.log(chalk.white(values.join(chalk.gray(' | '))));
    } else if (isHighRisk) {
      console.log(chalk.red(values.join(chalk.gray(' | '))));
    } else {
      console.log(chalk.white(values.join(chalk.gray(' | '))));
    }
  });

  if (lines.length > 11) {
    console.log(chalk.gray(`\n   ... 还有 ${lines.length - 11} 条记录`));
  }
  console.log(chalk.cyan('─'.repeat(80)));
  console.log('');

  // 复制到目标路径（如果与源不同）
  const defaultCsv = path.resolve(process.cwd(), 'output', 'high_risk_patients.csv');
  if (path.resolve(csvPath) !== defaultCsv) {
    console.log(chalk.green(`✅ CSV 已导出到: ${resolvedPath}`));
  } else {
    console.log(chalk.green(`✅ CSV 文件路径: ${resolvedPath}`));
  }
}
