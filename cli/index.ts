#!/usr/bin/env node

import { Command } from 'commander';
import figlet from 'figlet';
import chalk from 'chalk';
import * as fs from 'fs';
import * as path from 'path';
import { viewReport } from './commands/view';
import { exportCsv } from './commands/export';
import { summary } from './commands/summary';
import { explainPatient, listHighRiskWithFactors } from './commands/explain';
import { deptSummary } from './commands/dept-view';
import { priorityList } from './commands/priority-list';

/**
 * 显示 ASCII 标题
 */
function showBanner(): void {
  const banner = figlet.textSync('Compliance', {
    font: 'Standard',
    horizontalLayout: 'default',
    verticalLayout: 'default',
  });
  console.log(chalk.cyan(banner));
  console.log(chalk.cyan('═'.repeat(60)));
  console.log(chalk.white('  出院随访依从性预测 — CLI 交互工具'));
  console.log(chalk.gray('  失访风险分层 | 高风险预警 | 随访优先级推荐'));
  console.log(chalk.cyan('═'.repeat(60)));
  console.log('');
}

/**
 * 交互式菜单
 */
async function interactiveMenu(): Promise<void> {
  const readline = require('readline');
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  const question = (q: string): Promise<string> =>
    new Promise((resolve) => rl.question(q, resolve));

  showBanner();

  console.log(chalk.yellow('📋 欢迎使用失访风险 CLI 工具'));
  console.log('');
  console.log(chalk.white('  1) ' + chalk.cyan('查看报告') + '         — 在浏览器中打开 HTML 风险报告'));
  console.log(chalk.white('  2) ' + chalk.cyan('导出高风险清单') + '     — 导出失访高风险患者 CSV'));
  console.log(chalk.white('  3) ' + chalk.cyan('汇总统计') + '         — 终端显示风险分层汇总'));
  console.log(chalk.white('  4) ' + chalk.cyan('风险因子解读') + '     — 查看患者失访驱动因子'));
  console.log(chalk.white('  5) ' + chalk.cyan('高风险清单(含因子)') + ' — 列出高风险患者及主要因子'));
  console.log(chalk.white('  6) ' + chalk.cyan('科室维度视图') + '     — 各科室失访风险分布'));
  console.log(chalk.white('  7) ' + chalk.cyan('优先随访清单') + '    — 本周重点随访患者'));
  console.log(chalk.white('  8) ' + chalk.cyan('退出')));
  console.log('');

  const choice = await question(chalk.green('请选择操作 (1-8): '));

  try {
    switch (choice.trim()) {
      case '1': {
        const htmlPath = await question('请输入 HTML 报告路径 (直接回车使用默认 output/report.html): ');
        const defaultHtml = path.join(process.cwd(), 'output', 'report.html');
        const targetPath = htmlPath.trim() || defaultHtml;
        await viewReport(targetPath);
        break;
      }
      case '2': {
        const csvPath = await question('请输入 CSV 输出路径 (直接回车使用默认 output/high_risk_patients.csv): ');
        const defaultCsv = path.join(process.cwd(), 'output', 'high_risk_patients.csv');
        const targetPath = csvPath.trim() || defaultCsv;
        await exportCsv(targetPath);
        break;
      }
      case '3': {
        const dataDir = await question('请输入数据目录 (直接回车使用默认 output/): ');
        const defaultDir = path.join(process.cwd(), 'output');
        const targetDir = dataDir.trim() || defaultDir;
        await summary(targetDir);
        break;
      }
      case '4': {
        const dataDir = await question('请输入数据目录 (直接回车使用默认 output/): ');
        const patientId = await question('请输入患者ID: ');
        const defaultDir = path.join(process.cwd(), 'output');
        const targetDir = dataDir.trim() || defaultDir;
        await explainPatient(targetDir, patientId.trim());
        break;
      }
      case '5': {
        const dataDir = await question('请输入数据目录 (直接回车使用默认 output/): ');
        const defaultDir = path.join(process.cwd(), 'output');
        const targetDir = dataDir.trim() || defaultDir;
        await listHighRiskWithFactors(targetDir, 20);
        break;
      }
      case '6': {
        const dataDir = await question('请输入数据目录 (直接回车使用默认 output/): ');
        const defaultDir = path.join(process.cwd(), 'output');
        const targetDir = dataDir.trim() || defaultDir;
        await deptSummary(targetDir);
        break;
      }
      case '7': {
        const dataDir = await question('请输入数据目录 (直接回车使用默认 output/): ');
        const limitStr = await question('请输入输出条数 (直接回车默认50): ');
        const defaultDir = path.join(process.cwd(), 'output');
        const targetDir = dataDir.trim() || defaultDir;
        const limit = limitStr.trim() ? parseInt(limitStr.trim(), 10) : 50;
        await priorityList(targetDir, { limit });
        break;
      }
      case '8':
        console.log(chalk.gray('\n👋 再见！'));
        break;
      default:
        console.log(chalk.red('\n❌ 无效选择，请输入 1-8'));
    }
  } catch (err) {
    console.error(chalk.red(`\n❌ 错误: ${(err as Error).message}`));
  } finally {
    rl.close();
  }
}

const program = new Command();

program
  .name('compliance')
  .description('出院随访依从性预测 CLI 交互工具')
  .version('1.0.0');

// view-report 命令
program
  .command('view-report')
  .description('在浏览器中打开 HTML 风险报告')
  .requiredOption('--html <path>', 'HTML 报告文件路径')
  .action(async (opts) => {
    try {
      await viewReport(opts.html);
    } catch (err) {
      console.error(chalk.red(`❌ 错误: ${(err as Error).message}`));
      process.exit(1);
    }
  });

// export-csv 命令
program
  .command('export-csv')
  .description('导出高风险患者清单 CSV')
  .requiredOption('--output <path>', 'CSV 输出文件路径')
  .action(async (opts) => {
    try {
      await exportCsv(opts.output);
    } catch (err) {
      console.error(chalk.red(`❌ 错误: ${(err as Error).message}`));
      process.exit(1);
    }
  });

// summary 命令
program
  .command('summary')
  .description('输出终端汇总统计')
  .requiredOption('--data-dir <path>', '数据目录路径')
  .action(async (opts) => {
    try {
      await summary(opts.dataDir);
    } catch (err) {
      console.error(chalk.red(`❌ 错误: ${(err as Error).message}`));
      process.exit(1);
    }
  });

// explain-patient 命令
program
  .command('explain-patient')
  .description('查看指定患者的失访风险因子解读')
  .requiredOption('--data-dir <path>', '数据目录路径')
  .requiredOption('--patient-id <id>', '患者ID')
  .action(async (opts) => {
    try {
      await explainPatient(opts.dataDir, opts.patientId);
    } catch (err) {
      console.error(chalk.red(`❌ 错误: ${(err as Error).message}`));
      process.exit(1);
    }
  });

// list-high-risk 命令
program
  .command('list-high-risk')
  .description('列出高风险患者及其主要失访因子')
  .requiredOption('--data-dir <path>', '数据目录路径')
  .option('--limit <number>', '显示条数', '20')
  .action(async (opts) => {
    try {
      await listHighRiskWithFactors(opts.dataDir, parseInt(opts.limit, 10));
    } catch (err) {
      console.error(chalk.red(`❌ 错误: ${(err as Error).message}`));
      process.exit(1);
    }
  });

// dept-summary 命令
program
  .command('dept-summary')
  .description('输出科室维度的失访风险分布视图')
  .requiredOption('--data-dir <path>', '数据目录路径')
  .action(async (opts) => {
    try {
      await deptSummary(opts.dataDir);
    } catch (err) {
      console.error(chalk.red(`❌ 错误: ${(err as Error).message}`));
      process.exit(1);
    }
  });

// priority-list 命令
program
  .command('priority-list')
  .description('生成优先随访清单（按风险评分倒序）')
  .requiredOption('--data-dir <path>', '数据目录路径')
  .option('--limit <number>', '输出条数', '50')
  .option('--dept <name>', '按科室过滤')
  .option('--output <path>', 'CSV输出路径')
  .action(async (opts) => {
    try {
      await priorityList(opts.dataDir, {
        limit: parseInt(opts.limit, 10),
        dept: opts.dept,
        output: opts.output,
      });
    } catch (err) {
      console.error(chalk.red(`❌ 错误: ${(err as Error).message}`));
      process.exit(1);
    }
  });

// 无参数时进入交互模式
if (process.argv.length === 2) {
  interactiveMenu().catch((err) => {
    console.error(chalk.red(`❌ 错误: ${err.message}`));
    process.exit(1);
  });
} else {
  program.parse(process.argv);
}

export { showBanner, interactiveMenu };
