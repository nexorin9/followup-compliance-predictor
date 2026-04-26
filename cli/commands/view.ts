import chalk from 'chalk';
import * as fs from 'fs';
import * as path from 'path';
import { execSync } from 'child_process';

/**
 * 查看 HTML 报告
 * 在浏览器中打开指定的 HTML 报告文件
 */
export async function viewReport(htmlPath: string): Promise<void> {
  const resolvedPath = path.resolve(htmlPath);

  if (!fs.existsSync(resolvedPath)) {
    throw new Error(`HTML 报告文件不存在: ${resolvedPath}`);
  }

  if (!resolvedPath.endsWith('.html')) {
    throw new Error('HTML 报告文件必须以 .html 结尾');
  }

  console.log(chalk.green(`\n✅ 找到报告文件: ${resolvedPath}\n`));

  // 根据操作系统选择打开方式
  const platform = process.platform;
  let cmd: string;

  if (platform === 'win32') {
    cmd = `start "" "${resolvedPath}"`;
  } else if (platform === 'darwin') {
    cmd = `open "${resolvedPath}"`;
  } else {
    cmd = `xdg-open "${resolvedPath}"`;
  }

  try {
    execSync(cmd, { stdio: 'ignore' });
    console.log(chalk.green('✅ 已在浏览器中打开报告'));
  } catch {
    console.log(chalk.yellow('⚠️ 无法自动打开浏览器，请手动打开:'));
    console.log(chalk.cyan(`   file://${resolvedPath}`));
  }

  // 显示文件大小
  const stats = fs.statSync(resolvedPath);
  const sizeKB = (stats.size / 1024).toFixed(1);
  console.log(chalk.gray(`   文件大小: ${sizeKB} KB`));
  console.log('');
}
