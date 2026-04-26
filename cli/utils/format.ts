import chalk from 'chalk';
import type { ChalkFn } from '../types';

/**
 * 终端表格格式化工具
 */

export interface TableColumn {
  header: string;
  width: number;
  align?: 'left' | 'center' | 'right';
}

export interface TableRow {
  cells: string[];
  color?: ChalkFn;
}

/**
 * 打印水平分隔线
 */
export function printDivider(widths: number[]): void {
  const line = widths.map((w) => '─'.repeat(w)).join('─┼─');
  console.log(chalk.cyan('├' + line.replace(/├/g, '┼').replace(/┬/g, '┼').replace(/┴/g, '┼')));
}

/**
 * 打印表头
 */
export function printTableHeader(columns: TableColumn[]): void {
  const headerCells = columns.map((col) => {
    const cell = col.header.padEnd(col.width);
    return chalk.white.bold(cell);
  });
  console.log(chalk.cyan('┌' + columns.map((c) => '─'.repeat(c.width)).join('─┬─') + '┐'));
  console.log(
    chalk.cyan('│') +
    headerCells
      .map((h, i) => {
        const col = columns[i];
        const aligned =
          col.align === 'right'
            ? h.trim().padStart(col.width)
            : col.align === 'center'
              ? h.trim().padStart(Math.floor((col.width + h.trim().length) / 2)).padEnd(col.width)
              : h;
        return aligned;
      })
      .join(chalk.cyan(' │ ')) +
    chalk.cyan('│')
  );
  console.log(chalk.cyan('├' + columns.map((c) => '─'.repeat(c.width)).join('─┼─') + '┤'));
}

/**
 * 打印表格行
 */
export function printTableRow(row: string[], columns: TableColumn[], rowColor?: ChalkFn): void {
  const cells = row.map((cell, i) => {
    const col = columns[i];
    const trimmed = cell.trim().substring(0, col.width);
    const padded =
      col.align === 'right'
        ? trimmed.padStart(col.width)
        : col.align === 'center'
          ? trimmed.padStart(Math.floor((col.width + trimmed.length) / 2)).padEnd(col.width)
          : trimmed.padEnd(col.width);

    if (rowColor) {
      return rowColor(padded);
    }
    return chalk.white(padded);
  });

  console.log(chalk.cyan('│') + cells.join(chalk.cyan(' │ ')) + chalk.cyan('│'));
}

/**
 * 打印表格底部
 */
export function printTableFooter(columns: TableColumn[]): void {
  console.log(chalk.cyan('└' + columns.map((c) => '─'.repeat(c.width)).join('─┴─') + '┘'));
}

/**
 * 根据风险级别获取颜色
 */
export function getRiskLevelColor(riskLevel: string): ChalkFn {
  const level = riskLevel.trim().toLowerCase();

  if (level === 'high') {
    return chalk.red;
  } else if (level === 'medium') {
    return chalk.yellow;
  } else if (level === 'low') {
    return chalk.green;
  }

  return chalk.white;
}

/**
 * 打印进度条
 */
export function printProgressBar(
  percentage: number,
  width: number = 30,
  color: ChalkFn = chalk.green
): string {
  const filled = Math.floor((percentage / 100) * width);
  const empty = width - filled;
  return color('█'.repeat(filled)) + chalk.gray('░'.repeat(empty));
}
