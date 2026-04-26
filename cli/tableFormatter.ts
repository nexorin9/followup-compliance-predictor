import chalk from 'chalk';
import type { ColumnDef, TableOptions } from './models/types';

/**
 * CLI Table Formatter
 * 将 JSON 数据格式化为终端表格
 */

/**
 * 计算列宽
 */
function calculateColumnWidth(data: Record<string, unknown>[], column: ColumnDef, maxWidth: number = 30): number {
  const headerWidth = column.header.length;
  let maxDataWidth = 0;

  for (const row of data) {
    const value = row[column.key];
    const valueStr = value === null || value === undefined ? '' : String(value);
    maxDataWidth = Math.max(maxDataWidth, valueStr.length);
  }

  return Math.min(Math.max(headerWidth, maxDataWidth) + 2, maxWidth);
}

/**
 * 格式化单元格值
 */
function formatCell(value: unknown, width: number, column: ColumnDef): string {
  let str: string;
  if (value === null || value === undefined) {
    str = '';
  } else if (typeof value === 'number') {
    str = Number.isInteger(value) ? String(value) : value.toFixed(2);
  } else {
    str = String(value);
  }

  // 截断
  if (column.truncate !== false && str.length > width) {
    str = str.substring(0, width - 3) + '...';
  } else {
    str = str.padEnd(width);
  }

  return str;
}

/**
 * 打印表格边框
 */
function printBorder(columnWidths: number[], style: 'top' | 'mid' | 'bottom'): void {
  const chars = {
    top: { left: '┌', mid: '┬', right: '┐', horiz: '─' },
    mid: { left: '├', mid: '┼', right: '┤', horiz: '─' },
    bottom: { left: '└', mid: '┴', right: '┘', horiz: '─' },
  };

  const s = chars[style];
  const line = columnWidths.map((w) => s.horiz.repeat(w)).join(s.mid);
  console.log(chalk.cyan(s.left + line.replace(new RegExp(s.horiz, 'g'), s.horiz) + s.right));
}

/**
 * 打印表头
 */
function printHeader(columns: ColumnDef[], columnWidths: number[]): void {
  const headerCells = columns.map((col, i) => {
    const width = columnWidths[i];
    const cell = col.header.padEnd(width);
    return chalk.white.bold(cell);
  });

  printBorder(columnWidths, 'top');
  console.log(
    chalk.cyan('│') +
      headerCells.map((h, i) => ' ' + h + ' '.repeat(columnWidths[i] - h.trimEnd().length)).join(chalk.cyan('│') + ' ') +
      chalk.cyan('│')
  );
  printBorder(columnWidths, 'mid');
}

/**
 * 打印数据行
 */
function printRow(row: Record<string, unknown>, columns: ColumnDef[], columnWidths: number[]): void {
  const cells = columns.map((col, i) => {
    const value = row[col.key];
    const width = columnWidths[i];
    const formatted = formatCell(value, width, col);

    // 应用颜色
    if (col.color) {
      return ' ' + col.color(formatted.trim());
    }
    return ' ' + chalk.white(formatted);
  });

  console.log(chalk.cyan('│') + cells.join(chalk.cyan('│') + ' ') + chalk.cyan('│'));
}

/**
 * 打印表尾
 */
function printFooter(columnWidths: number[]): void {
  printBorder(columnWidths, 'bottom');
}

/**
 * 将 JSON 数据格式化为终端表格
 */
export function formatTable(data: Record<string, unknown>[], options: TableOptions): void {
  if (!data || data.length === 0) {
    console.log(chalk.yellow('  （无数据）'));
    return;
  }

  const { columns, showHeader = true, showBorder = true, maxRows } = options;

  // 计算列宽
  const columnWidths = columns.map((col) => calculateColumnWidth(data, col));

  // 限制显示行数
  const displayData = maxRows ? data.slice(0, maxRows) : data;

  // 打印表头
  if (showHeader) {
    printHeader(columns, columnWidths);
  } else if (showBorder) {
    printBorder(columnWidths, 'top');
  }

  // 打印数据行
  displayData.forEach((row) => {
    printRow(row, columns, columnWidths);
  });

  // 打印表尾
  if (showBorder) {
    printFooter(columnWidths);
  }

  // 显示截断提示
  if (maxRows && data.length > maxRows) {
    console.log(chalk.gray(`  ... 还有 ${data.length - maxRows} 行数据`));
  }
}

/**
 * 预设：高风险患者表格
 */
export function formatHighRiskTable(data: Record<string, unknown>[]): void {
  const columns: ColumnDef[] = [
    { header: '患者ID', key: 'patient_id', width: 15 },
    { header: '风险评分', key: 'risk_score', width: 12, color: (v) => chalk.red },
    { header: '风险级别', key: 'risk_level', width: 10, color: (v) => String(v).toLowerCase() === 'high' ? chalk.red : chalk.yellow },
    { header: '科室', key: 'discharge_dept', width: 15 },
    { header: '年龄', key: 'age', width: 6, align: 'right' },
    { header: '住院天数', key: 'los', width: 10, align: 'right' },
  ];

  formatTable(data, { columns, maxRows: 20 });
}

/**
 * 预设：科室风险汇总表格
 */
export function formatDeptRiskTable(data: Record<string, unknown>[]): void {
  const columns: ColumnDef[] = [
    { header: '科室', key: 'department', width: 20 },
    { header: '高风险人数', key: 'high_risk', width: 12, align: 'right', color: (v) => chalk.red },
    { header: '中风险人数', key: 'medium_risk', width: 12, align: 'right', color: (v) => chalk.yellow },
    { header: '低风险人数', key: 'low_risk', width: 12, align: 'right', color: (v) => chalk.green },
    { header: '高风险占比', key: 'high_risk_ratio', width: 12, align: 'right' },
  ];

  formatTable(data, { columns });
}

/**
 * 预设：特征重要性表格
 */
export function formatFeatureImportanceTable(data: Record<string, unknown>[]): void {
  const columns: ColumnDef[] = [
    { header: '排名', key: 'rank', width: 6, align: 'right' },
    { header: '特征', key: 'feature', width: 30 },
    { header: '重要性', key: 'importance', width: 12, align: 'right', color: (v) => chalk.cyan },
  ];

  formatTable(data, { columns, maxRows: 15 });
}
