import * as fs from 'fs';
import * as path from 'path';

/**
 * 验证文件是否存在
 */
export function validateFilePath(filePath: string): { valid: boolean; message?: string } {
  if (!filePath || filePath.trim() === '') {
    return { valid: false, message: '文件路径不能为空' };
  }

  const resolvedPath = path.resolve(filePath);

  if (!fs.existsSync(resolvedPath)) {
    return { valid: false, message: `文件不存在: ${resolvedPath}` };
  }

  const stats = fs.statSync(resolvedPath);
  if (!stats.isFile()) {
    return { valid: false, message: `路径不是文件: ${resolvedPath}` };
  }

  return { valid: true };
}

/**
 * 验证目录是否存在
 */
export function validateDirPath(dirPath: string): { valid: boolean; message?: string } {
  if (!dirPath || dirPath.trim() === '') {
    return { valid: false, message: '目录路径不能为空' };
  }

  const resolvedPath = path.resolve(dirPath);

  if (!fs.existsSync(resolvedPath)) {
    return { valid: false, message: `目录不存在: ${resolvedPath}` };
  }

  const stats = fs.statSync(resolvedPath);
  if (!stats.isDirectory()) {
    return { valid: false, message: `路径不是目录: ${resolvedPath}` };
  }

  return { valid: true };
}

/**
 * 获取文件大小格式化字符串
 */
export function formatFileSize(filePath: string): string {
  try {
    const stats = fs.statSync(filePath);
    const sizeKB = stats.size / 1024;

    if (sizeKB < 1) {
      return `${stats.size} B`;
    } else if (sizeKB < 1024) {
      return `${sizeKB.toFixed(1)} KB`;
    } else {
      return `${(sizeKB / 1024).toFixed(1)} MB`;
    }
  } catch {
    return '未知';
  }
}
