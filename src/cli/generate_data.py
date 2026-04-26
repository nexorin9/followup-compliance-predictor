"""
CLI 数据生成命令
运行方式: python -m src.cli.generate_data --output ./data
"""

import argparse
import sys
import os

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.synthetic_data import generate_and_save


def main():
    parser = argparse.ArgumentParser(
        description='生成模拟随访依从性数据',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  python -m src.cli.generate_data                           # 默认生成到 ./data
  python -m src.cli.generate_data --output ./data           # 指定输出目录
  python -m src.cli.generate_data -o ./data -n 500          # 生成 500 条数据
  python -m src.cli.generate_data --no-show-rate 0.4        # 设置失访率为 40%%
        '''
    )

    parser.add_argument(
        '--output', '-o',
        default='./data',
        help='输出目录 (默认: ./data)'
    )

    parser.add_argument(
        '--n',
        type=int,
        default=1000,
        help='生成患者数量 (默认: 1000)'
    )

    parser.add_argument(
        '--no-show-rate',
        type=float,
        default=0.3,
        help='失访率，范围 0-1 (默认: 0.3)'
    )

    args = parser.parse_args()

    # 验证失访率
    if not 0 <= args.no_show_rate <= 1:
        print('错误: 失访率必须在 0-1 之间')
        sys.exit(1)

    # 验证患者数量
    if args.n < 1:
        print('错误: 患者数量必须大于 0')
        sys.exit(1)

    print('=' * 50)
    print('模拟随访依从性数据生成器')
    print('=' * 50)
    print(f'输出目录: {args.output}')
    print(f'患者数量: {args.n}')
    print(f'失访率: {args.no_show_rate:.1%}')
    print('-' * 50)

    try:
        generate_and_save(
            output_dir=args.output,
            n_patients=args.n,
            no_show_rate=args.no_show_rate
        )
        print('-' * 50)
        print('数据生成完成!')
    except Exception as e:
        print(f'错误: 数据生成失败 - {e}')
        sys.exit(1)


if __name__ == '__main__':
    main()