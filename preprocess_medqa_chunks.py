#!/usr/bin/env python3
"""
预处理 medqa_chunks.txt 文件
功能：
1. 去除所有 "# Chunk X" 格式的行
2. 去除所有空行
"""

import re
import argparse
from pathlib import Path


def preprocess_chunks(input_file, output_file=None):
    """
    预处理文件，去除 # Chunk X 行和空行
    
    Args:
        input_file: 输入文件路径
        output_file: 输出文件路径，如果为None则覆盖原文件
    """
    input_path = Path(input_file)
    
    if not input_path.exists():
        print(f"错误：文件 {input_file} 不存在")
        return
    
    # 如果没有指定输出文件，创建一个临时文件名
    if output_file is None:
        output_path = input_path.with_suffix('.processed.txt')
    else:
        output_path = Path(output_file)
    
    print(f"正在处理文件: {input_file}")
    print(f"输出文件: {output_path}")
    
    # 编译正则表达式，匹配 "# Chunk" 开头的行（后面可能跟数字）
    chunk_pattern = re.compile(r'^#\s*Chunk\s+\d+\s*$')
    
    removed_count = 0
    empty_lines_count = 0
    total_lines = 0
    
    try:
        with open(input_path, 'r', encoding='utf-8') as infile, \
             open(output_path, 'w', encoding='utf-8') as outfile:
            
            for line in infile:
                total_lines += 1
                
                # 检查是否是 "# Chunk X" 行
                if chunk_pattern.match(line.strip()):
                    removed_count += 1
                    continue
                
                # 检查是否是空行（只包含空白字符）
                if not line.strip():
                    empty_lines_count += 1
                    continue
                
                # 写入非 Chunk 行且非空行
                outfile.write(line)
                
                # 每处理10000行打印一次进度
                if total_lines % 10000 == 0:
                    print(f"已处理 {total_lines} 行，已移除 {removed_count} 个 Chunk 标记，{empty_lines_count} 个空行")
        
        print(f"\n处理完成！")
        print(f"总行数: {total_lines}")
        print(f"移除的 Chunk 标记行数: {removed_count}")
        print(f"移除的空行数: {empty_lines_count}")
        print(f"保留的行数: {total_lines - removed_count - empty_lines_count}")
        print(f"输出文件: {output_path}")
        
    except Exception as e:
        print(f"处理文件时出错: {e}")
        if output_path.exists():
            output_path.unlink()  # 删除不完整的输出文件


def main():
    parser = argparse.ArgumentParser(
        description='预处理 medqa_chunks.txt 文件，去除 "# Chunk X" 行和空行'
    )
    parser.add_argument(
        'input',
        help='输入文件路径',
        default='medqa_chunks.txt'
    )
    parser.add_argument(
        '-o', '--output',
        help='输出文件路径（默认为 input.processed.txt）',
        default=None
    )
    
    args = parser.parse_args()
    
    preprocess_chunks(args.input, args.output)


if __name__ == '__main__':
    main()
