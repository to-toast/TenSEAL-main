#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成平方激活模型密文推理时间表格
根据分析结果创建格式化的表格
"""

import pandas as pd
from pathlib import Path


def create_timing_table():
    """创建时间分布表格"""
    script_dir = Path(__file__).parent

    # 读取汇总统计文件
    try:
        summary_df = pd.read_csv(script_dir / 'ciphertext_timing_distribution.csv')
    except FileNotFoundError:
        print("错误: ciphertext_timing_distribution.csv 文件未找到")
        print("请先运行 analyze_ciphertext_timing.py")
        return

    # 提取数据（秒为单位）
    total_time_sec = summary_df[(summary_df['时间分量'] == '总加密管道时间') &
                                (summary_df['单位'] == '秒')]['平均值'].values[0]
    encryption_time_sec = summary_df[(summary_df['时间分量'] == '加密时间') &
                                     (summary_df['单位'] == '秒')]['平均值'].values[0]
    conv_time_sec = summary_df[(summary_df['时间分量'] == '加密卷积阶段时间') &
                               (summary_df['单位'] == '秒')]['平均值'].values[0]
    post_conv_time_sec = summary_df[(summary_df['时间分量'] == '后卷积明文阶段时间') &
                                    (summary_df['单位'] == '秒')]['平均值'].values[0]

    # 转换为毫秒
    total_time_ms = total_time_sec * 1000
    encryption_time_ms = encryption_time_sec * 1000
    conv_time_ms = conv_time_sec * 1000
    post_conv_time_ms = post_conv_time_sec * 1000

    # 计算百分比
    encryption_percent = (encryption_time_sec / total_time_sec) * 100
    conv_percent = (conv_time_sec / total_time_sec) * 100
    post_conv_percent = (post_conv_time_sec / total_time_sec) * 100

    # 创建表格数据
    table_data = [
        {
            '时间分量': '加密时间',
            '时间（秒）': f'{encryption_time_sec:.6f}',
            '时间（毫秒）': f'{encryption_time_ms:.3f}',
            '占比（%）': f'{encryption_percent:.2f}%',
            '说明': '数据加密和解密操作'
        },
        {
            '时间分量': '加密卷积阶段时间',
            '时间（秒）': f'{conv_time_sec:.6f}',
            '时间（毫秒）': f'{conv_time_ms:.3f}',
            '占比（%）': f'{conv_percent:.2f}%',
            '说明': '加密状态下的卷积层计算'
        },
        {
            '时间分量': '后卷积明文阶段时间',
            '时间（秒）': f'{post_conv_time_sec:.6f}',
            '时间（毫秒）': f'{post_conv_time_ms:.3f}',
            '占比（%）': f'{post_conv_percent:.2f}%',
            '说明': '解密后的全连接层计算'
        },
        {
            '时间分量': '总加密管道时间',
            '时间（秒）': f'{total_time_sec:.6f}',
            '时间（毫秒）': f'{total_time_ms:.3f}',
            '占比（%）': '100.00%',
            '说明': '完整的加密推理流程'
        }
    ]

    # 创建DataFrame
    table_df = pd.DataFrame(table_data)

    # 输出表格
    print("=" * 80)
    print("平方激活模型单样本密文推理时间分布表")
    print("=" * 80)
    print(f"样本总数: 50")
    print(f"分析依据: C组实验数据 (encrypted_details.json)")
    print()

    # 输出Markdown表格
    print("### Markdown格式表格")
    print()
    print("| 时间分量 | 时间（秒） | 时间（毫秒） | 占比（%） | 说明 |")
    print("|----------|------------|--------------|-----------|------|")
    for row in table_data:
        print(f"| {row['时间分量']} | {row['时间（秒）']} | {row['时间（毫秒）']} | {row['占比（%）']} | {row['说明']} |")

    print()

    # 输出纯文本表格
    print("### 纯文本格式表格")
    print()
    print("-" * 95)
    print(f"{'时间分量':<20} {'时间（秒）':<12} {'时间（毫秒）':<15} {'占比（%）':<10} {'说明':<30}")
    print("-" * 95)
    for row in table_data:
        print(f"{row['时间分量']:<20} {row['时间（秒）']:<12} {row['时间（毫秒）']:<15} {row['占比（%）']:<10} {row['说明']:<30}")
    print("-" * 95)

    print()

    # 输出关键结论
    print("### 关键结论")
    print()
    print(f"1. 平方激活模型的单样本密文推理时间约为 {total_time_sec:.4f} 秒 ({total_time_ms:.1f} 毫秒)")
    print(f"2. 主要开销集中于卷积层计算阶段，占总时间的 {conv_percent:.2f}%")
    print(f"3. 加密操作占比 {encryption_percent:.2f}%，相对较低")
    print(f"4. 后处理阶段占比 {post_conv_percent:.2f}%，几乎可以忽略")
    print()

    # 保存表格到CSV
    output_csv = script_dir / 'ciphertext_timing_summary_table.csv'
    table_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"表格已保存到: {output_csv}")

    print("=" * 80)


if __name__ == "__main__":
    create_timing_table()