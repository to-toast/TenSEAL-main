#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成密文推理时间分布报告
读取生成的CSV文件，创建格式良好的文本报告
"""

import pandas as pd
from pathlib import Path


def create_text_report():
    """创建文本报告"""
    script_dir = Path(__file__).parent

    # 读取CSV文件
    try:
        summary_df = pd.read_csv(script_dir / 'ciphertext_timing_distribution.csv')
        difficulty_df = pd.read_csv(script_dir / 'ciphertext_timing_by_difficulty.csv')
        seconds_df = pd.read_csv(script_dir / 'ciphertext_timing_seconds.csv')
        ms_df = pd.read_csv(script_dir / 'ciphertext_timing_milliseconds.csv')
        per_sample_df = pd.read_csv(script_dir / 'ciphertext_timing_per_sample.csv')
    except FileNotFoundError as e:
        print(f"错误: 文件未找到 - {e}")
        print("请先运行 analyze_ciphertext_timing.py")
        return

    # 创建文本报告
    report_lines = []

    report_lines.append("=" * 80)
    report_lines.append("B2模型在C组的密文推理时间分布报告")
    report_lines.append("=" * 80)
    report_lines.append(f"样本总数: {len(per_sample_df)}")
    report_lines.append(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")

    # 1. 总体统计摘要
    report_lines.append("1. 总体时间统计摘要")
    report_lines.append("-" * 80)

    # 秒级统计
    report_lines.append("\n秒级统计:")
    report_lines.append("-" * 60)
    seconds_table = seconds_df[['时间类型', '样本数', '最小值', '最大值', '平均值', '中位数', '标准差']].copy()
    seconds_table.columns = ['时间类型', '样本数', '最小值(s)', '最大值(s)', '平均值(s)', '中位数(s)', '标准差(s)']
    report_lines.append(seconds_table.to_string(index=False))

    # 毫秒级统计
    report_lines.append("\n\n毫秒级统计:")
    report_lines.append("-" * 60)
    ms_table = ms_df[['时间类型', '样本数', '最小值', '最大值', '平均值', '中位数', '标准差']].copy()
    ms_table.columns = ['时间类型', '样本数', '最小值(ms)', '最大值(ms)', '平均值(ms)', '中位数(ms)', '标准差(ms)']
    report_lines.append(ms_table.to_string(index=False))

    # 2. 时间分量占比
    report_lines.append("\n\n2. 时间分量占比分析（基于平均值）")
    report_lines.append("-" * 80)

    # 计算占比
    total_mean_ms = ms_df[ms_df['时间类型'] == '总加密管道时间']['平均值'].values[0]

    components = ['加密时间', '加密卷积阶段时间', '后卷积明文阶段时间']
    for comp in components:
        comp_mean_ms = ms_df[ms_df['时间类型'] == comp]['平均值'].values[0]
        percentage = (comp_mean_ms / total_mean_ms) * 100
        report_lines.append(f"{comp}: {percentage:.2f}%")

    conv_total = ms_df[ms_df['时间类型'] == '加密时间']['平均值'].values[0] + \
                 ms_df[ms_df['时间类型'] == '加密卷积阶段时间']['平均值'].values[0]
    report_lines.append(f"加密+卷积阶段占总时间: {conv_total/total_mean_ms*100:.2f}%")

    # 3. 按难度分组统计
    report_lines.append("\n\n3. 按样本难度分组的时间统计")
    report_lines.append("-" * 80)

    # 简化难度表格
    diff_table = difficulty_df[['难度级别', '样本数', '加密时间_平均值_ms', '加密卷积阶段时间_平均值_ms',
                               '后卷积明文阶段时间_平均值_ms', '总加密管道时间_平均值_ms']].copy()
    diff_table.columns = ['难度', '样本数', '加密(ms)', '卷积(ms)', '后卷积(ms)', '总时间(ms)']

    # 格式化数值
    for col in ['加密(ms)', '卷积(ms)', '后卷积(ms)', '总时间(ms)']:
        diff_table[col] = diff_table[col].apply(lambda x: f"{x:.3f}")

    report_lines.append(diff_table.to_string(index=False))

    # 4. 关键发现
    report_lines.append("\n\n4. 关键发现")
    report_lines.append("-" * 80)

    # 计算一些关键指标
    min_total = per_sample_df['总加密管道时间_毫秒'].min()
    max_total = per_sample_df['总加密管道时间_毫秒'].max()
    mean_total = per_sample_df['总加密管道时间_毫秒'].mean()
    std_total = per_sample_df['总加密管道时间_毫秒'].std()

    cv = (std_total / mean_total) * 100  # 变异系数

    report_lines.append(f"• 总加密管道时间范围: {min_total:.3f} - {max_total:.3f} ms")
    report_lines.append(f"• 平均总加密管道时间: {mean_total:.3f} ± {std_total:.3f} ms (CV: {cv:.2f}%)")
    report_lines.append(f"• 加密时间占比: {ms_df[ms_df['时间类型'] == '加密时间']['平均值'].values[0]/total_mean_ms*100:.2f}%")
    report_lines.append(f"• 卷积阶段占比: {ms_df[ms_df['时间类型'] == '加密卷积阶段时间']['平均值'].values[0]/total_mean_ms*100:.2f}%")
    report_lines.append(f"• 后卷积阶段占比: {ms_df[ms_df['时间类型'] == '后卷积明文阶段时间']['平均值'].values[0]/total_mean_ms*100:.2f}%")

    # 5. 文件列表
    report_lines.append("\n\n5. 生成的文件")
    report_lines.append("-" * 80)
    report_lines.append("• ciphertext_timing_distribution.csv - 汇总统计")
    report_lines.append("• ciphertext_timing_seconds.csv - 秒级详细统计")
    report_lines.append("• ciphertext_timing_milliseconds.csv - 毫秒级详细统计")
    report_lines.append("• ciphertext_timing_by_difficulty.csv - 按难度分组统计")
    report_lines.append("• ciphertext_timing_per_sample.csv - 每个样本的详细时间数据")
    report_lines.append("• ciphertext_timing_report.txt - 本报告")

    report_lines.append("\n" + "=" * 80)

    # 保存报告
    report_path = script_dir / 'ciphertext_timing_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))

    print(f"报告已保存到: {report_path}")

    # 同时在控制台输出摘要
    print("\n" + "=" * 80)
    print("密文推理时间分布摘要")
    print("=" * 80)
    print(f"样本总数: {len(per_sample_df)}")
    print(f"平均总加密管道时间: {mean_total:.3f} ms")
    print(f"时间分量占比:")
    print(f"  加密: {ms_df[ms_df['时间类型'] == '加密时间']['平均值'].values[0]/total_mean_ms*100:.2f}%")
    print(f"  卷积: {ms_df[ms_df['时间类型'] == '加密卷积阶段时间']['平均值'].values[0]/total_mean_ms*100:.2f}%")
    print(f"  后卷积: {ms_df[ms_df['时间类型'] == '后卷积明文阶段时间']['平均值'].values[0]/total_mean_ms*100:.2f}%")
    print(f"详细报告已保存到: {report_path}")
    print("=" * 80)


if __name__ == "__main__":
    create_text_report()