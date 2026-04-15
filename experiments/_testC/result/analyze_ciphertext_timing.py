#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析C组密文推理时间分布
读取encrypted_details.json文件，生成密文推理时间分布统计表
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys


def load_encrypted_details(json_path: str):
    """加载加密详细信息JSON文件"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def analyze_timing_distribution(data):
    """分析时间分布"""
    if not data:
        print("错误: 数据为空")
        return None

    # 提取时间数据
    encryption_times = []
    conv_stage_times = []
    post_conv_times = []
    total_pipeline_times = []
    difficulties = []

    for sample in data:
        encryption_times.append(sample.get('encryption_time_seconds', 0))
        conv_stage_times.append(sample.get('encrypted_conv_stage_time_seconds', 0))
        post_conv_times.append(sample.get('post_conv_plain_stage_time_seconds', 0))
        total_pipeline_times.append(sample.get('total_encrypted_pipeline_time_seconds', 0))
        difficulties.append(sample.get('sample_difficulty', 'unknown'))

    # 转换为numpy数组便于计算
    encryption_times = np.array(encryption_times)
    conv_stage_times = np.array(conv_stage_times)
    post_conv_times = np.array(post_conv_times)
    total_pipeline_times = np.array(total_pipeline_times)

    # 计算统计信息
    def compute_stats(arr, time_type='seconds'):
        """计算统计信息"""
        if len(arr) == 0:
            return {
                'count': 0,
                'min': 0,
                'max': 0,
                'mean': 0,
                'median': 0,
                'std': 0,
                'p25': 0,
                'p75': 0
            }

        if time_type == 'milliseconds':
            arr = arr * 1000  # 转换为毫秒

        return {
            'count': len(arr),
            'min': np.min(arr),
            'max': np.max(arr),
            'mean': np.mean(arr),
            'median': np.median(arr),
            'std': np.std(arr),
            'p25': np.percentile(arr, 25),
            'p75': np.percentile(arr, 75)
        }

    # 按时间类型计算统计信息（秒和毫秒）
    stats = {
        '加密时间（秒）': compute_stats(encryption_times, 'seconds'),
        '加密卷积阶段时间（秒）': compute_stats(conv_stage_times, 'seconds'),
        '后卷积明文阶段时间（秒）': compute_stats(post_conv_times, 'seconds'),
        '总加密管道时间（秒）': compute_stats(total_pipeline_times, 'seconds'),
        '加密时间（毫秒）': compute_stats(encryption_times, 'milliseconds'),
        '加密卷积阶段时间（毫秒）': compute_stats(conv_stage_times, 'milliseconds'),
        '后卷积明文阶段时间（毫秒）': compute_stats(post_conv_times, 'milliseconds'),
        '总加密管道时间（毫秒）': compute_stats(total_pipeline_times, 'milliseconds'),
    }

    # 按样本难度分组统计
    difficulty_stats = {}
    unique_difficulties = set(difficulties)

    for diff in unique_difficulties:
        # 获取该难度级别的样本索引
        indices = [i for i, d in enumerate(difficulties) if d == diff]

        if not indices:
            continue

        # 提取该难度的时间数据
        diff_encryption = encryption_times[indices]
        diff_conv = conv_stage_times[indices]
        diff_post_conv = post_conv_times[indices]
        diff_total = total_pipeline_times[indices]

        difficulty_stats[diff] = {
            '样本数量': len(indices),
            '加密时间平均值（秒）': np.mean(diff_encryption),
            '加密卷积阶段时间平均值（秒）': np.mean(diff_conv),
            '后卷积明文阶段时间平均值（秒）': np.mean(diff_post_conv),
            '总加密管道时间平均值（秒）': np.mean(diff_total),
            '加密时间平均值（毫秒）': np.mean(diff_encryption) * 1000,
            '加密卷积阶段时间平均值（毫秒）': np.mean(diff_conv) * 1000,
            '后卷积明文阶段时间平均值（毫秒）': np.mean(diff_post_conv) * 1000,
            '总加密管道时间平均值（毫秒）': np.mean(diff_total) * 1000,
        }

    return {
        'overall_stats': stats,
        'difficulty_stats': difficulty_stats,
        'raw_data': {
            'encryption_times': encryption_times,
            'conv_stage_times': conv_stage_times,
            'post_conv_times': post_conv_times,
            'total_pipeline_times': total_pipeline_times,
            'difficulties': difficulties
        }
    }


def create_summary_table(analysis_result, output_csv_path=None):
    """创建汇总表格"""
    stats = analysis_result['overall_stats']
    difficulty_stats = analysis_result['difficulty_stats']

    # 创建总体统计表格
    print("=" * 80)
    print("B2模型在C组的密文推理时间分布表")
    print("=" * 80)
    print(f"样本总数: {len(analysis_result['raw_data']['encryption_times'])}")
    print()

    # 秒级统计表
    print("时间统计（秒）:")
    print("-" * 80)
    print(f"{'时间类型':<25} {'样本数':<8} {'最小值':<10} {'最大值':<10} {'平均值':<10} {'中位数':<10} {'标准差':<10}")
    print("-" * 80)

    time_types_seconds = [
        '加密时间（秒）',
        '加密卷积阶段时间（秒）',
        '后卷积明文阶段时间（秒）',
        '总加密管道时间（秒）'
    ]

    for time_type in time_types_seconds:
        s = stats[time_type]
        print(f"{time_type:<25} {s['count']:<8} {s['min']:<10.6f} {s['max']:<10.6f} "
              f"{s['mean']:<10.6f} {s['median']:<10.6f} {s['std']:<10.6f}")

    print()

    # 毫秒级统计表
    print("时间统计（毫秒）:")
    print("-" * 80)
    print(f"{'时间类型':<30} {'样本数':<8} {'最小值':<10} {'最大值':<10} {'平均值':<10} {'中位数':<10} {'标准差':<10}")
    print("-" * 80)

    time_types_ms = [
        '加密时间（毫秒）',
        '加密卷积阶段时间（毫秒）',
        '后卷积明文阶段时间（毫秒）',
        '总加密管道时间（毫秒）'
    ]

    for time_type in time_types_ms:
        s = stats[time_type]
        print(f"{time_type:<30} {s['count']:<8} {s['min']:<10.3f} {s['max']:<10.3f} "
              f"{s['mean']:<10.3f} {s['median']:<10.3f} {s['std']:<10.3f}")

    print()

    # 按难度分组统计
    if difficulty_stats:
        print("按样本难度分组的时间统计（平均值）:")
        print("-" * 80)
        print(f"{'难度':<8} {'样本数':<8} {'加密时间(ms)':<12} {'卷积阶段(ms)':<12} {'后卷积(ms)':<12} {'总时间(ms)':<12}")
        print("-" * 80)

        for diff, stats_dict in sorted(difficulty_stats.items()):
            print(f"{diff:<8} {stats_dict['样本数量']:<8} "
                  f"{stats_dict['加密时间平均值（毫秒）']:<12.3f} "
                  f"{stats_dict['加密卷积阶段时间平均值（毫秒）']:<12.3f} "
                  f"{stats_dict['后卷积明文阶段时间平均值（毫秒）']:<12.3f} "
                  f"{stats_dict['总加密管道时间平均值（毫秒）']:<12.3f}")

    print()

    # 输出百分比统计
    print("时间分量占比分析（基于平均值）:")
    print("-" * 80)
    total_mean_ms = stats['总加密管道时间（毫秒）']['mean']
    encryption_mean_ms = stats['加密时间（毫秒）']['mean']
    conv_mean_ms = stats['加密卷积阶段时间（毫秒）']['mean']
    post_conv_mean_ms = stats['后卷积明文阶段时间（毫秒）']['mean']

    if total_mean_ms > 0:
        print(f"加密时间占比: {encryption_mean_ms/total_mean_ms*100:.2f}%")
        print(f"加密卷积阶段占比: {conv_mean_ms/total_mean_ms*100:.2f}%")
        print(f"后卷积明文阶段占比: {post_conv_mean_ms/total_mean_ms*100:.2f}%")
        print(f"卷积阶段（含加密）占总时间比例: {(encryption_mean_ms+conv_mean_ms)/total_mean_ms*100:.2f}%")

    print("=" * 80)

    # 如果提供了输出路径，保存为CSV
    if output_csv_path:
        save_to_csv(analysis_result, output_csv_path)


def save_to_csv(analysis_result, output_csv_path):
    """保存统计结果到CSV文件"""
    from pathlib import Path
    import pandas as pd

    stats = analysis_result['overall_stats']
    difficulty_stats = analysis_result['difficulty_stats']

    # 创建秒级统计DataFrame
    seconds_data = []
    time_types_seconds = [
        '加密时间（秒）',
        '加密卷积阶段时间（秒）',
        '后卷积明文阶段时间（秒）',
        '总加密管道时间（秒）'
    ]

    for time_type in time_types_seconds:
        s = stats[time_type]
        seconds_data.append({
            '时间类型': time_type.replace('（秒）', ''),
            '单位': '秒',
            '样本数': s['count'],
            '最小值': s['min'],
            '最大值': s['max'],
            '平均值': s['mean'],
            '中位数': s['median'],
            '标准差': s['std'],
            '25百分位': s['p25'],
            '75百分位': s['p75']
        })

    # 创建毫秒级统计DataFrame
    ms_data = []
    time_types_ms = [
        '加密时间（毫秒）',
        '加密卷积阶段时间（毫秒）',
        '后卷积明文阶段时间（毫秒）',
        '总加密管道时间（毫秒）'
    ]

    for time_type in time_types_ms:
        s = stats[time_type]
        ms_data.append({
            '时间类型': time_type.replace('（毫秒）', ''),
            '单位': '毫秒',
            '样本数': s['count'],
            '最小值': s['min'],
            '最大值': s['max'],
            '平均值': s['mean'],
            '中位数': s['median'],
            '标准差': s['std'],
            '25百分位': s['p25'],
            '75百分位': s['p75']
        })

    # 创建难度分组统计DataFrame
    diff_data = []
    for diff, stats_dict in sorted(difficulty_stats.items()):
        diff_data.append({
            '难度级别': diff,
            '样本数': stats_dict['样本数量'],
            '加密时间_平均值_ms': stats_dict['加密时间平均值（毫秒）'],
            '加密卷积阶段时间_平均值_ms': stats_dict['加密卷积阶段时间平均值（毫秒）'],
            '后卷积明文阶段时间_平均值_ms': stats_dict['后卷积明文阶段时间平均值（毫秒）'],
            '总加密管道时间_平均值_ms': stats_dict['总加密管道时间平均值（毫秒）'],
            '加密时间_平均值_s': stats_dict['加密时间平均值（秒）'],
            '加密卷积阶段时间_平均值_s': stats_dict['加密卷积阶段时间平均值（秒）'],
            '后卷积明文阶段时间_平均值_s': stats_dict['后卷积明文阶段时间平均值（秒）'],
            '总加密管道时间_平均值_s': stats_dict['总加密管道时间平均值（秒）']
        })

    # 保存到CSV文件
    import pandas as pd

    # 创建输出目录
    output_dir = Path(output_csv_path).parent

    # 保存秒级统计
    seconds_df = pd.DataFrame(seconds_data)
    seconds_csv_path = output_dir / 'ciphertext_timing_seconds.csv'
    seconds_df.to_csv(seconds_csv_path, index=False, encoding='utf-8-sig')
    print(f"秒级统计已保存到CSV文件: {seconds_csv_path}")

    # 保存毫秒级统计
    ms_df = pd.DataFrame(ms_data)
    ms_csv_path = output_dir / 'ciphertext_timing_milliseconds.csv'
    ms_df.to_csv(ms_csv_path, index=False, encoding='utf-8-sig')
    print(f"毫秒级统计已保存到CSV文件: {ms_csv_path}")

    # 保存难度分组统计
    if diff_data:
        diff_df = pd.DataFrame(diff_data)
        diff_csv_path = output_dir / 'ciphertext_timing_by_difficulty.csv'
        diff_df.to_csv(diff_csv_path, index=False, encoding='utf-8-sig')
        print(f"难度分组统计已保存到CSV文件: {diff_csv_path}")

    # 保存简化的汇总统计
    summary_data = []
    for time_type in ['加密时间', '加密卷积阶段时间', '后卷积明文阶段时间', '总加密管道时间']:
        s_sec = stats[f'{time_type}（秒）']
        s_ms = stats[f'{time_type}（毫秒）']
        summary_data.append({
            '时间分量': time_type,
            '单位': '秒',
            '平均值': s_sec['mean'],
            '最小值': s_sec['min'],
            '最大值': s_sec['max'],
            '标准差': s_sec['std'],
            '中位数': s_sec['median'],
            '25百分位': s_sec['p25'],
            '75百分位': s_sec['p75']
        })
        summary_data.append({
            '时间分量': time_type,
            '单位': '毫秒',
            '平均值': s_ms['mean'],
            '最小值': s_ms['min'],
            '最大值': s_ms['max'],
            '标准差': s_ms['std'],
            '中位数': s_ms['median'],
            '25百分位': s_ms['p25'],
            '75百分位': s_ms['p75']
        })

    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
    print(f"汇总统计结果已保存到CSV文件: {output_csv_path}")

    # 保存原始样本数据（每个样本的时间数据）
    raw_data = analysis_result['raw_data']
    sample_data = []
    for i in range(len(raw_data['encryption_times'])):
        sample_data.append({
            '样本索引': i,
            '难度级别': raw_data['difficulties'][i],
            '加密时间_秒': raw_data['encryption_times'][i],
            '加密卷积阶段时间_秒': raw_data['conv_stage_times'][i],
            '后卷积明文阶段时间_秒': raw_data['post_conv_times'][i],
            '总加密管道时间_秒': raw_data['total_pipeline_times'][i],
            '加密时间_毫秒': raw_data['encryption_times'][i] * 1000,
            '加密卷积阶段时间_毫秒': raw_data['conv_stage_times'][i] * 1000,
            '后卷积明文阶段时间_毫秒': raw_data['post_conv_times'][i] * 1000,
            '总加密管道时间_毫秒': raw_data['total_pipeline_times'][i] * 1000
        })

    samples_df = pd.DataFrame(sample_data)
    samples_csv_path = output_dir / 'ciphertext_timing_per_sample.csv'
    samples_df.to_csv(samples_csv_path, index=False, encoding='utf-8-sig')
    print(f"每个样本的详细时间数据已保存到CSV文件: {samples_csv_path}")


def main():
    """主函数"""
    # 获取当前脚本所在目录
    script_dir = Path(__file__).parent
    json_path = script_dir / 'encrypted_details.json'

    print("=" * 60)
    print("C组密文推理时间分布分析")
    print("=" * 60)

    if not json_path.exists():
        print(f"错误: 文件不存在: {json_path}")
        return

    try:
        # 加载数据
        print(f"加载加密详细信息文件: {json_path}")
        data = load_encrypted_details(str(json_path))
        print(f"成功加载 {len(data)} 个样本的数据")

        # 分析时间分布
        print("分析时间分布...")
        analysis_result = analyze_timing_distribution(data)

        if analysis_result is None:
            print("分析失败")
            return

        # 创建输出目录
        output_dir = script_dir
        output_csv_path = output_dir / 'ciphertext_timing_distribution.csv'

        # 生成汇总表格
        create_summary_table(analysis_result, str(output_csv_path))

        print("\n分析完成!")

    except Exception as e:
        print(f"处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()