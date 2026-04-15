#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
璁粌鍘嗗彶鏁版嵁鍙鍖栬剼鏈?
璇诲彇瀹為獙鍘嗗彶JSON鏂囦欢锛堝b2_history.json锛夊苟鐢熸垚鐙珛鐨勫浘琛?
鏀寔澶氫釜鏂囦欢锛屼负姣忎釜瀹為獙鐢熸垚鍗曠嫭鐨勫浘琛ㄨ緭鍑?
"""

import json
import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

# 灏濊瘯瀵煎叆matplotlib
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 浣跨敤闈炰氦浜掑紡鍚庣
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    print("璀﹀憡: matplotlib 鏈畨瑁咃紝鍥捐〃鐢熸垚鍔熻兘灏嗕笉鍙敤")
    print("璇蜂娇鐢? pip install matplotlib")
    MATPLOTLIB_AVAILABLE = False


def configure_matplotlib_for_chinese():
    """閰嶇疆matplotlib鏀寔涓枃瀛楃"""
    if not MATPLOTLIB_AVAILABLE:
        return

    plt.rcParams['axes.unicode_minus'] = False  # 姝ｇ‘鏄剧ず璐熷彿

    # 灏濊瘯澶氱涓枃瀛椾綋
    chinese_fonts = [
        'Microsoft YaHei',       # Windows 闆呴粦
        'SimHei',                # Windows 榛戜綋
        'SimSun',                # Windows 瀹嬩綋
        'FangSong',              # Windows 浠垮畫
        'KaiTi',                 # Windows 妤蜂綋
        'NSimSun',               # Windows 鏂板畫浣?
        'STSong',                # macOS 瀹嬩綋
        'STHeiti',               # macOS 榛戜綋
        'STKaiti',               # macOS 妤蜂綋
        'Apple LiGothic',        # macOS 鑻规灉淇粦
        'Apple LiSung',          # macOS 鑻规灉淇畫
        'WenQuanYi Zen Hei',     # Linux 鏂囨硥椹挎榛?
        'WenQuanYi Micro Hei',   # Linux 鏂囨硥椹垮井绫抽粦
        'DejaVu Sans',           # 鍥為€€瀛椾綋
        'Arial Unicode MS',      # 鍥為€€瀛椾綋
    ]

    # 璁剧疆瀛椾綋鏃?
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = chinese_fonts

    # 璁剧疆榛樿瀛椾綋澶у皬
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10


def load_training_history(json_path: str) -> Dict[str, Any]:
    """鍔犺浇璁粌鍘嗗彶JSON鏂囦欢"""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"鏂囦欢涓嶅瓨鍦? {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return data


def extract_epoch_data(history: Dict[str, Any]) -> Dict[str, List[float]]:
    """浠庡巻鍙叉暟鎹腑鎻愬彇epoch鎸囨爣"""
    epochs = history.get('epochs', [])

    if not epochs:
        raise ValueError("鍘嗗彶鏁版嵁涓病鏈塭poch淇℃伅")

    # 鎻愬彇鍚勯」鎸囨爣
    epoch_nums = []
    train_losses = []
    train_accuracies = []
    test_losses = []
    test_accuracies = []
    test_inference_times = []
    avg_test_inference_times = []
    epoch_times = []
    learning_rates = []

    for epoch_data in epochs:
        epoch_nums.append(epoch_data['epoch'])
        train_losses.append(epoch_data['train_loss'])
        train_accuracies.append(epoch_data['train_accuracy'])
        test_losses.append(epoch_data['test_loss'])
        test_accuracies.append(epoch_data['test_accuracy'])
        test_inference_times.append(epoch_data.get('test_inference_time_seconds', 0))
        avg_test_inference_times.append(epoch_data.get('avg_test_inference_time_per_sample_ms', 0))
        epoch_times.append(epoch_data.get('epoch_time_seconds', 0))
        learning_rates.append(epoch_data.get('learning_rate', 0))

    return {
        'epochs': epoch_nums,
        'train_loss': train_losses,
        'train_accuracy': train_accuracies,
        'test_loss': test_losses,
        'test_accuracy': test_accuracies,
        'test_inference_time': test_inference_times,
        'avg_test_inference_time': avg_test_inference_times,
        'epoch_time': epoch_times,
        'learning_rate': learning_rates
    }


def calculate_statistics(epoch_data: Dict[str, List[float]], summary: Dict[str, Any]) -> Dict[str, Any]:
    """璁＄畻缁熻鎸囨爣"""
    stats = {}

    # 鍑嗙‘鐜囩粺璁?
    stats['final_train_accuracy'] = epoch_data['train_accuracy'][-1] if epoch_data['train_accuracy'] else 0
    stats['final_test_accuracy'] = epoch_data['test_accuracy'][-1] if epoch_data['test_accuracy'] else 0
    stats['best_train_accuracy'] = max(epoch_data['train_accuracy']) if epoch_data['train_accuracy'] else 0
    stats['best_test_accuracy'] = max(epoch_data['test_accuracy']) if epoch_data['test_accuracy'] else 0
    stats['avg_train_accuracy'] = np.mean(epoch_data['train_accuracy']) if epoch_data['train_accuracy'] else 0
    stats['avg_test_accuracy'] = np.mean(epoch_data['test_accuracy']) if epoch_data['test_accuracy'] else 0

    # 鎹熷け缁熻
    stats['final_train_loss'] = epoch_data['train_loss'][-1] if epoch_data['train_loss'] else 0
    stats['final_test_loss'] = epoch_data['test_loss'][-1] if epoch_data['test_loss'] else 0
    stats['min_train_loss'] = min(epoch_data['train_loss']) if epoch_data['train_loss'] else 0
    stats['min_test_loss'] = min(epoch_data['test_loss']) if epoch_data['test_loss'] else 0
    stats['avg_train_loss'] = np.mean(epoch_data['train_loss']) if epoch_data['train_loss'] else 0
    stats['avg_test_loss'] = np.mean(epoch_data['test_loss']) if epoch_data['test_loss'] else 0

    # 鏃堕棿缁熻
    stats['total_training_time'] = sum(epoch_data['epoch_time']) if epoch_data['epoch_time'] else 0
    stats['avg_epoch_time'] = np.mean(epoch_data['epoch_time']) if epoch_data['epoch_time'] else 0
    stats['avg_inference_time'] = np.mean(epoch_data['test_inference_time']) if epoch_data['test_inference_time'] else 0
    stats['avg_inference_time_per_sample'] = np.mean(epoch_data['avg_test_inference_time']) if epoch_data['avg_test_inference_time'] else 0

    # 浠巗ummary涓幏鍙栭澶栦俊鎭紙濡傛灉瀛樺湪锛?
    if summary:
        stats['summary_best_test_accuracy'] = summary.get('best_test_accuracy', 0)
        stats['summary_final_test_accuracy'] = summary.get('final_test_accuracy', 0)
        stats['summary_total_training_time'] = summary.get('total_training_time_seconds', 0)

    return stats


def create_output_directory(json_path: str, output_root: str = None) -> str:
    """涓哄疄楠屽垱寤鸿緭鍑虹洰褰?""
    if output_root is None:
        output_root = os.path.dirname(os.path.abspath(__file__))

    # 浣跨敤JSON鏂囦欢鍚嶏紙涓嶅甫鎵╁睍鍚嶏級浣滀负鐩綍鍚?
    json_name = os.path.splitext(os.path.basename(json_path))[0]
    output_dir = os.path.join(output_root, f"plots_{json_name}")

    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def plot_training_loss(epoch_data: Dict[str, List[float]], stats: Dict[str, Any],
                       output_dir: str, exp_name: str = "") -> Optional[str]:
    """缁樺埗璁粌鎹熷け鏇茬嚎"""
    if not MATPLOTLIB_AVAILABLE:
        return None

    epochs = epoch_data['epochs']
    train_loss = epoch_data['train_loss']
    test_loss = epoch_data['test_loss']

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, train_loss, 'b-o', label='璁粌鎹熷け', linewidth=2, markersize=6)
    ax.plot(epochs, test_loss, 'r-s', label='娴嬭瘯鎹熷け', linewidth=2, markersize=6)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('鎹熷け', fontsize=12)
    title = f'璁粌涓庢祴璇曟崯澶辨洸绾?
    if exp_name:
        title = f'{exp_name} - {title}'
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')

    # 娣诲姞缁熻淇℃伅鏂囨湰
    stats_text = f"鏈€缁堣缁冩崯澶? {stats['final_train_loss']:.4f}\n鏈€缁堟祴璇曟崯澶? {stats['final_test_loss']:.4f}"
    ax.text(0.02, 0.98, stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'training_loss.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    return output_path


def plot_accuracy(epoch_data: Dict[str, List[float]], stats: Dict[str, Any],
                  output_dir: str, exp_name: str = "") -> Optional[str]:
    """缁樺埗鍑嗙‘鐜囨洸绾?""
    if not MATPLOTLIB_AVAILABLE:
        return None

    epochs = epoch_data['epochs']
    train_acc = epoch_data['train_accuracy']
    test_acc = epoch_data['test_accuracy']

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, train_acc, 'b-o', label='璁粌鍑嗙‘鐜?, linewidth=2, markersize=6)
    ax.plot(epochs, test_acc, 'r-s', label='娴嬭瘯鍑嗙‘鐜?, linewidth=2, markersize=6)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('鍑嗙‘鐜?, fontsize=12)
    title = f'璁粌涓庢祴璇曞噯纭巼鏇茬嚎'
    if exp_name:
        title = f'{exp_name} - {title}'
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    ax.set_ylim([0, 1.0])  # 鍑嗙‘鐜囦粠0鍒?.0

    # 娣诲姞缁熻淇℃伅鏂囨湰
    stats_text = f"鏈€缁堣缁冨噯纭巼: {stats['final_train_accuracy']:.4f}\n鏈€缁堟祴璇曞噯纭巼: {stats['final_test_accuracy']:.4f}\n鏈€浣虫祴璇曞噯纭巼: {stats['best_test_accuracy']:.4f}"
    ax.text(0.02, 0.02, stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='bottom',
            horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'accuracy.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    return output_path


def plot_inference_time(epoch_data: Dict[str, List[float]], stats: Dict[str, Any],
                        output_dir: str, exp_name: str = "") -> Optional[str]:
    """缁樺埗鎺ㄧ悊鏃堕棿鏇茬嚎"""
    if not MATPLOTLIB_AVAILABLE:
        return None

    epochs = epoch_data['epochs']
    inference_time = epoch_data['test_inference_time']

    if not any(inference_time):  # 濡傛灉娌℃湁鎺ㄧ悊鏃堕棿鏁版嵁
        return None

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, inference_time, 'g-^', linewidth=2, markersize=6)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('鎺ㄧ悊鏃堕棿 (绉?', fontsize=12)
    title = f'娴嬭瘯闆嗘帹鐞嗘椂闂?
    if exp_name:
        title = f'{exp_name} - {title}'
    ax.grid(True, alpha=0.3)

    # 娣诲姞骞冲潎绾?
    avg_time = stats['avg_inference_time']
    ax.axhline(y=avg_time, color='r', linestyle='--', alpha=0.7, label=f'骞冲潎: {avg_time:.3f}s')
    ax.legend(loc='best')

    # 娣诲姞缁熻淇℃伅鏂囨湰
    stats_text = f"骞冲潎鎺ㄧ悊鏃堕棿: {avg_time:.3f}绉?
    ax.text(0.02, 0.98, stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'inference_time.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    return output_path


def plot_epoch_time(epoch_data: Dict[str, List[float]], stats: Dict[str, Any],
                    output_dir: str, exp_name: str = "") -> Optional[str]:
    """缁樺埗姣忎釜epoch鐨勮缁冩椂闂?""
    if not MATPLOTLIB_AVAILABLE:
        return None

    epochs = epoch_data['epochs']
    epoch_time = epoch_data['epoch_time']

    if not any(epoch_time):  # 濡傛灉娌℃湁epoch鏃堕棿鏁版嵁
        return None

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, epoch_time, 'm-D', linewidth=2, markersize=6)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Epoch鏃堕棿 (绉?', fontsize=12)
    title = f'姣忎釜Epoch鐨勮缁冩椂闂?
    if exp_name:
        title = f'{exp_name} - {title}'
    ax.grid(True, alpha=0.3)

    # 娣诲姞骞冲潎绾?
    avg_time = stats['avg_epoch_time']
    ax.axhline(y=avg_time, color='r', linestyle='--', alpha=0.7, label=f'骞冲潎: {avg_time:.3f}s')
    ax.legend(loc='best')

    # 娣诲姞缁熻淇℃伅鏂囨湰
    stats_text = f"骞冲潎epoch鏃堕棿: {avg_time:.3f}绉抃n鎬昏缁冩椂闂? {stats['total_training_time']:.1f}绉?
    ax.text(0.02, 0.98, stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'epoch_time.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    return output_path


def plot_learning_rate(epoch_data: Dict[str, List[float]], stats: Dict[str, Any],
                       output_dir: str, exp_name: str = "") -> Optional[str]:
    """缁樺埗瀛︿範鐜囧彉鍖栨洸绾?""
    if not MATPLOTLIB_AVAILABLE:
        return None

    epochs = epoch_data['epochs']
    learning_rates = epoch_data['learning_rate']

    if not any(learning_rates):  # 濡傛灉娌℃湁瀛︿範鐜囨暟鎹?
        return None

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, learning_rates, 'c-*', linewidth=2, markersize=8)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('瀛︿範鐜?, fontsize=12)
    title = f'瀛︿範鐜囧彉鍖?
    if exp_name:
        title = f'{exp_name} - {title}'
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')  # 瀛︿範鐜囬€氬父鐢ㄥ鏁板埢搴︽樉绀?

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'learning_rate.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    return output_path


def save_statistics(stats: Dict[str, Any], output_dir: str, exp_name: str = ""):
    """淇濆瓨缁熻淇℃伅鍒版枃鏈枃浠?""
    output_path = os.path.join(output_dir, 'statistics.txt')

    with open(output_path, 'w', encoding='utf-8') as f:
        if exp_name:
            f.write(f"瀹為獙: {exp_name}\n")
            f.write("=" * 50 + "\n")

        f.write("璁粌缁熻鎽樿\n")
        f.write("=" * 50 + "\n\n")

        f.write("鍑嗙‘鐜囩粺璁?\n")
        f.write(f"  鏈€缁堣缁冨噯纭巼: {stats['final_train_accuracy']:.4f}\n")
        f.write(f"  鏈€缁堟祴璇曞噯纭巼: {stats['final_test_accuracy']:.4f}\n")
        f.write(f"  鏈€浣宠缁冨噯纭巼: {stats['best_train_accuracy']:.4f}\n")
        f.write(f"  鏈€浣虫祴璇曞噯纭巼: {stats['best_test_accuracy']:.4f}\n")
        f.write(f"  骞冲潎璁粌鍑嗙‘鐜? {stats['avg_train_accuracy']:.4f}\n")
        f.write(f"  骞冲潎娴嬭瘯鍑嗙‘鐜? {stats['avg_test_accuracy']:.4f}\n\n")

        f.write("鎹熷け缁熻:\n")
        f.write(f"  鏈€缁堣缁冩崯澶? {stats['final_train_loss']:.4f}\n")
        f.write(f"  鏈€缁堟祴璇曟崯澶? {stats['final_test_loss']:.4f}\n")
        f.write(f"  鏈€灏忚缁冩崯澶? {stats['min_train_loss']:.4f}\n")
        f.write(f"  鏈€灏忔祴璇曟崯澶? {stats['min_test_loss']:.4f}\n")
        f.write(f"  骞冲潎璁粌鎹熷け: {stats['avg_train_loss']:.4f}\n")
        f.write(f"  骞冲潎娴嬭瘯鎹熷け: {stats['avg_test_loss']:.4f}\n\n")

        f.write("鏃堕棿缁熻:\n")
        f.write(f"  鎬昏缁冩椂闂? {stats['total_training_time']:.1f} 绉抃n")
        f.write(f"  骞冲潎epoch鏃堕棿: {stats['avg_epoch_time']:.3f} 绉抃n")
        f.write(f"  骞冲潎鎺ㄧ悊鏃堕棿: {stats['avg_inference_time']:.3f} 绉抃n")
        if stats['avg_inference_time_per_sample'] > 0:
            f.write(f"  骞冲潎鍗曟牱鏈帹鐞嗘椂闂? {stats['avg_inference_time_per_sample']:.3f} 姣\n")

        # 濡傛灉summary涓湁棰濆淇℃伅锛屼篃鏄剧ず
        if 'summary_best_test_accuracy' in stats:
            f.write("\n鍘熷summary淇℃伅:\n")
            f.write(f"  鏈€浣虫祴璇曞噯纭巼: {stats['summary_best_test_accuracy']:.4f}\n")
            f.write(f"  鏈€缁堟祴璇曞噯纭巼: {stats['summary_final_test_accuracy']:.4f}\n")
            f.write(f"  鎬昏缁冩椂闂? {stats['summary_total_training_time']:.1f} 绉抃n")

    return output_path


def process_single_file(json_path: str, output_root: str = None, exp_name: str = None) -> Dict[str, Any]:
    """澶勭悊鍗曚釜JSON鏂囦欢骞剁敓鎴愬浘琛?""
    print(f"\n澶勭悊鏂囦欢: {json_path}")

    try:
        # 鍔犺浇鏁版嵁
        history_data = load_training_history(json_path)
        epoch_data = extract_epoch_data(history_data)

        # 鑾峰彇瀹為獙鍚嶇О
        if exp_name is None:
            exp_name = history_data.get('experiment', '')
            if not exp_name:
                # 灏濊瘯浠巑odel鍚嶇О鑾峰彇
                exp_name = history_data.get('model', {}).get('name', '')
                if not exp_name:
                    # 浣跨敤鏂囦欢鍚?
                    exp_name = os.path.splitext(os.path.basename(json_path))[0]

        # 璁＄畻缁熻淇℃伅
        summary = history_data.get('summary', {})
        stats = calculate_statistics(epoch_data, summary)

        # 鍒涘缓杈撳嚭鐩綍
        output_dir = create_output_directory(json_path, output_root)

        print(f"  杈撳嚭鐩綍: {output_dir}")
        print(f"  瀹為獙鍚嶇О: {exp_name}")
        print(f"  鍏?{len(epoch_data['epochs'])} 涓猠poch")

        # 鐢熸垚鍥捐〃
        generated_files = []

        if MATPLOTLIB_AVAILABLE:
            # 閰嶇疆matplotlib
            configure_matplotlib_for_chinese()

            # 鐢熸垚鍚勪釜鍥捐〃
            print("  鐢熸垚鍥捐〃...")

            loss_path = plot_training_loss(epoch_data, stats, output_dir, exp_name)
            if loss_path:
                generated_files.append(('璁粌鎹熷け鏇茬嚎', loss_path))

            acc_path = plot_accuracy(epoch_data, stats, output_dir, exp_name)
            if acc_path:
                generated_files.append(('鍑嗙‘鐜囨洸绾?, acc_path))

            inf_time_path = plot_inference_time(epoch_data, stats, output_dir, exp_name)
            if inf_time_path:
                generated_files.append(('鎺ㄧ悊鏃堕棿', inf_time_path))

            epoch_time_path = plot_epoch_time(epoch_data, stats, output_dir, exp_name)
            if epoch_time_path:
                generated_files.append(('Epoch鏃堕棿', epoch_time_path))

            lr_path = plot_learning_rate(epoch_data, stats, output_dir, exp_name)
            if lr_path:
                generated_files.append(('瀛︿範鐜囧彉鍖?, lr_path))
        else:
            print("  璀﹀憡: matplotlib涓嶅彲鐢紝璺宠繃鍥捐〃鐢熸垚")

        # 淇濆瓨缁熻淇℃伅
        stats_path = save_statistics(stats, output_dir, exp_name)
        generated_files.append(('缁熻淇℃伅', stats_path))

        # 鎵撳嵃鐢熸垚鐨勫浘琛?
        print(f"  鐢熸垚鐨勬枃浠?")
        for name, path in generated_files:
            print(f"    - {name}: {os.path.basename(path)}")

        return {
            'success': True,
            'experiment': exp_name,
            'epochs': len(epoch_data['epochs']),
            'output_dir': output_dir,
            'generated_files': generated_files,
            'stats': stats
        }

    except Exception as e:
        print(f"  閿欒澶勭悊鏂囦欢 {json_path}: {e}")
        import traceback
        traceback.print_exc()
        return {
            'success': False,
            'error': str(e)
        }


def find_history_files(directory: str, pattern: str = "*history*.json") -> List[str]:
    """鏌ユ壘鐩綍涓殑鍘嗗彶鏂囦欢"""
    history_files = []

    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith('.json') and 'history' in file.lower():
                # 涔熷尮閰嶅寘鍚玥istory鐨凧SON鏂囦欢
                history_files.append(os.path.join(root, file))

    # 濡傛灉娌℃湁鎵惧埌锛屽皾璇曟洿瀹芥澗鐨勫尮閰?
    if not history_files:
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.lower().endswith('.json'):
                    history_files.append(os.path.join(root, file))

    return sorted(history_files)


def main():
    """涓诲嚱鏁?""
    parser = argparse.ArgumentParser(description='璁粌鍘嗗彶鏁版嵁鍙鍖栬剼鏈?)
    parser.add_argument('input', nargs='?', help='杈撳叆JSON鏂囦欢璺緞鎴栫洰褰?)
    parser.add_argument('-o', '--output', help='杈撳嚭鐩綍鏍硅矾寰?)
    parser.add_argument('-n', '--name', help='瀹為獙鍚嶇О锛堣鐩栬嚜鍔ㄦ娴嬶級')
    parser.add_argument('-r', '--recursive', action='store_true', help='閫掑綊鏌ユ壘鍘嗗彶鏂囦欢')

    args = parser.parse_args()

    # 濡傛灉娌℃湁鎻愪緵杈撳叆锛屼娇鐢ㄥ綋鍓嶇洰褰?
    if args.input is None:
        input_path = os.getcwd()
    else:
        input_path = args.input

    print("=" * 60)
    print("璁粌鍘嗗彶鏁版嵁鍙鍖栬剼鏈?)
    print("=" * 60)

    # 纭畾瑕佸鐞嗙殑鏂囦欢鍒楄〃
    json_files = []

    if os.path.isfile(input_path):
        # 鍗曚釜鏂囦欢
        json_files = [input_path]
        print(f"澶勭悊鍗曚釜鏂囦欢: {input_path}")
    elif os.path.isdir(input_path):
        # 鐩綍锛屾煡鎵惧巻鍙叉枃浠?
        print(f"鍦ㄧ洰褰曚腑鏌ユ壘鍘嗗彶鏂囦欢: {input_path}")
        if args.recursive:
            json_files = find_history_files(input_path)
        else:
            # 鍙煡鎵惧綋鍓嶇洰褰?
            for file in os.listdir(input_path):
                if file.lower().endswith('.json') and 'history' in file.lower():
                    json_files.append(os.path.join(input_path, file))

        print(f"鎵惧埌 {len(json_files)} 涓巻鍙叉枃浠?)
    else:
        print(f"閿欒: 璺緞涓嶅瓨鍦? {input_path}")
        return 1

    if not json_files:
        print("鏈壘鍒癑SON鍘嗗彶鏂囦欢")
        # 灏濊瘯鍦╡xperiments鐩綍涓煡鎵?
        print("灏濊瘯鍦╡xperiments鐩綍涓煡鎵惧巻鍙叉枃浠?..")
        experiments_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'experiments')
        if os.path.exists(experiments_dir):
            json_files = find_history_files(experiments_dir)
            print(f"鍦╡xperiments鐩綍涓壘鍒?{len(json_files)} 涓巻鍙叉枃浠?)

            # 杩囨护鍙鐞咰IFAR10鐩稿叧鐨勫巻鍙叉枃浠讹紙閬垮厤澶勭悊澶鏂囦欢锛?
            if len(json_files) > 5:
                print(f"鎵惧埌 {len(json_files)} 涓枃浠讹紝鏁伴噺杈冨銆傞粯璁よ繃婊ゅ彧澶勭悊CIFAR10鐩稿叧鏂囦欢銆?)
                cifar10_files = [f for f in json_files if 'cifar10' in f.lower()]
                if cifar10_files:
                    print(f"杩囨护鍚庝繚鐣?{len(cifar10_files)} 涓狢IFAR10鐩稿叧鏂囦欢")
                    json_files = cifar10_files
                else:
                    print("璀﹀憡: 鏈壘鍒癈IFAR10鐩稿叧鏂囦欢锛屽皢澶勭悊鎵€鏈夋壘鍒扮殑鏂囦欢")

        if not json_files:
            print("閿欒: 鏈壘鍒癑SON鍘嗗彶鏂囦欢銆傝浣跨敤 -r 鏍囧織閫掑綊鏌ユ壘鎴栨寚瀹氬叿浣撴枃浠惰矾寰勩€?)
            return 1

    # 澶勭悊姣忎釜鏂囦欢
    results = []
    for json_file in json_files:
        result = process_single_file(json_file, args.output, args.name)
        results.append(result)

    # 姹囨€绘姤鍛?
    print("\n" + "=" * 60)
    print("澶勭悊瀹屾垚姹囨€?)
    print("=" * 60)

    successful = [r for r in results if r.get('success', False)]
    failed = [r for r in results if not r.get('success', False)]

    print(f"鎴愬姛澶勭悊: {len(successful)} 涓枃浠?)
    print(f"澶辫触: {len(failed)} 涓枃浠?)

    if successful:
        print("\n鎴愬姛澶勭悊鐨勫疄楠?")
        for result in successful:
            print(f"  - {result['experiment']}: {result['epochs']} epochs, 杈撳嚭鐩綍: {result['output_dir']}")

    if failed:
        print("\n澶辫触鐨勬枃浠?")
        for result in failed:
            print(f"  - 閿欒: {result.get('error', '鏈煡閿欒')}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
