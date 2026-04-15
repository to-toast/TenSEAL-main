#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
缁樺埗 尾 鍙傛暟鏁忔劅鎬ф姌绾垮浘
鏄剧ず涓嶅悓 尾 鍊煎鏄庢枃鍑嗙‘鐜囥€佸姞瀵嗗噯纭巼銆佽宸寚鏍囩殑褰卞搷
"""

import json
import matplotlib.pyplot as plt
import numpy as np

def configure_matplotlib_for_chinese():
    """閰嶇疆matplotlib鏀寔涓枃瀛楃"""
    plt.rcParams['axes.unicode_minus'] = False
    chinese_fonts = [
        'Microsoft YaHei', 'SimHei', 'SimSun', 'FangSong', 'KaiTi',
        'NSimSun', 'STSong', 'STHeiti', 'STKaiti', 'Apple LiGothic',
        'Apple LiSung', 'WenQuanYi Zen Hei', 'WenQuanYi Micro Hei',
        'DejaVu Sans', 'Arial Unicode MS'
    ]
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = chinese_fonts
    plt.rcParams['font.size'] = 10

def load_beta_data(plain_json_path, ckks_json_path):
    """鍔犺浇 尾 鍙傛暟鏁忔劅鎬ф暟鎹?""
    with open(plain_json_path, 'r', encoding='utf-8') as f:
        plain_data = json.load(f)

    with open(ckks_json_path, 'r', encoding='utf-8') as f:
        ckks_data = json.load(f)

    # 鎸?beta 鍊兼帓搴?
    plain_data.sort(key=lambda x: x['beta'])
    ckks_data.sort(key=lambda x: x['beta'])

    # 鎻愬彇鏁版嵁
    betas = []
    plain_accuracies = []
    plain_losses = []

    ckks_accuracies = []
    prediction_match_rates = []
    within_tolerance_rates = []
    avg_rmses = []
    avg_max_abs_diffs = []
    avg_mean_abs_diffs = []
    avg_pipeline_times = []

    for plain_item, ckks_item in zip(plain_data, ckks_data):
        # 纭繚 beta 鍊煎尮閰?
        assert abs(plain_item['beta'] - ckks_item['beta']) < 0.001

        betas.append(plain_item['beta'])
        plain_accuracies.append(plain_item['best_test_accuracy'])
        plain_losses.append(plain_item['final_test_loss'])

        ckks_accuracies.append(ckks_item['encrypted_accuracy'])
        prediction_match_rates.append(ckks_item['prediction_match_rate'])
        within_tolerance_rates.append(ckks_item['within_tolerance_rate'])
        avg_rmses.append(ckks_item['avg_rmse'])
        avg_max_abs_diffs.append(ckks_item['avg_max_abs_diff'])
        avg_mean_abs_diffs.append(ckks_item['avg_mean_abs_diff'])
        avg_pipeline_times.append(ckks_item['avg_pipeline_time_per_sample_seconds'])

    return {
        'betas': betas,
        'plain_accuracies': plain_accuracies,
        'plain_losses': plain_losses,
        'ckks_accuracies': ckks_accuracies,
        'prediction_match_rates': prediction_match_rates,
        'within_tolerance_rates': within_tolerance_rates,
        'avg_rmses': avg_rmses,
        'avg_max_abs_diffs': avg_max_abs_diffs,
        'avg_mean_abs_diffs': avg_mean_abs_diffs,
        'avg_pipeline_times': avg_pipeline_times
    }

def create_beta_sensitivity_plots(data, output_path='beta_sensitivity_analysis.png'):
    """鍒涘缓 尾 鍙傛暟鏁忔劅鎬ф姌绾垮浘"""

    betas = data['betas']

    # 鍒涘缓鍖呭惈澶氫釜瀛愬浘鐨勫ぇ鍥?
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    # 1. 鍑嗙‘鐜囧姣旓紙鏄庢枃 vs 鍔犲瘑锛?
    ax1 = axes[0, 0]
    ax1.plot(betas, data['plain_accuracies'], 'b-o', linewidth=2, markersize=8, label='鏄庢枃鍑嗙‘鐜?)
    ax1.plot(betas, data['ckks_accuracies'], 'r-s', linewidth=2, markersize=8, label='鍔犲瘑鍑嗙‘鐜?)
    ax1.set_xlabel('尾 鍙傛暟鍊?, fontsize=11)
    ax1.set_ylabel('鍑嗙‘鐜?, fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best')
    ax1.set_ylim([0.97, 1.01])

    # 鍦ㄦ暟鎹偣涓婃爣娉ㄦ暟鍊?
    for i, (plain_acc, ckks_acc) in enumerate(zip(data['plain_accuracies'], data['ckks_accuracies'])):
        ax1.annotate(f'{plain_acc:.3f}', (betas[i], plain_acc),
                    textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9)
        ax1.annotate(f'{ckks_acc:.3f}', (betas[i], ckks_acc),
                    textcoords="offset points", xytext=(0, -15), ha='center', fontsize=9)

    # 2. 棰勬祴涓€鑷存€т笌瀹瑰樊鍐呮瘮渚?
    ax2 = axes[0, 1]
    ax2.plot(betas, data['prediction_match_rates'], 'g-^', linewidth=2, markersize=8, label='棰勬祴涓€鑷寸巼')
    ax2.plot(betas, data['within_tolerance_rates'], 'm-D', linewidth=2, markersize=8, label='瀹瑰樊鍐呮瘮渚?)
    ax2.set_xlabel('尾 鍙傛暟鍊?, fontsize=11)
    ax2.set_ylabel('姣斾緥', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best')
    ax2.set_ylim([0.95, 1.01])

    # 3. 璇樊鎸囨爣锛圧MSE锛?
    ax3 = axes[0, 2]
    ax3.plot(betas, data['avg_rmses'], 'c-o', linewidth=2, markersize=8, label='骞冲潎 RMSE')
    ax3.set_xlabel('尾 鍙傛暟鍊?, fontsize=11)
    ax3.set_ylabel('RMSE', fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='best')

    # 鍦ㄦ暟鎹偣涓婃爣娉ㄦ暟鍊?
    for i, rmse in enumerate(data['avg_rmses']):
        ax3.annotate(f'{rmse:.4f}', (betas[i], rmse),
                    textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9)

    # 4. 鏈€澶х粷瀵硅宸笌骞冲潎缁濆璇樊
    ax4 = axes[1, 0]
    ax4.plot(betas, data['avg_max_abs_diffs'], 'o-', color='orange', linewidth=2, markersize=8, label='鏈€澶х粷瀵硅宸?)
    ax4.plot(betas, data['avg_mean_abs_diffs'], 's-', color='purple', linewidth=2, markersize=8, label='骞冲潎缁濆璇樊')
    ax4.set_xlabel('尾 鍙傛暟鍊?, fontsize=11)
    ax4.set_ylabel('缁濆璇樊', fontsize=11)
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc='best')

    # 5. 鏄庢枃鎹熷け鍑芥暟
    ax5 = axes[1, 1]
    ax5.plot(betas, data['plain_losses'], 'o-', color='brown', linewidth=2, markersize=8, label='娴嬭瘯鎹熷け')
    ax5.set_xlabel('尾 鍙傛暟鍊?, fontsize=11)
    ax5.set_ylabel('鎹熷け鍊?, fontsize=11)
    ax5.grid(True, alpha=0.3)
    ax5.legend(loc='best')

    # 鍦ㄦ暟鎹偣涓婃爣娉ㄦ暟鍊?
    for i, loss in enumerate(data['plain_losses']):
        ax5.annotate(f'{loss:.4f}', (betas[i], loss),
                    textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9)

    # 6. 鍔犲瘑鎺ㄧ悊鏃堕棿
    ax6 = axes[1, 2]
    ax6.plot(betas, data['avg_pipeline_times'], 'o-', color='darkgreen', linewidth=2, markersize=8)
    ax6.set_xlabel('尾 鍙傛暟鍊?, fontsize=11)
    ax6.set_ylabel('鏃堕棿 (绉?', fontsize=11)
    ax6.grid(True, alpha=0.3)

    # 鍦ㄦ暟鎹偣涓婃爣娉ㄦ暟鍊硷紙杞崲涓烘绉掞級
    for i, time_sec in enumerate(data['avg_pipeline_times']):
        time_ms = time_sec * 1000
        ax6.annotate(f'{time_ms:.1f}ms', (betas[i], time_sec),
                    textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9)

    plt.tight_layout()

    # 淇濆瓨鍥捐〃
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"尾 鍙傛暟鏁忔劅鎬у垎鏋愬浘宸蹭繚瀛? {output_path}")
    return output_path

def create_summary_table(data, output_path='beta_sensitivity_summary.png'):
    """鍒涘缓 尾 鍙傛暟鏁忔劅鎬ф眹鎬昏〃鏍?""

    betas = data['betas']

    # 鍑嗗琛ㄦ牸鏁版嵁
    table_data = []
    headers = ['尾', '鏄庢枃鍑嗙‘鐜?, '鍔犲瘑鍑嗙‘鐜?, '棰勬祴涓€鑷寸巼', '瀹瑰樊鍐呮瘮渚?, '骞冲潎 RMSE', '鎺ㄧ悊鏃堕棿 (ms)']

    for i, beta in enumerate(betas):
        row = [
            f'{beta:.2f}',
            f'{data["plain_accuracies"][i]:.4f}',
            f'{data["ckks_accuracies"][i]:.4f}',
            f'{data["prediction_match_rates"][i]:.4f}',
            f'{data["within_tolerance_rates"][i]:.4f}',
            f'{data["avg_rmses"][i]:.6f}',
            f'{data["avg_pipeline_times"][i]*1000:.1f}'
        ]
        table_data.append(row)

    # 鍒涘缓琛ㄦ牸鍥?
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')

    table = ax.table(
        cellText=table_data,
        colLabels=headers,
        cellLoc='center',
        loc='center',
        colWidths=[0.12, 0.14, 0.14, 0.14, 0.14, 0.16, 0.16]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2)

    # 璁剧疆琛ㄦ牸鏍峰紡
    for i in range(len(table_data) + 1):
        for j in range(len(headers)):
            cell = table[(i, j)]
            if i == 0:  # 琛ㄥご琛?
                cell.set_facecolor('#40466e')
                cell.set_text_props(weight='bold', color='white', fontsize=11)
            elif i % 2 == 1:  # 濂囨暟琛?
                cell.set_facecolor('#f5f5f5')
            else:  # 鍋舵暟琛?
                cell.set_facecolor('#e8e8e8')
    # 淇濆瓨琛ㄦ牸
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"尾 鍙傛暟鏁忔劅鎬ф眹鎬昏〃宸蹭繚瀛? {output_path}")
    return output_path

def main():
    """涓诲嚱鏁?""
    configure_matplotlib_for_chinese()

    print("=" * 60)
    print("鐢熸垚 尾 鍙傛暟鏁忔劅鎬ф姌绾垮浘")
    print("=" * 60)

    # 鏂囦欢璺緞
    plain_json_path = '_testChebBetaSensitivity/result/cheb_beta_sensitivity/plain_beta_summary.json'
    ckks_json_path = '_testChebBetaSensitivity/result/cheb_beta_sensitivity/ckks_beta_summary.json'

    try:
        # 鍔犺浇鏁版嵁
        print("鍔犺浇 尾 鍙傛暟鏁忔劅鎬ф暟鎹?..")
        data = load_beta_data(plain_json_path, ckks_json_path)
        print(f"鎴愬姛鍔犺浇 {len(data['betas'])} 涓?尾 鍙傛暟鐨勬暟鎹?)

        # 鍒涘缓鎶樼嚎鍥?
        print("鍒涘缓 尾 鍙傛暟鏁忔劅鎬ф姌绾垮浘...")
        plot_path = create_beta_sensitivity_plots(data, 'beta_sensitivity_plots.png')

        # 鍒涘缓姹囨€昏〃鏍?
        print("鍒涘缓 尾 鍙傛暟鏁忔劅鎬ф眹鎬昏〃鏍?..")
        table_path = create_summary_table(data, 'beta_sensitivity_summary_table.png')

        print(f"\n鐢熸垚鐨勬枃浠?")
        print(f"  - {plot_path}")
        print(f"  - {table_path}")
        print("\n瀹屾垚!")

    except FileNotFoundError as e:
        print(f"閿欒: {e}")
        print("璇风‘淇濇暟鎹枃浠跺瓨鍦?)
    except Exception as e:
        print(f"澶勭悊杩囩▼涓彂鐢熼敊璇? {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
