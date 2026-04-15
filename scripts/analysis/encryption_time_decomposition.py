#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
鐢熸垚瀵嗘枃鎺ㄧ悊鑰楁椂鍒嗚В鍫嗗彔鏌辩姸鍥?
鏄剧ず涓嶅悓 尾 鍙傛暟涓嬪姞瀵嗘帹鐞嗗悇闃舵鐨勬椂闂村垎瑙?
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
    plt.rcParams['font.size'] = 11

def load_encryption_time_data(json_path):
    """鍔犺浇鍔犲瘑鎺ㄧ悊鏃堕棿鏁版嵁"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 鎸?beta 鍊兼帓搴?
    data.sort(key=lambda x: x['beta'])

    # 鎻愬彇鏁版嵁
    betas = []
    encryption_times_ms = []
    conv_times_ms = []
    plain_times_ms = []
    total_times_ms = []
    accuracies = []

    for item in data:
        betas.append(item['beta'])
        enc_time_ms = item['avg_encryption_time_seconds'] * 1000
        conv_time_ms = item['avg_encrypted_conv_stage_time_seconds'] * 1000
        plain_time_ms = item['avg_post_conv_plain_stage_time_seconds'] * 1000
        total_time_ms = enc_time_ms + conv_time_ms + plain_time_ms

        encryption_times_ms.append(enc_time_ms)
        conv_times_ms.append(conv_time_ms)
        plain_times_ms.append(plain_time_ms)
        total_times_ms.append(total_time_ms)
        accuracies.append(item['encrypted_accuracy'])

    return {
        'betas': betas,
        'encryption_times_ms': encryption_times_ms,
        'conv_times_ms': conv_times_ms,
        'plain_times_ms': plain_times_ms,
        'total_times_ms': total_times_ms,
        'accuracies': accuracies
    }

def create_stacked_bar_chart(data, output_path='encryption_time_stacked_bar.png'):
    """鍒涘缓鍫嗗彔鏌辩姸鍥?""

    betas = data['betas']
    encryption_times = data['encryption_times_ms']
    conv_times = data['conv_times_ms']
    plain_times = data['plain_times_ms']
    total_times = data['total_times_ms']
    accuracies = data['accuracies']

    # 鍒涘缓鍥捐〃
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), gridspec_kw={'height_ratios': [3, 1]})

    # 鍫嗗彔鏌辩姸鍥?
    bar_width = 0.7
    x_pos = np.arange(len(betas))

    # 缁樺埗鍫嗗彔鏌辩姸鍥?
    bottom = np.zeros(len(betas))

    # 1. 鍔犲瘑鏃堕棿锛堝簳閮級
    bars1 = ax1.bar(x_pos, encryption_times, bar_width, label='鍔犲瘑鏃堕棿',
                   color='#FF6B6B', edgecolor='black', linewidth=1)
    bottom += encryption_times

    # 2. 鍔犲瘑鍗风Н璁＄畻鏃堕棿锛堜腑闂达級
    bars2 = ax1.bar(x_pos, conv_times, bar_width, label='鍔犲瘑鍗风Н璁＄畻',
                   color='#4ECDC4', edgecolor='black', linewidth=1, bottom=bottom)
    bottom += conv_times

    # 3. 鍚庣画鏄庢枃璁＄畻鏃堕棿锛堥《閮級
    bars3 = ax1.bar(x_pos, plain_times, bar_width, label='鍚庣画鏄庢枃璁＄畻',
                   color='#FFD166', edgecolor='black', linewidth=1, bottom=bottom)

    # 璁剧疆鏌辩姸鍥炬爣棰樺拰鏍囩
    ax1.set_xlabel('Chebyshev 尾 鍙傛暟鍊?, fontsize=14, fontweight='bold')
    ax1.set_ylabel('鏃堕棿 (姣)', fontsize=14, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f'尾={beta:.2f}\n鍑嗙‘鐜?{acc:.1%}' for beta, acc in zip(betas, accuracies)],
                       fontsize=11, fontweight='bold')

    # 娣诲姞缃戞牸
    ax1.yaxis.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

    # 鍦ㄦ煴瀛愪笂鏍囨敞鏁板€煎拰鐧惧垎姣?
    for i, (enc, conv, plain, total) in enumerate(zip(encryption_times, conv_times, plain_times, total_times)):
        # 鍦ㄦ€婚珮搴﹀鏍囨敞鎬绘椂闂?
        ax1.text(i, total + 1, f'{total:.1f}ms', ha='center', va='bottom',
                fontsize=10, fontweight='bold', color='darkblue')

        # 鍦ㄦ瘡娈典腑闂存爣娉ㄦ椂闂村拰鐧惧垎姣?
        if enc > 0:
            enc_pct = enc / total * 100
            ax1.text(i, enc/2, f'{enc:.1f}ms\n({enc_pct:.1f}%)',
                    ha='center', va='center', fontsize=9, fontweight='bold')

        conv_pct = conv / total * 100
        ax1.text(i, enc + conv/2, f'{conv:.1f}ms\n({conv_pct:.1f}%)',
                ha='center', va='center', fontsize=9, fontweight='bold')

        if plain > 0:
            plain_pct = plain / total * 100
            ax1.text(i, enc + conv + plain/2, f'{plain:.2f}ms\n({plain_pct:.1f}%)',
                    ha='center', va='center', fontsize=9, fontweight='bold')

    # 娣诲姞鍥句緥
    ax1.legend(loc='upper right', fontsize=12)

    # 娣诲姞缁熻鍒嗘瀽瀛愬浘
    # 璁＄畻骞冲潎鐧惧垎姣?
    avg_enc_pct = np.mean([enc/total*100 for enc, total in zip(encryption_times, total_times)])
    avg_conv_pct = np.mean([conv/total*100 for conv, total in zip(conv_times, total_times)])
    avg_plain_pct = np.mean([plain/total*100 for plain, total in zip(plain_times, total_times)])

    # 鍒涘缓鐧惧垎姣斿爢鍙犳煴鐘跺浘锛堝钩鍧囷級
    categories = ['鍔犲瘑鏃堕棿', '鍔犲瘑鍗风Н璁＄畻', '鍚庣画鏄庢枃璁＄畻']
    percentages = [avg_enc_pct, avg_conv_pct, avg_plain_pct]
    colors = ['#FF6B6B', '#4ECDC4', '#FFD166']

    bars_avg = ax2.bar(categories, percentages, color=colors, edgecolor='black', linewidth=1)

    ax2.set_ylabel('骞冲潎鍗犳瘮 (%)', fontsize=12, fontweight='bold')
    ax2.yaxis.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

    # 鍦ㄥ钩鍧囨煴瀛愪笂鏍囨敞鐧惧垎姣?
    for bar, pct in zip(bars_avg, percentages):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height/2,
                f'{pct:.1f}%', ha='center', va='center',
                fontsize=11, fontweight='bold', color='white')

    # 娣诲姞璇︾粏缁熻淇℃伅
    stats_text = (
        f'缁熻鍒嗘瀽:\n'
        f'鈥?鎬绘椂闂磋寖鍥? {min(total_times):.1f} - {max(total_times):.1f} ms\n'
        f'鈥?骞冲潎鎬绘椂闂? {np.mean(total_times):.1f} ms\n'
        f'鈥?涓昏鐡堕: 鍔犲瘑鍗风Н璁＄畻 ({avg_conv_pct:.1f}%)\n'
        f'鈥?尾鍙傛暟褰卞搷: 鏃堕棿鍙樺寲浠?{max(total_times)-min(total_times):.2f} ms ({((max(total_times)-min(total_times))/np.mean(total_times)*100):.1f}%)'
    )

    props = dict(boxstyle='round', facecolor='lightyellow', alpha=0.8, edgecolor='orange', linewidth=2)
    ax2.text(1.02, 0.98, stats_text, transform=ax2.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='left',
            bbox=props, fontfamily='monospace')

    plt.tight_layout()

    # 淇濆瓨鍥捐〃
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"瀵嗘枃鎺ㄧ悊鑰楁椂鍒嗚В鍫嗗彔鏌辩姸鍥惧凡淇濆瓨: {output_path}")
    return output_path

def create_horizontal_stacked_bar(data, output_path='encryption_time_horizontal_stacked.png'):
    """鍒涘缓姘村钩鍫嗗彔鏉″舰鍥?""

    betas = data['betas']
    encryption_times = data['encryption_times_ms']
    conv_times = data['conv_times_ms']
    plain_times = data['plain_times_ms']
    total_times = data['total_times_ms']
    accuracies = data['accuracies']

    # 鍒涘缓鍥捐〃
    fig, ax = plt.subplots(figsize=(14, 8))

    # 姘村钩鍫嗗彔鏉″舰鍥?
    y_pos = np.arange(len(betas))
    bar_height = 0.6

    # 缁樺埗姘村钩鍫嗗彔鏉″舰
    left = np.zeros(len(betas))

    # 1. 鍔犲瘑鏃堕棿锛堝乏渚э級
    bars1 = ax.barh(y_pos, encryption_times, bar_height, label='鍔犲瘑鏃堕棿',
                   color='#FF6B6B', edgecolor='black', linewidth=1, left=left)
    left += encryption_times

    # 2. 鍔犲瘑鍗风Н璁＄畻鏃堕棿锛堜腑闂达級
    bars2 = ax.barh(y_pos, conv_times, bar_height, label='鍔犲瘑鍗风Н璁＄畻',
                   color='#4ECDC4', edgecolor='black', linewidth=1, left=left)
    left += conv_times

    # 3. 鍚庣画鏄庢枃璁＄畻鏃堕棿锛堝彸渚э級
    bars3 = ax.barh(y_pos, plain_times, bar_height, label='鍚庣画鏄庢枃璁＄畻',
                   color='#FFD166', edgecolor='black', linewidth=1, left=left)

    # 璁剧疆鏉″舰鍥炬爣棰樺拰鏍囩
    ax.set_ylabel('Chebyshev 尾 鍙傛暟鍊?, fontsize=14, fontweight='bold')
    ax.set_xlabel('鏃堕棿 (姣)', fontsize=14, fontweight='bold')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f'尾={beta:.2f} (鍑嗙‘鐜?{acc:.1%})' for beta, acc in zip(betas, accuracies)],
                      fontsize=11)

    # 娣诲姞缃戞牸
    ax.xaxis.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

    # 鍦ㄦ潯褰笂鏍囨敞鏁板€煎拰鐧惧垎姣?
    for i, (enc, conv, plain, total) in enumerate(zip(encryption_times, conv_times, plain_times, total_times)):
        # 鍦ㄦ€婚暱搴﹀鏍囨敞鎬绘椂闂?
        ax.text(total + 2, i, f'{total:.1f}ms', ha='left', va='center',
                fontsize=10, fontweight='bold', color='darkblue')

        # 鍦ㄦ瘡娈典腑闂存爣娉ㄦ椂闂村拰鐧惧垎姣?
        if enc > 0:
            enc_pct = enc / total * 100
            ax.text(enc/2, i, f'{enc:.1f}ms\n({enc_pct:.1f}%)',
                    ha='center', va='center', fontsize=9, fontweight='bold')

        conv_pct = conv / total * 100
        ax.text(enc + conv/2, i, f'{conv:.1f}ms\n({conv_pct:.1f}%)',
                ha='center', va='center', fontsize=9, fontweight='bold')

        if plain > 0:
            plain_pct = plain / total * 100
            ax.text(enc + conv + plain/2, i, f'{plain:.2f}ms\n({plain_pct:.1f}%)',
                    ha='center', va='center', fontsize=9, fontweight='bold')

    # 娣诲姞鍥句緥
    ax.legend(loc='lower right', fontsize=12)

    plt.tight_layout()

    # 淇濆瓨鍥捐〃
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"姘村钩鍫嗗彔鏉″舰鍥惧凡淇濆瓨: {output_path}")
    return output_path

def main():
    """涓诲嚱鏁?""
    configure_matplotlib_for_chinese()

    print("=" * 60)
    print("鐢熸垚瀵嗘枃鎺ㄧ悊鑰楁椂鍒嗚В鍥?)
    print("=" * 60)

    # 鏂囦欢璺緞
    json_path = '_testChebBetaSensitivity/result/cheb_beta_sensitivity/ckks_beta_summary.json'

    try:
        # 鍔犺浇鏁版嵁
        print("鍔犺浇鍔犲瘑鎺ㄧ悊鏃堕棿鏁版嵁...")
        data = load_encryption_time_data(json_path)
        print(f"鎴愬姛鍔犺浇 {len(data['betas'])} 涓?尾 鍙傛暟鐨勬暟鎹?)

        # 鍒涘缓鍨傜洿鍫嗗彔鏌辩姸鍥?
        print("鍒涘缓鍨傜洿鍫嗗彔鏌辩姸鍥?..")
        vertical_path = create_stacked_bar_chart(data, 'encryption_time_stacked_bar.png')

        # 鍒涘缓姘村钩鍫嗗彔鏉″舰鍥?
        print("鍒涘缓姘村钩鍫嗗彔鏉″舰鍥?..")
        horizontal_path = create_horizontal_stacked_bar(data, 'encryption_time_horizontal_stacked.png')

        print(f"\n鐢熸垚鐨勬枃浠?")
        print(f"  - {vertical_path} (鍨傜洿鍫嗗彔鏌辩姸鍥?")
        print(f"  - {horizontal_path} (姘村钩鍫嗗彔鏉″舰鍥?")

        # 杈撳嚭璇︾粏鏁版嵁
        print("\n璇︾粏鏁版嵁:")
        print("尾鍙傛暟 | 鎬绘椂闂?ms) | 鍔犲瘑鏃堕棿(ms) | 鍔犲瘑鍗风Н(ms) | 鏄庢枃璁＄畻(ms) | 鍔犲瘑鏃堕棿鍗犳瘮 | 鍗风Н鏃堕棿鍗犳瘮 | 鏄庢枃鏃堕棿鍗犳瘮")
        print("-" * 110)
        for i, beta in enumerate(data['betas']):
            total = data['total_times_ms'][i]
            enc = data['encryption_times_ms'][i]
            conv = data['conv_times_ms'][i]
            plain = data['plain_times_ms'][i]
            enc_pct = enc / total * 100
            conv_pct = conv / total * 100
            plain_pct = plain / total * 100

            print(f"{beta:.2f} | "
                  f"{total:.2f} | "
                  f"{enc:.2f} | "
                  f"{conv:.2f} | "
                  f"{plain:.3f} | "
                  f"{enc_pct:.1f}% | "
                  f"{conv_pct:.1f}% | "
                  f"{plain_pct:.1f}%")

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
