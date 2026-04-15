#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
鐢熸垚鏂规瀵规瘮琛ㄦ牸鍥剧墖
妯悜鍒楀嚭鏂规锛岀旱鍚戝垪鍑烘寚鏍?
"""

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

def create_comparison_table():
    """鍒涘缓瀵规瘮琛ㄦ牸"""
    # 鏂规鍚嶇О锛堟í鍚戯級
    schemes = [
        'ReLU 鏄庢枃鍩虹嚎',
        '鐩存帴鏇挎崲澶辫触鏂规',
        'All-Square',
        '鍗曞嵎绉垎灞傛柟妗?,
        '鍙屽嵎绉渶缁堟柟妗?
    ]

    # 鎸囨爣鍚嶇О锛堢旱鍚戯級
    metrics = [
        '鏄庢枃鍑嗙‘鐜?,
        '鏄庡瘑鏂囬娴嬩竴鑷寸巼',
        '瀹瑰樊鍐呮瘮渚?,
        '骞冲潎 RMSE',
        '涔樻硶娣卞害',
        '鍗曟牱鏈帹鐞嗘椂闂?(ms)',
        '鏄惁鎴愬姛瀹屾垚 CKKS 璇勪及'
    ]

    # 鏁版嵁琛ㄦ牸锛氭瘡琛屽搴斾竴涓寚鏍囷紝姣忓垪瀵瑰簲涓€涓柟妗?
    # 浣跨敤瀛楃涓叉牸寮忎互渚垮寘鍚櫨鍒嗗彿鍜屽崟浣?
    data = [
        # ReLU 鏄庢枃鍩虹嚎
        ['0.982 (98.2%)', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', '鍚?],
        # 鐩存帴鏇挎崲澶辫触鏂规
        ['0.155 (15.5%)', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', '鍚?],
        # All-Square
        ['0.9804 (98.04%)', '1.0 (100%)', '0.34 (34%)', '0.1273', '~2', '119.1', '鏄?],
        # 鍗曞嵎绉垎灞傛柟妗?
        ['0.979 (97.9%)', '1.0 (100%)', '1.0 (100%)', '0.0155', '~2', '118.5', '鏄?],
        # 鍙屽嵎绉渶缁堟柟妗?
        ['0.9813 (98.13%)', '1.0 (100%)', '1.0 (100%)', '0.0213', '~3', '400.8', '鏄?]
    ]

    # 杞疆鏁版嵁锛氫娇姣忚瀵瑰簲涓€涓柟妗堬紝姣忓垪瀵瑰簲涓€涓寚鏍囷紙鏂逛究琛ㄦ牸鏄剧ず锛?
    # 浣嗘垜浠兂瑕佺旱鍚戞槸鎸囨爣锛屾í鍚戞槸鏂规锛屾墍浠?data 宸茬粡鏄瘡鍒楀搴斾竴涓柟妗?
    # 闇€瑕佽浆缃互鍖归厤琛ㄦ牸鏄剧ず锛氳=鎸囨爣锛屽垪=鏂规
    data_matrix = list(map(list, zip(*data)))  # 杞疆

    # 鍒涘缓鍥捐〃
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')

    # 鍒涘缓琛ㄦ牸
    table = ax.table(
        cellText=data_matrix,
        rowLabels=metrics,
        colLabels=schemes,
        cellLoc='center',
        loc='center',
        colWidths=[0.18] * len(schemes)
    )

    # 璁剧疆琛ㄦ牸鏍峰紡
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # 璁剧疆鍗曞厓鏍奸鑹插拰瀛椾綋
    for i in range(len(metrics) + 1):  # 琛屾暟锛堝寘鎷〃澶达級
        for j in range(len(schemes)):  # 鍒楁暟
            cell = table[(i, j)]
            if i == 0:  # 琛ㄥご琛?
                cell.set_facecolor('#40466e')
                cell.set_text_props(weight='bold', color='white', fontsize=11)
            elif i % 2 == 1:  # 濂囨暟琛?
                cell.set_facecolor('#f5f5f5')
            else:  # 鍋舵暟琛?
                cell.set_facecolor('#e8e8e8')

    # 璁剧疆鏍囬
    # 娣诲姞鑴氭敞
    footnote = (
        '娉細\n'
        '1. 鏄庢枃鍑嗙‘鐜囦负娴嬭瘯闆嗗噯纭巼锛堢櫨鍒嗘瘮锛塡n'
        '2. 鏄庡瘑鏂囬娴嬩竴鑷寸巼涓哄姞瀵嗛娴嬩笌鏄庢枃棰勬祴瀹屽叏涓€鑷寸殑姣斾緥\n'
        '3. 瀹瑰樊鍐呮瘮渚嬩负鍔犲瘑杈撳嚭涓庢槑鏂囪緭鍑哄樊寮傚皬浜?.2鐨勬瘮渚媆n'
        '4. 骞冲潎RMSE涓哄姞瀵嗚緭鍑轰笌鏄庢枃杈撳嚭涔嬮棿鐨勫潎鏂规牴璇樊\n'
        '5. 涔樻硶娣卞害涓鸿繎浼煎椤瑰紡鎵€闇€涔樻硶鎿嶄綔娆℃暟锛堜及绠楀€硷級\n'
        '6. 鍗曟牱鏈帹鐞嗘椂闂翠负鍔犲瘑鎺ㄧ悊鍗曟牱鏈钩鍧囨椂闂达紙姣锛夛紝鍓嶄袱涓柟妗堟湭杩涜鍔犲瘑璇勪及\n'
        '7. CKKS璇勪及鏄惁鎴愬姛瀹屾垚鏁翠釜娴嬭瘯闆嗗姞瀵嗘帹鐞?
    )
    plt.figtext(0.5, 0.02, footnote, ha='center', fontsize=9, wrap=True)

    # 淇濆瓨鍥捐〃
    output_path = 'scheme_comparison_table_v2.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"瀵规瘮琛ㄦ牸宸蹭繚瀛? {output_path}")
    return output_path

def create_detailed_table():
    """鍒涘缓璇︾粏鏁板€艰〃鏍硷紙鏃犳牸寮忓寲锛?""
    schemes = [
        'ReLU 鏄庢枃鍩虹嚎',
        '鐩存帴鏇挎崲澶辫触鏂规',
        'All-Square',
        '鍗曞嵎绉垎灞傛柟妗?,
        '鍙屽嵎绉渶缁堟柟妗?
    ]

    # 鍘熷鏁板€兼暟鎹紙鐢ㄤ簬鍒嗘瀽锛?
    raw_data = {
        'plaintext_accuracy': [0.982, 0.155, 0.9804, 0.979, 0.9813],
        'prediction_match_rate': [None, None, 1.0, 1.0, 1.0],
        'within_tolerance_rate': [None, None, 0.34, 1.0, 1.0],
        'avg_rmse': [None, None, 0.1273, 0.0155, 0.0213],
        'multiplicative_depth': [None, None, 2, 2, 3],  # 浼扮畻鍊?
        'encrypted_inference_time_ms': [None, None, 119.1, 118.5, 400.8],
        'plaintext_inference_time_ms': [0.296, 0.304, 0.298, 0.333, 0.332],  # 鏄庢枃鎺ㄧ悊鏃堕棿
        'ckks_success': [False, False, True, True, True]
    }

    # 鎵撳嵃璇︾粏鏁版嵁
    print("\n璇︾粏鏁板€兼暟鎹?")
    print("=" * 80)
    headers = ['鎸囨爣'] + schemes
    print(f"{'鎸囨爣':25s}", end="")
    for s in schemes:
        print(f"{s:>15}", end="")
    print()
    print("-" * (25 + 15 * len(schemes)))

    for metric, values in raw_data.items():
        print(f"{metric:25s}", end="")
        for v in values:
            if v is None:
                print(f"{'N/A':>15}", end="")
            elif isinstance(v, float):
                print(f"{v:>15.4f}", end="")
            elif isinstance(v, bool):
                print(f"{'鏄? if v else '鍚?:>15}", end="")
            else:
                print(f"{v:>15}", end="")
        print()

    return raw_data

def main():
    """涓诲嚱鏁?""
    configure_matplotlib_for_chinese()

    print("=" * 60)
    print("鐢熸垚鏂规瀵规瘮琛ㄦ牸")
    print("=" * 60)

    # 鍒涘缓鍙鍖栬〃鏍?
    table_path = create_comparison_table()

    # 杈撳嚭璇︾粏鏁版嵁
    raw_data = create_detailed_table()

    print(f"\n琛ㄦ牸鏂囦欢: {table_path}")
    print("瀹屾垚!")

if __name__ == "__main__":
    main()
