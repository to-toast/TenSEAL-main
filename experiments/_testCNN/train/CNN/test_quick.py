#!/usr/bin/env python3
"""
快速测试脚本：验证修复后的model-C.py
"""
import sys
import os
import importlib.util

# 动态导入model-C.py
file_path = os.path.join(os.path.dirname(__file__), "model-C.py")
module_name = "model_C"

spec = importlib.util.spec_from_file_location(module_name, file_path)
module = importlib.util.module_from_spec(spec)
sys.modules[module_name] = module
spec.loader.exec_module(module)

CConfig = module.CConfig
run_c_group_experiment = module.run_c_group_experiment

def main():
    # 创建最小配置用于快速测试
    cfg = CConfig()
    cfg.num_test_samples = 2  # 仅2个样本
    cfg.sample_sizes = [2]    # 只测试2样本子集
    cfg.output_dir = "./C_test_quick"  # 临时目录
    cfg.evaluate_encrypted_subset = True
    cfg.generate_charts = False  # 禁用图表生成
    cfg.save_detail_json = False  # 不保存详细JSON

    print("快速测试：验证修复后的加密推理")
    print(f"B2检查点: {cfg.b2_checkpoint_path}")
    print(f"输出目录: {cfg.output_dir}")
    print(f"测试样本数: {cfg.num_test_samples}")

    try:
        result = run_c_group_experiment(cfg)
        print("\n✅ 测试成功！")
        print(f"单样本比较结果:")
        single = result.get("single_sample_comparison", {})
        print(f"  明文预测: {single.get('plaintext_prediction', 'N/A')}")
        print(f"  密文预测: {single.get('encrypted_prediction', 'N/A')}")
        print(f"  预测匹配: {single.get('prediction_match', 'N/A')}")
        print(f"  最大绝对误差: {single.get('max_abs_diff', 'N/A'):.6f}")

        if result.get("encrypted_subset_results"):
            overall = result["encrypted_subset_results"]["overall"]
            print(f"\n总体结果 (n={overall['num_samples']}):")
            print(f"  密文准确率: {overall['encrypted_accuracy']:.4%}")
            print(f"  预测匹配率: {overall['prediction_match_rate']:.4%}")
            print(f"  平均推理时间: {overall['avg_inference_time_per_sample_seconds']:.6f}s")

        # 清理临时目录
        import shutil
        if os.path.exists(cfg.output_dir):
            shutil.rmtree(cfg.output_dir)
            print(f"\n已清理临时目录: {cfg.output_dir}")

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()