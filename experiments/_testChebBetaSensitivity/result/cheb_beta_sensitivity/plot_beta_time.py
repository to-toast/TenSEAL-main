#!/usr/bin/env python3
"""
Plot single-sample encrypted inference time vs beta.
"""
import json
import os
import matplotlib.pyplot as plt

def _disable_plot_annotations():
    from matplotlib import axes as _axes

    def _noop(*args, **kwargs):
        return None

    plt.text = _noop
    if hasattr(plt, "annotate"):
        plt.annotate = _noop
    _axes.Axes.text = _noop
    _axes.Axes.annotate = _noop


_disable_plot_annotations()
def main():
    # Path to JSON file
    json_path = os.path.join(os.path.dirname(__file__), 'ckks_beta_summary.json')

    # Load data
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Extract beta and pipeline time per sample (convert seconds to milliseconds)
    betas = []
    times_ms = []

    for entry in data:
        beta = entry['beta']
        # Use average pipeline time per sample (seconds)
        time_seconds = entry['avg_pipeline_time_per_sample_seconds']
        time_ms = time_seconds * 1000  # convert to milliseconds
        betas.append(beta)
        times_ms.append(time_ms)

    # Sort by beta (already sorted, but ensure)
    sorted_pairs = sorted(zip(betas, times_ms), key=lambda x: x[0])
    betas, times_ms = zip(*sorted_pairs)

    # Set Chinese font if available
    try:
        # Try to use system Chinese font (SimHei for Windows, STHeiti for macOS, or fallback)
        import matplotlib
        # Check platform and set appropriate Chinese font
        import platform
        if platform.system() == 'Windows':
            matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        elif platform.system() == 'Darwin':  # macOS
            matplotlib.rcParams['font.sans-serif'] = ['STHeiti', 'Apple LiGothic']
        else:  # Linux
            matplotlib.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False  # Fix minus sign display
    except ImportError:
        pass  # Use default font if matplotlib import fails

    # Create plot
    plt.figure(figsize=(8, 6))
    plt.plot(betas, times_ms, marker='o', linestyle='-', linewidth=2, markersize=8)
    plt.xlabel('Beta', fontsize=12)
    plt.ylabel('Single-sample inference time (ms)', fontsize=12)
    plt.grid(True, alpha=0.3)

    # Adjust layout
    plt.tight_layout()

    # Save figure
    output_path = os.path.join(os.path.dirname(__file__), 'beta_vs_inference_time.png')
    plt.savefig(output_path, dpi=300)
    print(f"Plot saved to: {output_path}")

    # Show plot (if running interactively)
    # plt.show()

if __name__ == '__main__':
    main()




