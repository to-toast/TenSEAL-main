from __future__ import annotations

import argparse
import json
from pathlib import Path


def flatten(items):
    if isinstance(items, list):
        for item in items:
            yield from flatten(item)
    else:
        yield float(items)


def fmt(values) -> str:
    return ", ".join(f"{float(value):.17g}" for value in values)


def fmt_space(values) -> str:
    return " ".join(f"{float(value):.17g}" for value in values)


def conv1_im2col_offset_major(image_chw, kernel_size: int = 4, stride: int = 2, padding: int = 1):
    channels = len(image_chw)
    height = len(image_chw[0])
    width = len(image_chw[0][0])
    out_h = (height + 2 * padding - kernel_size) // stride + 1
    out_w = (width + 2 * padding - kernel_size) // stride + 1
    windows = out_h * out_w
    window_size = channels * kernel_size * kernel_size
    slots = [0.0 for _ in range(windows * window_size)]
    for oy in range(out_h):
        for ox in range(out_w):
            window = oy * out_w + ox
            offset = 0
            for channel in range(channels):
                for ky in range(kernel_size):
                    for kx in range(kernel_size):
                        iy = oy * stride + ky - padding
                        ix = ox * stride + kx - padding
                        if 0 <= iy < height and 0 <= ix < width:
                            slots[offset * windows + window] = float(image_chw[channel][iy][ix])
                        offset += 1
    return slots


def write_if_changed(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == content:
        print(f"Unchanged {path}")
        return
    path.write_text(content, encoding="utf-8")
    print(f"Wrote {path}")


def write_sample_data(path: Path, samples: list[dict]) -> None:
    lines = [str(len(samples))]
    for sample in samples:
        im2col = conv1_im2col_offset_major(sample["input_chw"])
        logits = [float(item) for item in sample["plain_logits"]]
        lines.append(f"{int(sample['dataset_index'])} {int(sample['label'])} {int(sample['plain_prediction'])}")
        lines.append(fmt_space(im2col))
        lines.append(fmt_space(logits))
    write_if_changed(path, "\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "result"
        / "exp02_cifar10_square_x2_openfhe_case.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "cpp" / "generated_square_x2_case.h",
    )
    parser.add_argument(
        "--sample-data-output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "cpp" / "generated_square_x2_samples.txt",
    )
    parser.add_argument("--sample-local-index", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    args = parser.parse_args()

    payload = json.loads(args.case.read_text(encoding="utf-8"))
    state = payload["model"]["state_dict"]
    samples = payload["samples"][args.sample_local_index : args.sample_local_index + args.num_samples]
    if not samples:
        raise ValueError("No samples selected for generated Square x2 case.")

    conv1_weight = []
    for out_channel in range(8):
        conv1_weight.extend(flatten(state["conv1.weight"][out_channel]))

    conv2_weight = []
    for out_channel in range(16):
        conv2_weight.extend(flatten(state["conv2.weight"][out_channel]))

    fc1_weight = list(flatten(state["fc1.weight"]))
    fc2_weight = list(flatten(state["fc2.weight"]))

    conv2_target_slots = []
    for oy in range(7):
        for ox in range(7):
            conv2_target_slots.append((oy * 2) * 16 + (ox * 2))

    header = f"""#pragma once

#include <array>
#include <cstddef>

namespace square_x2_case {{

constexpr std::size_t kBatchSize = 16384;
constexpr std::size_t kConv1Windows = 256;
constexpr std::size_t kConv1WindowSize = 48;
constexpr std::size_t kConv1OutChannels = 8;
constexpr std::size_t kConv1Activations = 2048;
constexpr std::size_t kConv2Windows = 49;
constexpr std::size_t kConv2Kernel = 5;
constexpr std::size_t kConv2OutChannels = 16;
constexpr std::size_t kConv2Activations = 784;
constexpr std::size_t kHiddenSize = 64;
constexpr std::size_t kLogits = 10;

inline const std::array<double, kConv1OutChannels * kConv1WindowSize> kConv1Weight = {{
{fmt(conv1_weight)}
}};

inline const std::array<double, kConv1OutChannels> kConv1Bias = {{
{fmt(state["conv1.bias"])}
}};

inline const std::array<double, kConv2OutChannels * kConv1OutChannels * kConv2Kernel * kConv2Kernel> kConv2Weight = {{
{fmt(conv2_weight)}
}};

inline const std::array<double, kConv2OutChannels> kConv2Bias = {{
{fmt(state["conv2.bias"])}
}};

inline const std::array<std::size_t, kConv2Windows> kConv2TargetSlots = {{
{", ".join(str(item) for item in conv2_target_slots)}
}};

inline const std::array<double, kHiddenSize * kConv2Activations> kFc1Weight = {{
{fmt(fc1_weight)}
}};

inline const std::array<double, kHiddenSize> kFc1Bias = {{
{fmt(state["fc1.bias"])}
}};

inline const std::array<double, kLogits * kHiddenSize> kFc2Weight = {{
{fmt(fc2_weight)}
}};

inline const std::array<double, kLogits> kFc2Bias = {{
{fmt(state["fc2.bias"])}
}};

}}  // namespace square_x2_case
"""
    write_if_changed(args.output, header)
    write_sample_data(args.sample_data_output, samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
