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


def im2col_input(image_chw, kernel_size: int = 4, stride: int = 2, padding: int = 1):
    channels = len(image_chw)
    height = len(image_chw[0])
    width = len(image_chw[0][0])
    padded_h = height + 2 * padding
    padded_w = width + 2 * padding
    out_h = (padded_h - kernel_size) // stride + 1
    out_w = (padded_w - kernel_size) // stride + 1
    columns = []
    for oy in range(out_h):
        for ox in range(out_w):
            for channel in range(channels):
                for ky in range(kernel_size):
                    for kx in range(kernel_size):
                        iy = oy * stride + ky - padding
                        ix = ox * stride + kx - padding
                        if 0 <= iy < height and 0 <= ix < width:
                            columns.append(float(image_chw[channel][iy][ix]))
                        else:
                            columns.append(0.0)
    return columns


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "result"
        / "exp01_cifar10_square_x1_openfhe_case.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "cpp" / "generated_square_x1_case.h",
    )
    parser.add_argument("--sample-local-index", type=int, default=0)
    args = parser.parse_args()

    payload = json.loads(args.case.read_text(encoding="utf-8"))
    state = payload["model"]["state_dict"]
    sample = payload["samples"][args.sample_local_index]
    conv_weight = state["conv1.weight"]
    conv_kernel_flat = []
    for out_channel in range(8):
        conv_kernel_flat.extend(flatten(conv_weight[out_channel]))

    fc1_weight = list(flatten(state["fc1.weight"]))
    fc2_weight = list(flatten(state["fc2.weight"]))
    im2col = im2col_input(sample["input_chw"])

    header = f"""#pragma once

#include <array>
#include <cstddef>

namespace square_x1_case {{

constexpr std::size_t kInputSlots = {len(im2col)};
constexpr std::size_t kWindows = 256;
constexpr std::size_t kWindowSize = 48;
constexpr std::size_t kConvOutChannels = 8;
constexpr std::size_t kConvActivations = 2048;
constexpr std::size_t kHiddenSize = 24;
constexpr std::size_t kLogits = 10;
constexpr int kDatasetIndex = {int(sample["dataset_index"])};
constexpr int kLabel = {int(sample["label"])};
constexpr int kPlainPrediction = {int(sample["plain_prediction"])};

inline const std::array<double, kInputSlots> kInputIm2col = {{
{fmt(im2col)}
}};

inline const std::array<double, kConvOutChannels * kWindowSize> kConv1Weight = {{
{fmt(conv_kernel_flat)}
}};

inline const std::array<double, kConvOutChannels> kConv1Bias = {{
{fmt(state["conv1.bias"])}
}};

inline const std::array<double, kHiddenSize * kConvActivations> kFc1Weight = {{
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

inline const std::array<double, kLogits> kExpectedLogits = {{
{fmt(sample["plain_logits"])}
}};

}}  // namespace square_x1_case
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(header, encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
