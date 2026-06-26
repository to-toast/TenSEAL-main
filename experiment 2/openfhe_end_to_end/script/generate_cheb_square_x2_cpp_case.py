from __future__ import annotations

import argparse
import json
from pathlib import Path

from generate_square_x2_cpp_case import flatten, fmt, write_if_changed, write_sample_data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "result"
        / "exp03_cifar10_cheb_square_x2_openfhe_case.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "cpp" / "generated_cheb_square_x2_case.h",
    )
    parser.add_argument(
        "--sample-data-output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "cpp" / "generated_cheb_square_x2_samples.txt",
    )
    parser.add_argument("--sample-local-index", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    args = parser.parse_args()

    payload = json.loads(args.case.read_text(encoding="utf-8"))
    state = payload["model"]["state_dict"]
    samples = payload["samples"][args.sample_local_index : args.sample_local_index + args.num_samples]
    if not samples:
        raise ValueError("No samples selected for generated Cheb+Square x2 case.")
    beta = float(payload["model"]["checkpoint_config"].get("cheb_beta", 0.60))

    conv1_weight = []
    for out_channel in range(8):
        conv1_weight.extend(flatten(state["conv1.weight"][out_channel]))

    conv2_weight = []
    for out_channel in range(16):
        conv2_weight.extend(flatten(state["conv2.weight"][out_channel]))

    conv2_target_slots = [(oy * 2) * 16 + (ox * 2) for oy in range(7) for ox in range(7)]

    header = f"""#pragma once

#include <array>
#include <cstddef>

namespace cheb_square_x2_case {{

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
constexpr double kChebBeta = {beta:.17g};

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
{fmt(flatten(state["fc1.weight"]))}
}};

inline const std::array<double, kHiddenSize> kFc1Bias = {{
{fmt(state["fc1.bias"])}
}};

inline const std::array<double, kLogits * kHiddenSize> kFc2Weight = {{
{fmt(flatten(state["fc2.weight"]))}
}};

inline const std::array<double, kLogits> kFc2Bias = {{
{fmt(state["fc2.bias"])}
}};

}}  // namespace cheb_square_x2_case
"""
    write_if_changed(args.output, header)
    write_sample_data(args.sample_data_output, samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
