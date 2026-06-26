from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

try:
    import tenseal as ts
except Exception:
    ts = None


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2430, 0.2610)


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def result_root() -> Path:
    return experiment_root() / "end_to_end_encrypted_inference" / "result"


@dataclass
class ModelSpec:
    experiment_name: str
    module_dir: str
    model_class: str
    checkpoint_path: str
    result_prefix: str
    label: str


@dataclass
class EvalConfig:
    seed: int = 42
    data_root: str = str(experiment_root() / "dataset" / "cifar10")
    output_dir: str = str(result_root())
    sample_indices_path: str = str(
        experiment_root()
        / "encrypted_inference"
        / "result"
        / "fixed_sample_indices_1000_stratified_seed42.json"
    )
    device: str = "cpu"
    num_workers: int = 0
    test_batch_size: int = 1
    num_test_samples: int = 30
    tolerance: float = 0.2
    models: list[str] = field(
        default_factory=lambda: [
            "exp01_cifar10_square_x1",
            "exp02_cifar10_square_x2",
            "exp03_cifar10_cheb_square_x2",
        ]
    )
    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: list[int] = field(default_factory=lambda: [31, 26, 26, 26, 26, 26, 26, 31])
    bits_scale: int = 26


MODEL_SPECS: dict[str, ModelSpec] = {
    "exp01_cifar10_square_x1": ModelSpec(
        experiment_name="exp01_cifar10_square_x1",
        module_dir=str(experiment_root() / "plaintext_training" / "square_x1" / "script"),
        model_class="CIFAR10SquareX1CNN",
        checkpoint_path=str(experiment_root() / "plaintext_training" / "square_x1" / "result" / "best.pt"),
        result_prefix="exp01_cifar10_square_x1",
        label="Square x1",
    ),
    "exp02_cifar10_square_x2": ModelSpec(
        experiment_name="exp02_cifar10_square_x2",
        module_dir=str(experiment_root() / "plaintext_training" / "square_x2" / "script"),
        model_class="CIFAR10SquareX2CNN",
        checkpoint_path=str(experiment_root() / "plaintext_training" / "square_x2" / "result" / "best.pt"),
        result_prefix="exp02_cifar10_square_x2",
        label="Square x2",
    ),
    "exp03_cifar10_cheb_square_x2": ModelSpec(
        experiment_name="exp03_cifar10_cheb_square_x2",
        module_dir=str(experiment_root() / "plaintext_training" / "cheb_square_x2" / "script"),
        model_class="CIFAR10ChebSquareX2CNN",
        checkpoint_path=str(experiment_root() / "plaintext_training" / "cheb_square_x2" / "result" / "best.pt"),
        result_prefix="exp03_cifar10_cheb_square_x2",
        label="Cheb+Square x2",
    ),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(config_path: Path | None) -> EvalConfig:
    cfg = EvalConfig()
    if config_path is None or not config_path.exists():
        return cfg
    raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    merged = asdict(cfg)
    merged.update(raw)
    return EvalConfig(**merged)


def build_test_loader(cfg: EvalConfig) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    dataset = datasets.CIFAR10(root=cfg.data_root, train=False, download=False, transform=transform)
    selected_indices: list[int] | None = None
    if cfg.sample_indices_path and Path(cfg.sample_indices_path).exists():
        payload = json.loads(Path(cfg.sample_indices_path).read_text(encoding="utf-8"))
        selected_indices = [int(item) for item in payload["indices"][: cfg.num_test_samples]]
    elif 0 < cfg.num_test_samples < len(dataset):
        rng = np.random.default_rng(cfg.seed)
        selected_indices = rng.choice(len(dataset), size=cfg.num_test_samples, replace=False).tolist()
    if selected_indices is not None:
        dataset = Subset(dataset, selected_indices)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "indices_used.json").write_text(
        json.dumps(
            {
                "seed": cfg.seed,
                "num_test_samples": len(dataset),
                "sample_indices_path": cfg.sample_indices_path,
                "indices": selected_indices if selected_indices is not None else list(range(len(dataset))),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=cfg.num_workers, pin_memory=False)


def import_model_module(module_dir: Path):
    module_path = module_dir / "model.py"
    spec = importlib.util.spec_from_file_location(f"e2e_{module_dir.name}_model", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to import model module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_model(spec: ModelSpec, device: str):
    module = import_model_module(Path(spec.module_dir))
    model_cls = getattr(module, spec.model_class)
    try:
        checkpoint = torch.load(spec.checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(spec.checkpoint_path, map_location=device)
    model_cfg = checkpoint.get("config", {})
    if spec.experiment_name == "exp03_cifar10_cheb_square_x2":
        model = model_cls(cheb_beta=float(model_cfg.get("cheb_beta", 0.60))).to(device)
    else:
        model = model_cls().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, checkpoint


def create_ckks_context(cfg: EvalConfig):
    if ts is None:
        raise ImportError("TenSEAL is not installed.")
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=cfg.poly_modulus_degree,
        coeff_mod_bit_sizes=cfg.coeff_mod_bit_sizes,
    )
    context.generate_galois_keys()
    context.global_scale = 2**cfg.bits_scale
    return context


def compute_conv_output_dim(size: int, kernel: int, stride: int, padding: int) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def encrypted_conv1_channels(
    context,
    image_chw: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    stride: int,
    padding: int,
) -> tuple[list[Any], dict[str, float]]:
    in_channels = image_chw.shape[0]
    out_channels = weight.shape[0]
    kernel_size = weight.shape[2]
    padded_size = image_chw.shape[1] + 2 * padding
    windows_nb_expected = compute_conv_output_dim(padded_size, kernel_size, stride, 0) ** 2
    timings = {"encrypt_input_seconds": 0.0, "encrypted_conv1_seconds": 0.0}
    outputs = [None for _ in range(out_channels)]

    for ic in range(in_channels):
        image_2d = image_chw[ic]
        if padding > 0:
            image_2d = np.pad(image_2d, ((padding, padding), (padding, padding)), mode="constant")
        t0 = time.perf_counter()
        enc_x, windows_nb = ts.im2col_encoding(context, image_2d.tolist(), kernel_size, kernel_size, stride)
        timings["encrypt_input_seconds"] += time.perf_counter() - t0
        if windows_nb != windows_nb_expected:
            raise RuntimeError(f"Unexpected windows count: {windows_nb} vs {windows_nb_expected}")

        for oc in range(out_channels):
            kernel_flat = weight[oc, ic].reshape(-1).tolist()
            t1 = time.perf_counter()
            conv_res = enc_x.conv2d_im2col([kernel_flat], windows_nb)
            timings["encrypted_conv1_seconds"] += time.perf_counter() - t1
            if outputs[oc] is None:
                outputs[oc] = conv_res
            else:
                outputs[oc] += conv_res

    for oc, enc_vec in enumerate(outputs):
        enc_vec += [float(bias[oc])] * windows_nb_expected
    return outputs, timings


def square_encrypted(enc_vec):
    return enc_vec.square()


def cheb_t3_encrypted(enc_vec, beta: float):
    return enc_vec.polyval([0.0, -3.0 * beta, 0.0, 4.0 * beta**3])


def linear_encrypted(enc_vec, weight_out_in: np.ndarray, bias: np.ndarray):
    matrix = weight_out_in.T.astype(np.float64).tolist()
    out = enc_vec.matmul(matrix)
    out += bias.astype(np.float64).tolist()
    return out


def linear_from_channel_vectors(channel_vectors: list[Any], weight_out_in: np.ndarray, bias: np.ndarray):
    channel_size = channel_vectors[0].size()
    out = None
    for channel_index, enc_channel in enumerate(channel_vectors):
        start = channel_index * channel_size
        end = start + channel_size
        matrix = weight_out_in[:, start:end].T.astype(np.float64).tolist()
        part = enc_channel.matmul(matrix)
        if out is None:
            out = part
        else:
            out += part
    out += bias.astype(np.float64).tolist()
    return out


def conv2_plain_matrices_by_input_channel(
    weight: np.ndarray, input_hw: int = 16, stride: int = 2, padding: int = 1
) -> list[np.ndarray]:
    out_channels, in_channels, kernel_size, _ = weight.shape
    out_hw = compute_conv_output_dim(input_hw, kernel_size, stride, padding)
    matrices = [
        np.zeros((input_hw * input_hw, out_channels * out_hw * out_hw), dtype=np.float64)
        for _ in range(in_channels)
    ]
    for oc in range(out_channels):
        for oh in range(out_hw):
            for ow in range(out_hw):
                out_idx = oc * out_hw * out_hw + oh * out_hw + ow
                for ic in range(in_channels):
                    for kh in range(kernel_size):
                        ih = oh * stride + kh - padding
                        if ih < 0 or ih >= input_hw:
                            continue
                        for kw in range(kernel_size):
                            iw = ow * stride + kw - padding
                            if iw < 0 or iw >= input_hw:
                                continue
                            in_idx = ih * input_hw + iw
                            matrices[ic][in_idx, out_idx] = weight[oc, ic, kh, kw]
    return matrices


def conv2_from_channel_vectors(channel_vectors: list[Any], conv2_info: dict[str, Any], matrices: list[list[list[float]]]):
    out = None
    for enc_channel, matrix in zip(channel_vectors, matrices):
        part = enc_channel.matmul(matrix)
        if out is None:
            out = part
        else:
            out += part
    out += np.repeat(conv2_info["bias"], 7 * 7).astype(np.float64).tolist()
    return out


def export_model(model) -> dict[str, Any]:
    with torch.no_grad():
        info = {
            "conv1": {
                "weight": model.conv1.weight.detach().cpu().numpy(),
                "bias": model.conv1.bias.detach().cpu().numpy(),
                "stride": int(model.conv1.stride[0]),
                "padding": int(model.conv1.padding[0]),
            },
            "fc1": {
                "weight": model.fc1.weight.detach().cpu().numpy(),
                "bias": model.fc1.bias.detach().cpu().numpy(),
            },
            "fc2": {
                "weight": model.fc2.weight.detach().cpu().numpy(),
                "bias": model.fc2.bias.detach().cpu().numpy(),
            },
            "activation_layout": model.architecture_dict()["activations"],
        }
        if hasattr(model, "conv2"):
            info["conv2"] = {
                "weight": model.conv2.weight.detach().cpu().numpy(),
                "bias": model.conv2.bias.detach().cpu().numpy(),
                "stride": int(model.conv2.stride[0]),
                "padding": int(model.conv2.padding[0]),
            }
        if hasattr(model, "cheb_beta"):
            info["cheb_beta"] = float(model.cheb_beta)
        return info


def evaluate_e2e_single_sample(context, model_info: dict[str, Any], image_tensor: torch.Tensor) -> tuple[list[float], dict[str, Any]]:
    image = image_tensor.cpu().numpy()
    timings: dict[str, float] = {
        "encrypt_input_seconds": 0.0,
        "encrypted_conv1_seconds": 0.0,
        "encrypted_activation_seconds": 0.0,
        "encrypted_linear_seconds": 0.0,
        "decrypt_output_seconds": 0.0,
    }
    t_total = time.perf_counter()

    channels, conv_timings = encrypted_conv1_channels(
        context=context,
        image_chw=image,
        weight=model_info["conv1"]["weight"],
        bias=model_info["conv1"]["bias"],
        stride=model_info["conv1"]["stride"],
        padding=model_info["conv1"]["padding"],
    )
    timings.update(conv_timings)

    t_act = time.perf_counter()
    act1_name = str(model_info["activation_layout"]["conv1"]).lower()
    if "chebyshev" in act1_name:
        channels = [cheb_t3_encrypted(channel, float(model_info["cheb_beta"])) for channel in channels]
    else:
        channels = [square_encrypted(channel) for channel in channels]
    timings["encrypted_activation_seconds"] += time.perf_counter() - t_act

    if "conv2" in model_info:
        conv2 = model_info["conv2"]
        conv2_matrices = model_info["conv2_matrices"]
        t_linear = time.perf_counter()
        enc = conv2_from_channel_vectors(channels, conv2, conv2_matrices)
        timings["encrypted_linear_seconds"] += time.perf_counter() - t_linear
        t_act = time.perf_counter()
        enc = square_encrypted(enc)
        timings["encrypted_activation_seconds"] += time.perf_counter() - t_act
    else:
        t_linear = time.perf_counter()
        enc = linear_from_channel_vectors(channels, model_info["fc1"]["weight"], model_info["fc1"]["bias"])
        timings["encrypted_linear_seconds"] += time.perf_counter() - t_linear

    if "conv2" in model_info:
        t_linear = time.perf_counter()
        enc = linear_encrypted(enc, model_info["fc1"]["weight"], model_info["fc1"]["bias"])
        timings["encrypted_linear_seconds"] += time.perf_counter() - t_linear

    t_act = time.perf_counter()
    enc = square_encrypted(enc)
    timings["encrypted_activation_seconds"] += time.perf_counter() - t_act

    t_linear = time.perf_counter()
    enc = linear_encrypted(enc, model_info["fc2"]["weight"], model_info["fc2"]["bias"])
    timings["encrypted_linear_seconds"] += time.perf_counter() - t_linear

    t_dec = time.perf_counter()
    logits = enc.decrypt()
    timings["decrypt_output_seconds"] = time.perf_counter() - t_dec
    timings["total_pipeline_time_seconds"] = time.perf_counter() - t_total
    return [float(item) for item in logits], timings


def softmax_numpy(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def compare_outputs(plain_output: np.ndarray, enc_output: np.ndarray, tolerance: float) -> dict[str, Any]:
    plain = np.asarray(plain_output, dtype=np.float64)
    enc = np.asarray(enc_output, dtype=np.float64)
    abs_diff = np.abs(plain - enc)
    rmse = float(np.sqrt(np.mean((plain - enc) ** 2)))
    plain_pred = int(np.argmax(plain))
    enc_pred = int(np.argmax(enc))
    return {
        "plaintext_prediction": plain_pred,
        "encrypted_prediction": enc_pred,
        "prediction_match": plain_pred == enc_pred,
        "max_abs_diff": float(np.max(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "rmse": rmse,
        "plain_confidence": float(np.max(softmax_numpy(plain))),
        "enc_confidence": float(np.max(softmax_numpy(enc))),
        "within_tolerance": bool(np.max(abs_diff) < tolerance),
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [r for r in records if r.get("predicted_label_available")]
    if not successful:
        return {
            "num_samples": len(records),
            "successful_samples": 0,
            "ciphertext_inference_success": False,
            "decryption_success": False,
            "predicted_label_available": False,
            "encrypted_accuracy": 0.0,
            "prediction_match_rate": 0.0,
            "within_tolerance_rate": 0.0,
            "avg_rmse": 0.0,
            "avg_pipeline_time_per_sample_seconds": 0.0,
        }

    def avg(key: str) -> float:
        vals = [r[key] for r in successful if r.get(key) is not None]
        return float(np.mean(vals)) if vals else 0.0

    return {
        "num_samples": len(records),
        "successful_samples": len(successful),
        "ciphertext_inference_success": len(successful) == len(records),
        "decryption_success": all(r["decryption_success"] for r in successful),
        "predicted_label_available": all(r["predicted_label_available"] for r in successful),
        "encrypted_accuracy": sum(1 for r in successful if r["encrypted_prediction"] == r["label"]) / len(successful),
        "prediction_match_rate": sum(1 for r in successful if r["prediction_match"]) / len(successful),
        "within_tolerance_rate": sum(1 for r in successful if r["within_tolerance"]) / len(successful),
        "avg_max_abs_diff": avg("max_abs_diff"),
        "avg_mean_abs_diff": avg("mean_abs_diff"),
        "avg_rmse": avg("rmse"),
        "avg_encrypt_input_seconds": avg("encrypt_input_seconds"),
        "avg_encrypted_conv1_seconds": avg("encrypted_conv1_seconds"),
        "avg_encrypted_activation_seconds": avg("encrypted_activation_seconds"),
        "avg_encrypted_linear_seconds": avg("encrypted_linear_seconds"),
        "avg_decrypt_output_seconds": avg("decrypt_output_seconds"),
        "avg_pipeline_time_per_sample_seconds": avg("total_pipeline_time_seconds"),
    }


def activation_config(model_info: dict[str, Any]) -> str:
    layout = model_info["activation_layout"]
    parts = [f"conv1={layout['conv1']}"]
    if "conv2" in layout:
        parts.append(f"conv2={layout['conv2']}")
    parts.append(f"fc1={layout['fc1']}")
    return ", ".join(parts)


def evaluate_one_model(cfg: EvalConfig, spec: ModelSpec) -> dict[str, Any]:
    loader = build_test_loader(cfg)
    model, checkpoint = load_model(spec, cfg.device)
    context = create_ckks_context(cfg)
    model_info = export_model(model)
    if "conv2" in model_info:
        conv2 = model_info["conv2"]
        model_info["conv2_matrices"] = [
            matrix.tolist()
            for matrix in conv2_plain_matrices_by_input_channel(
            conv2["weight"],
            input_hw=16,
            stride=conv2["stride"],
            padding=conv2["padding"],
            )
        ]

    records: list[dict[str, Any]] = []
    for sample_index, (images, labels) in enumerate(loader):
        image = images[0].to(cfg.device)
        label = int(labels[0].item())
        with torch.no_grad():
            plain_output = model(image.unsqueeze(0)).squeeze(0).cpu().numpy()
        try:
            enc_output, timings = evaluate_e2e_single_sample(context, model_info, image.cpu())
            comparison = compare_outputs(plain_output, np.asarray(enc_output, dtype=np.float64), cfg.tolerance)
            record = {
                "sample_index": sample_index,
                "label": label,
                "ciphertext_inference_success": True,
                "decryption_success": True,
                "predicted_label_available": True,
                **timings,
                **comparison,
            }
        except Exception as exc:
            record = {
                "sample_index": sample_index,
                "label": label,
                "ciphertext_inference_success": False,
                "decryption_success": False,
                "predicted_label_available": False,
                "error": repr(exc),
            }
        records.append(record)
        print(f"{spec.experiment_name}: processed {sample_index + 1}/{len(loader.dataset)} samples", flush=True)

    overall = summarize_records(records)
    result = {
        "experiment": "exp05_cifar10_end_to_end_ckks_eval",
        "model_experiment_name": spec.experiment_name,
        "model_label": spec.label,
        "activation_config": activation_config(model_info),
        "config": asdict(cfg),
        "checkpoint_info": {
            "checkpoint_path": spec.checkpoint_path,
            "best_test_accuracy_from_plaintext": checkpoint.get("record", {}).get("test_accuracy"),
            "best_epoch": checkpoint.get("epoch"),
        },
        "end_to_end_encrypted_results": {"overall": overall},
        "details": records,
        "ckks_params": {
            "poly_modulus_degree": cfg.poly_modulus_degree,
            "coeff_mod_bit_sizes": cfg.coeff_mod_bit_sizes,
            "bits_scale": cfg.bits_scale,
            "global_scale": float(2**cfg.bits_scale),
        },
    }

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{spec.result_prefix}_e2e_ckks_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / f"{spec.result_prefix}_e2e_ckks_details.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "experiment_name": spec.experiment_name,
        "model_label": spec.label,
        "activation_config": activation_config(model_info),
        **overall,
    }


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    headers = [
        "experiment_name",
        "model_label",
        "activation_config",
        "num_samples",
        "successful_samples",
        "ciphertext_inference_success",
        "decryption_success",
        "predicted_label_available",
        "encrypted_accuracy",
        "prediction_match_rate",
        "within_tolerance_rate",
        "avg_rmse",
        "avg_encrypt_input_seconds",
        "avg_encrypted_conv1_seconds",
        "avg_encrypted_activation_seconds",
        "avg_encrypted_linear_seconds",
        "avg_decrypt_output_seconds",
        "avg_pipeline_time_per_sample_seconds",
    ]
    with path.open("w", encoding="utf-8") as handle:
        handle.write(",".join(headers) + "\n")
        for row in rows:
            handle.write(",".join(str(row.get(h, "")) for h in headers) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 end-to-end CKKS encrypted inference")
    parser.add_argument("--config", type=str, default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--num_test_samples", type=int, default=None)
    parser.add_argument("--models", type=str, default=None, help="Comma-separated experiment names")
    args = parser.parse_args()

    cfg = load_config(Path(args.config) if args.config else None)
    if args.num_test_samples is not None:
        cfg.num_test_samples = args.num_test_samples
    if args.models is not None:
        cfg.models = [item.strip() for item in args.models.split(",") if item.strip()]
    cfg.device = "cpu"

    set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")

    rows = []
    for model_name in cfg.models:
        if model_name not in MODEL_SPECS:
            raise KeyError(f"Unknown model: {model_name}")
        spec = MODEL_SPECS[model_name]
        print("=" * 72, flush=True)
        print(f"End-to-end CKKS evaluating: {spec.experiment_name}", flush=True)
        print("=" * 72, flush=True)
        row = evaluate_one_model(cfg, spec)
        rows.append(row)
        print(
            f"{spec.experiment_name} | success={row['ciphertext_inference_success']} | "
            f"match_rate={row['prediction_match_rate']:.4f} | "
            f"avg_time={row['avg_pipeline_time_per_sample_seconds']:.6f}s",
            flush=True,
        )

    write_summary_csv(output_dir / "summary.csv", rows)
    (output_dir / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("-" * 72, flush=True)
    print(f"Summary CSV: {output_dir / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
