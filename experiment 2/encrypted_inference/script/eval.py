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


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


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
    data_root: str = str(repo_root() / "experiment" / "dataset" / "cifar10")
    output_dir: str = str(repo_root() / "experiment" / "encrypted_inference" / "result")
    sample_indices_path: str = str(
        repo_root()
        / "experiment"
        / "encrypted_inference"
        / "result"
        / "fixed_sample_indices_1000_stratified_seed42.json"
    )
    device: str = "cpu"
    num_workers: int = 0
    test_batch_size: int = 8
    num_test_samples: int = 20
    sampling_strategy: str = "random"
    samples_per_class: int | None = None
    sample_sizes: list[int] = field(default_factory=lambda: [5, 10, 20])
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
        module_dir=str(repo_root() / "experiment" / "plaintext_training" / "square_x1" / "script"),
        model_class="CIFAR10SquareX1CNN",
        checkpoint_path=str(repo_root() / "experiment" / "plaintext_training" / "square_x1" / "result" / "best.pt"),
        result_prefix="exp01_cifar10_square_x1",
        label="Square x1",
    ),
    "exp02_cifar10_square_x2": ModelSpec(
        experiment_name="exp02_cifar10_square_x2",
        module_dir=str(repo_root() / "experiment" / "plaintext_training" / "square_x2" / "script"),
        model_class="CIFAR10SquareX2CNN",
        checkpoint_path=str(repo_root() / "experiment" / "plaintext_training" / "square_x2" / "result" / "best.pt"),
        result_prefix="exp02_cifar10_square_x2",
        label="Square x2",
    ),
    "exp03_cifar10_cheb_square_x2": ModelSpec(
        experiment_name="exp03_cifar10_cheb_square_x2",
        module_dir=str(repo_root() / "experiment" / "plaintext_training" / "cheb_square_x2" / "script"),
        model_class="CIFAR10ChebSquareX2CNN",
        checkpoint_path=str(
            repo_root() / "experiment" / "plaintext_training" / "cheb_square_x2" / "result" / "best.pt"
        ),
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
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    merged = asdict(cfg)
    merged.update(raw)
    return EvalConfig(**merged)


def target_list(dataset: datasets.CIFAR10) -> list[int]:
    targets = getattr(dataset, "targets", None)
    if targets is None:
        targets = [int(dataset[i][1]) for i in range(len(dataset))]
    return [int(item) for item in targets]


def select_test_indices(dataset: datasets.CIFAR10, cfg: EvalConfig) -> tuple[list[int] | None, dict[str, Any]]:
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = target_list(dataset)
    class_names = list(getattr(dataset, "classes", [str(i) for i in sorted(set(targets))]))
    sample_indices_file = Path(cfg.sample_indices_path) if cfg.sample_indices_path else None

    if sample_indices_file and sample_indices_file.exists():
        payload = json.loads(sample_indices_file.read_text(encoding="utf-8"))
        selected_indices = [int(item) for item in payload["indices"]]
        if 0 < cfg.num_test_samples < len(selected_indices):
            selected_indices = selected_indices[: cfg.num_test_samples]
        source = str(sample_indices_file)
    elif cfg.sampling_strategy == "stratified_per_class":
        rng = np.random.default_rng(cfg.seed)
        samples_per_class = int(cfg.samples_per_class or (cfg.num_test_samples // len(class_names)))
        expected_samples = samples_per_class * len(class_names)
        if cfg.num_test_samples != expected_samples:
            raise ValueError(
                "For stratified_per_class sampling, num_test_samples must equal "
                f"samples_per_class * num_classes ({samples_per_class} * {len(class_names)} = {expected_samples})."
            )
        selected_indices = []
        for class_id in range(len(class_names)):
            candidates = [idx for idx, label in enumerate(targets) if label == class_id]
            if len(candidates) < samples_per_class:
                raise ValueError(
                    f"Class {class_id} has only {len(candidates)} samples, cannot select {samples_per_class}."
                )
            selected_indices.extend(rng.choice(candidates, size=samples_per_class, replace=False).tolist())
        rng.shuffle(selected_indices)
        source = "generated"
    elif 0 < cfg.num_test_samples < len(dataset):
        rng = np.random.default_rng(cfg.seed)
        selected_indices = rng.choice(len(dataset), size=cfg.num_test_samples, replace=False).tolist()
        source = "generated"
    else:
        selected_indices = None
        source = "full_dataset"

    selected_targets = [targets[idx] for idx in selected_indices] if selected_indices is not None else targets
    class_distribution = {
        class_names[class_id]: int(sum(1 for label in selected_targets if label == class_id))
        for class_id in range(len(class_names))
    }
    metadata = {
        "seed": cfg.seed,
        "num_test_samples": len(selected_targets),
        "dataset": "CIFAR-10 test",
        "sampling_strategy": cfg.sampling_strategy,
        "samples_per_class": cfg.samples_per_class,
        "sample_indices_source": source,
        "sample_indices_path": cfg.sample_indices_path,
        "class_distribution": class_distribution,
        "indices": selected_indices if selected_indices is not None else list(range(len(dataset))),
    }
    if sample_indices_file and source == "generated":
        sample_indices_file.parent.mkdir(parents=True, exist_ok=True)
        sample_indices_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return selected_indices, metadata


def build_test_loader(cfg: EvalConfig) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    dataset = datasets.CIFAR10(root=cfg.data_root, train=False, download=False, transform=transform)
    selected_indices, metadata = select_test_indices(dataset, cfg)
    if selected_indices is not None:
        dataset = Subset(dataset, selected_indices)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "indices_used.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return DataLoader(
        dataset,
        batch_size=cfg.test_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=False,
    )


def import_model_module(module_dir: Path):
    module_path = module_dir / "model.py"
    spec = importlib.util.spec_from_file_location(f"ckks_{module_dir.name}_model", module_path)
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
    return module, model, checkpoint


def create_ckks_context(cfg: EvalConfig):
    if ts is None:
        raise ImportError("TenSEAL is not installed.")
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=cfg.poly_modulus_degree,
        coeff_mod_bit_sizes=cfg.coeff_mod_bit_sizes,
    )
    context.generate_galois_keys()
    context.global_scale = 2 ** cfg.bits_scale
    return context


def softmax_numpy(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def compute_conv_output_dim(size: int, kernel: int, stride: int, padding: int) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def encrypt_channel(context, image_2d: np.ndarray, kernel_size: int, stride: int):
    enc_x, windows_nb = ts.im2col_encoding(context, image_2d.tolist(), kernel_size, kernel_size, stride)
    return enc_x, windows_nb


def encrypted_first_conv(
    context,
    image_chw: np.ndarray,
    conv_weight: np.ndarray,
    conv_bias: np.ndarray,
    stride: int,
    padding: int,
) -> tuple[np.ndarray, dict[str, bool], dict[str, float]]:
    in_channels = image_chw.shape[0]
    out_channels = conv_weight.shape[0]
    kernel_size = conv_weight.shape[2]
    padded_size = image_chw.shape[1] + 2 * padding
    out_hw = compute_conv_output_dim(image_chw.shape[1], kernel_size, stride, padding)
    outputs = np.zeros((out_channels, out_hw * out_hw), dtype=np.float64)
    status = {"ciphertext_inference_success": True, "decryption_success": True}
    timings = {
        "encryption_time_seconds": 0.0,
        "encrypted_conv_time_seconds": 0.0,
        "decryption_time_seconds": 0.0,
    }

    for ic in range(in_channels):
        image_2d = image_chw[ic]
        if padding > 0:
            image_2d = np.pad(image_2d, ((padding, padding), (padding, padding)), mode="constant")
        enc_start = time.perf_counter()
        enc_x, windows_nb = encrypt_channel(context, image_2d, kernel_size, stride)
        timings["encryption_time_seconds"] += time.perf_counter() - enc_start
        expected_windows = compute_conv_output_dim(padded_size, kernel_size, stride, 0) ** 2
        if windows_nb != expected_windows:
            raise RuntimeError(f"Unexpected windows count: {windows_nb} vs {expected_windows}")

        for oc in range(out_channels):
            kernel_flat = conv_weight[oc, ic].reshape(-1).tolist()
            conv_start = time.perf_counter()
            conv_res = enc_x.conv2d_im2col([kernel_flat], windows_nb)
            timings["encrypted_conv_time_seconds"] += time.perf_counter() - conv_start
            try:
                dec_start = time.perf_counter()
                decrypted = conv_res.decrypt()
                timings["decryption_time_seconds"] += time.perf_counter() - dec_start
            except Exception:
                status["decryption_success"] = False
                raise
            arr = np.array(decrypted if isinstance(decrypted, list) else [float(decrypted)] * windows_nb, dtype=np.float64)
            outputs[oc] += arr

    outputs += conv_bias[:, None]
    return outputs.reshape(out_channels, out_hw, out_hw), status, timings


def im2col_2d(image_2d: np.ndarray, kernel_size: int, stride: int, padding: int) -> tuple[np.ndarray, int, int]:
    if padding > 0:
        image_2d = np.pad(image_2d, ((padding, padding), (padding, padding)), mode="constant")
    h, w = image_2d.shape
    out_h = (h - kernel_size) // stride + 1
    out_w = (w - kernel_size) // stride + 1
    cols = []
    for i in range(0, h - kernel_size + 1, stride):
        for j in range(0, w - kernel_size + 1, stride):
            cols.append(image_2d[i : i + kernel_size, j : j + kernel_size].reshape(-1))
    return np.array(cols, dtype=np.float64), out_h, out_w


def square_array(x: np.ndarray) -> np.ndarray:
    return x * x


def cheb_t3_array(x: np.ndarray, beta: float) -> np.ndarray:
    z = beta * x
    return 4.0 * z * z * z - 3.0 * z


def linear_forward(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return weight @ x + bias


def plain_conv_from_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    stride: int,
    padding: int,
) -> np.ndarray:
    out_channels, in_channels, kernel_size, _ = weight.shape
    outputs = []
    for oc in range(out_channels):
        acc = None
        for ic in range(in_channels):
            cols, out_h, out_w = im2col_2d(x[ic], kernel_size, stride, padding)
            kernel = weight[oc, ic].reshape(-1)
            out = (cols @ kernel).reshape(out_h, out_w)
            acc = out if acc is None else acc + out
        outputs.append(acc + bias[oc])
    return np.stack(outputs, axis=0)


def export_model(model, experiment_name: str) -> dict[str, Any]:
    with torch.no_grad():
        conv1_w = model.conv1.weight.detach().cpu().numpy()
        conv1_b = model.conv1.bias.detach().cpu().numpy()
        fc1_w = model.fc1.weight.detach().cpu().numpy()
        fc1_b = model.fc1.bias.detach().cpu().numpy()
        fc2_w = model.fc2.weight.detach().cpu().numpy()
        fc2_b = model.fc2.bias.detach().cpu().numpy()

        info: dict[str, Any] = {
            "experiment_name": experiment_name,
            "conv1": {
                "weight": conv1_w,
                "bias": conv1_b,
                "stride": int(model.conv1.stride[0]),
                "padding": int(model.conv1.padding[0]),
            },
            "fc1": {"weight": fc1_w, "bias": fc1_b},
            "fc2": {"weight": fc2_w, "bias": fc2_b},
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


def evaluate_single_sample(context, model_info: dict[str, Any], image_tensor: torch.Tensor) -> tuple[list[float], dict[str, Any]]:
    image = image_tensor.cpu().numpy()
    conv1 = model_info["conv1"]
    status = {
        "ciphertext_inference_success": False,
        "decryption_success": False,
        "predicted_label_available": False,
    }

    t0 = time.perf_counter()
    conv1_out, stage_status, stage_timings = encrypted_first_conv(
        context=context,
        image_chw=image,
        conv_weight=conv1["weight"],
        conv_bias=conv1["bias"],
        stride=conv1["stride"],
        padding=conv1["padding"],
    )
    t1 = time.perf_counter()

    status["ciphertext_inference_success"] = stage_status["ciphertext_inference_success"]
    status["decryption_success"] = stage_status["decryption_success"]

    act1_name = str(model_info["activation_layout"]["conv1"]).lower()
    if "chebyshev" in act1_name:
        act1_out = cheb_t3_array(conv1_out, float(model_info["cheb_beta"]))
    else:
        act1_out = square_array(conv1_out)

    if "conv2" in model_info:
        conv2 = model_info["conv2"]
        conv2_out = plain_conv_from_numpy(
            x=act1_out,
            weight=conv2["weight"],
            bias=conv2["bias"],
            stride=conv2["stride"],
            padding=conv2["padding"],
        )
        act2_out = square_array(conv2_out)
        flat = act2_out.reshape(-1)
    else:
        flat = act1_out.reshape(-1)

    fc1_out = linear_forward(flat, model_info["fc1"]["weight"], model_info["fc1"]["bias"])
    act_fc1 = square_array(fc1_out)
    logits = linear_forward(act_fc1, model_info["fc2"]["weight"], model_info["fc2"]["bias"])
    t2 = time.perf_counter()

    status["predicted_label_available"] = True
    timings = {
        "encryption_time_seconds": stage_timings["encryption_time_seconds"],
        "encrypted_conv_time_seconds": stage_timings["encrypted_conv_time_seconds"],
        "decryption_time_seconds": stage_timings["decryption_time_seconds"],
        "encryption_and_encrypted_conv_time_seconds": t1 - t0,
        "post_decrypt_plain_time_seconds": t2 - t1,
        "post_process_time_seconds": t2 - t1,
        "total_pipeline_time_seconds": t2 - t0,
    }
    return logits.tolist(), {**status, **timings}


def compare_outputs(plain_output: np.ndarray, enc_output: np.ndarray, tolerance: float) -> dict[str, Any]:
    plain = np.asarray(plain_output, dtype=np.float64)
    enc = np.asarray(enc_output, dtype=np.float64)
    abs_diff = np.abs(plain - enc)
    rmse = np.sqrt(np.mean((plain - enc) ** 2))
    plain_pred = int(np.argmax(plain))
    enc_pred = int(np.argmax(enc))
    plain_sorted = np.sort(plain)
    enc_sorted = np.sort(enc)
    plain_gap = float(plain_sorted[-1] - plain_sorted[-2])
    enc_gap = float(enc_sorted[-1] - enc_sorted[-2])

    return {
        "plaintext_prediction": plain_pred,
        "encrypted_prediction": enc_pred,
        "prediction_match": plain_pred == enc_pred,
        "max_abs_diff": float(np.max(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "rmse": float(rmse),
        "plain_top1_top2_gap": plain_gap,
        "enc_top1_top2_gap": enc_gap,
        "gap_ratio": float(enc_gap / plain_gap) if plain_gap != 0 else None,
        "plain_confidence": float(np.max(softmax_numpy(plain))),
        "enc_confidence": float(np.max(softmax_numpy(enc))),
        "within_tolerance": bool(np.max(abs_diff) < tolerance),
    }


def assign_difficulty(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    gaps = np.array([r["plain_top1_top2_gap"] for r in records], dtype=np.float64)
    low_thr = float(np.quantile(gaps, 1 / 3))
    high_thr = float(np.quantile(gaps, 2 / 3))
    for record in records:
        gap = record["plain_top1_top2_gap"]
        if gap <= low_thr:
            record["sample_difficulty"] = "hard"
        elif gap <= high_thr:
            record["sample_difficulty"] = "medium"
        else:
            record["sample_difficulty"] = "easy"


def summarize_records(records: list[dict[str, Any]], expected_samples: int) -> dict[str, Any]:
    successful = [r for r in records if r.get("predicted_label_available")]
    total = len(records)
    success_total = len(successful)
    if success_total == 0:
        return {
            "num_samples": total,
            "expected_samples": expected_samples,
            "successful_samples": 0,
            "ciphertext_inference_success": False,
            "decryption_success": False,
            "predicted_label_available": False,
            "encrypted_accuracy": 0.0,
            "prediction_match_rate": 0.0,
            "within_tolerance_rate": 0.0,
            "avg_max_abs_diff": 0.0,
            "avg_mean_abs_diff": 0.0,
            "avg_rmse": 0.0,
            "avg_gap_ratio": 0.0,
            "avg_plain_confidence": 0.0,
            "avg_enc_confidence": 0.0,
            "avg_encryption_time_seconds": 0.0,
            "avg_encrypted_conv_time_seconds": 0.0,
            "avg_decryption_time_seconds": 0.0,
            "avg_post_process_time_seconds": 0.0,
            "avg_pipeline_time_per_sample_seconds": 0.0,
        }

    def avg(key: str) -> float:
        vals = [r[key] for r in successful if r.get(key) is not None]
        return float(np.mean(vals)) if vals else 0.0

    return {
        "num_samples": total,
        "expected_samples": expected_samples,
        "successful_samples": success_total,
        "ciphertext_inference_success": success_total == expected_samples,
        "decryption_success": all(r["decryption_success"] for r in successful),
        "predicted_label_available": all(r["predicted_label_available"] for r in successful),
        "encrypted_accuracy": sum(1 for r in successful if r["encrypted_prediction"] == r["label"]) / success_total,
        "prediction_match_rate": sum(1 for r in successful if r["prediction_match"]) / success_total,
        "within_tolerance_rate": sum(1 for r in successful if r["within_tolerance"]) / success_total,
        "avg_max_abs_diff": avg("max_abs_diff"),
        "avg_mean_abs_diff": avg("mean_abs_diff"),
        "avg_rmse": avg("rmse"),
        "avg_gap_ratio": avg("gap_ratio"),
        "avg_plain_confidence": avg("plain_confidence"),
        "avg_enc_confidence": avg("enc_confidence"),
        "avg_encryption_time_seconds": avg("encryption_time_seconds"),
        "avg_encrypted_conv_time_seconds": avg("encrypted_conv_time_seconds"),
        "avg_decryption_time_seconds": avg("decryption_time_seconds"),
        "avg_post_process_time_seconds": avg("post_process_time_seconds"),
        "avg_pipeline_time_per_sample_seconds": avg("total_pipeline_time_seconds"),
    }


def format_bool_zh(value: bool) -> str:
    return "是" if value else "否"


def latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def build_summary_table_tex(rows: list[dict[str, Any]]) -> str:
    sample_count = rows[0]["num_samples"] if rows else 0
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{CIFAR-10 模型密文推理结果（{sample_count} 个测试样本）}}",
        "\\label{tab:cifar10-ckks-summary}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "模型名称 & 密文推理是否成功 & 激活配置 & 是否成功解密 & 预测标签是否可获得 & 单样本平均推理时间（s） \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{latex_escape(row['model_label'])} & "
            f"{format_bool_zh(row['ciphertext_inference_success'])} & "
            f"{latex_escape(row['activation_config'])} & "
            f"{format_bool_zh(row['decryption_success'])} & "
            f"{format_bool_zh(row['predicted_label_available'])} & "
            f"{row['avg_pipeline_time_per_sample_seconds']:.6f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines) + "\n"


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
        "avg_encryption_time_seconds",
        "avg_encrypted_conv_time_seconds",
        "avg_decryption_time_seconds",
        "avg_post_process_time_seconds",
        "avg_pipeline_time_per_sample_seconds",
    ]
    with path.open("w", encoding="utf-8") as handle:
        handle.write(",".join(headers) + "\n")
        for row in rows:
            handle.write(",".join(str(row[h]) for h in headers) + "\n")


def evaluate_one_model(cfg: EvalConfig, spec: ModelSpec) -> dict[str, Any]:
    loader = build_test_loader(cfg)
    module, model, checkpoint = load_model(spec, cfg.device)
    context = create_ckks_context(cfg)
    model_info = export_model(model, spec.experiment_name)

    activation_layout = model_info["activation_layout"]
    activation_config_parts = [f"conv1={activation_layout['conv1']}"]
    if "conv2" in activation_layout:
        activation_config_parts.append(f"conv2={activation_layout['conv2']}")
    activation_config_parts.append(f"fc1={activation_layout['fc1']}")
    activation_config = ", ".join(activation_config_parts)

    records: list[dict[str, Any]] = []
    sample_index = 0
    total_samples = len(loader.dataset)

    for images, labels in loader:
        for i in range(images.size(0)):
            image = images[i].to(cfg.device)
            label = int(labels[i].item())
            with torch.no_grad():
                plain_output = model(image.unsqueeze(0)).squeeze(0).cpu().numpy()
            try:
                enc_output, status = evaluate_single_sample(context, model_info, image.cpu())
                comparison = compare_outputs(plain_output, np.asarray(enc_output, dtype=np.float64), cfg.tolerance)
                record = {
                    "sample_index": sample_index,
                    "label": label,
                    **status,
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
            sample_index += 1
            if sample_index % 50 == 0 or sample_index == total_samples:
                print(f"{spec.experiment_name}: processed {sample_index}/{total_samples} samples", flush=True)

    assign_difficulty([r for r in records if "plain_top1_top2_gap" in r])
    overall = summarize_records(records, expected_samples=len(records))

    subsets: dict[str, Any] = {}
    for size in sorted(set(s for s in cfg.sample_sizes if s <= len(records))):
        subsets[str(size)] = summarize_records(records[:size], expected_samples=size)

    result = {
        "experiment": "exp04_cifar10_ckks_eval",
        "model_experiment_name": spec.experiment_name,
        "model_label": spec.label,
        "activation_config": activation_config,
        "config": asdict(cfg),
        "checkpoint_info": {
            "checkpoint_path": spec.checkpoint_path,
            "best_test_accuracy_from_plaintext": checkpoint.get("record", {}).get("test_accuracy"),
            "best_epoch": checkpoint.get("epoch"),
        },
        "encrypted_subset_results": {
            "overall": overall,
            "subsets": subsets,
        },
        "details": records,
        "ckks_params": {
            "poly_modulus_degree": cfg.poly_modulus_degree,
            "coeff_mod_bit_sizes": cfg.coeff_mod_bit_sizes,
            "bits_scale": cfg.bits_scale,
            "global_scale": float(2 ** cfg.bits_scale),
        },
    }

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{spec.result_prefix}_ckks_results.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    with (output_dir / f"{spec.result_prefix}_ckks_details.json").open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2, ensure_ascii=False)

    return {
        "experiment_name": spec.experiment_name,
        "model_label": spec.label,
        "activation_config": activation_config,
        **overall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 CKKS ciphertext evaluation for exp01-exp03")
    parser.add_argument("--config", type=str, default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--num_test_samples", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--models", type=str, default=None, help="Comma-separated experiment names")
    args = parser.parse_args()

    cfg = load_config(Path(args.config) if args.config else None)
    if args.num_test_samples is not None:
        cfg.num_test_samples = args.num_test_samples
        if cfg.sampling_strategy == "stratified_per_class":
            if cfg.num_test_samples % 10 != 0:
                raise ValueError("Stratified CIFAR-10 sampling requires num_test_samples to be divisible by 10.")
            cfg.samples_per_class = cfg.num_test_samples // 10
    if args.device is not None:
        cfg.device = args.device
    if args.models is not None:
        cfg.models = [item.strip() for item in args.models.split(",") if item.strip()]
    cfg.sample_sizes = [size for size in cfg.sample_sizes if size <= cfg.num_test_samples]
    if cfg.num_test_samples not in cfg.sample_sizes:
        cfg.sample_sizes.append(cfg.num_test_samples)

    if cfg.device != "cpu":
        cfg.device = "cpu"

    set_seed(cfg.seed)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    with (Path(cfg.output_dir) / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(cfg), handle, indent=2, ensure_ascii=False)

    summary_rows = []
    for model_name in cfg.models:
        if model_name not in MODEL_SPECS:
            raise KeyError(f"Unknown model: {model_name}")
        spec = MODEL_SPECS[model_name]
        print("=" * 72)
        print(f"CKKS evaluating: {spec.experiment_name}")
        print("=" * 72)
        row = evaluate_one_model(cfg, spec)
        summary_rows.append(row)
        print(
            f"{spec.experiment_name} | success={row['ciphertext_inference_success']} | "
            f"match_rate={row['prediction_match_rate']:.4f} | "
            f"avg_time={row['avg_pipeline_time_per_sample_seconds']:.6f}s"
        )

    output_dir = Path(cfg.output_dir)
    write_summary_csv(output_dir / "summary.csv", summary_rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_rows, handle, indent=2, ensure_ascii=False)
    with (output_dir / "summary_table.tex").open("w", encoding="utf-8") as handle:
        handle.write(build_summary_table_tex(summary_rows))

    print("-" * 72)
    print(f"Summary CSV: {output_dir / 'summary.csv'}")
    print(f"Summary TeX: {output_dir / 'summary_table.tex'}")


if __name__ == "__main__":
    main()

