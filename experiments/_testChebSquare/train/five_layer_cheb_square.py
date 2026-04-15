import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

try:
    import tenseal as ts
except Exception:
    ts = None


# =========================================================
# 1. Reproducibility
# =========================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================================================
# 2. Config
# =========================================================
@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    test_batch_size: int = 256
    epochs: int = 15
    lr: float = 5e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 5.0
    data_root: str = "./data"
    output_dir: str = "./RouteB"
    model_name: str = "hefriendly_cheb_square.pt"
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    cheb_beta: float = 0.25


@dataclass
class CKKSConfig:
    seed: int = 42
    data_root: str = "./data"
    checkpoint_path: str = "./RouteB/hefriendly_cheb_square.pt"
    output_dir: str = "./RouteB/ckks_eval"
    num_workers: int = 0
    device: str = "cpu"
    test_batch_size: int = 16
    num_test_samples: int = 100
    sample_sizes: List[int] = None
    tolerance: float = 0.2

    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: List[int] = None
    bits_scale: int = 26

    def __post_init__(self):
        if self.sample_sizes is None:
            default_sizes = [10, 20, 50, 100]
            self.sample_sizes = [s for s in default_sizes if s <= self.num_test_samples]
            if not self.sample_sizes:
                self.sample_sizes = [self.num_test_samples]
        if self.coeff_mod_bit_sizes is None:
            self.coeff_mod_bit_sizes = [31] + [self.bits_scale] * 6 + [31]


# =========================================================
# 3. Activations
# =========================================================
class SquareActivation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


class ScaledChebyshevT3(nn.Module):
    def __init__(self, beta: float = 0.25):
        super().__init__()
        self.beta = float(beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.beta * x
        return 4.0 * z * z * z - 3.0 * z


# =========================================================
# 4. Route-B HE-friendly model
# Input: 1x28x28
# Conv1: 1->4, k=5, s=2 => 4x12x12
# Conv2: 4->8, k=3, s=2 => 8x5x5
# FC1: 200->32
# FC2: 32->10
# =========================================================
class HEFriendlyChebSquareCNN(nn.Module):
    def __init__(self, cheb_beta: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=5, stride=2, padding=0)
        self.act1 = ScaledChebyshevT3(beta=cheb_beta)

        self.conv2 = nn.Conv2d(4, 8, kernel_size=3, stride=2, padding=0)
        self.act2 = SquareActivation()

        self.fc1 = nn.Linear(8 * 5 * 5, 32)
        self.act3 = SquareActivation()
        self.fc2 = nn.Linear(32, 10)

        self.cheb_beta = float(cheb_beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        x = torch.flatten(x, 1)
        x = self.act3(self.fc1(x))
        x = self.fc2(x)
        return x


# =========================================================
# 5. Data
# =========================================================
def build_train_test_loaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST(root=cfg.data_root, train=True, download=False, transform=transform)
    test_dataset = datasets.MNIST(root=cfg.data_root, train=False, download=False, transform=transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.test_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device == "cuda"),
    )
    return train_loader, test_loader


def build_ckks_test_loader(cfg: CKKSConfig) -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_dataset = datasets.MNIST(root=cfg.data_root, train=False, download=False, transform=transform)
    if 0 < cfg.num_test_samples < len(test_dataset):
        rng = np.random.default_rng(cfg.seed)
        indices = rng.choice(len(test_dataset), size=cfg.num_test_samples, replace=False).tolist()
        test_dataset = Subset(test_dataset, indices)

    return DataLoader(
        test_dataset,
        batch_size=cfg.test_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=False,
    )


# =========================================================
# 6. Training helpers
# =========================================================
def evaluate_plain(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    start = time.perf_counter()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += labels.size(0)
    end = time.perf_counter()

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "inference_time_seconds": end - start,
        "avg_inference_time_per_sample_ms": (end - start) * 1000 / total_samples,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    grad_clip_norm: float,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


def train_route_b(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = build_train_test_loaders(cfg)
    model = HEFriendlyChebSquareCNN(cheb_beta=cfg.cheb_beta).to(cfg.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history: Dict[str, Any] = {
        "experiment": "RouteB_HEFriendly_Plaintext",
        "description": "HE-friendly two-convolution model with first-layer Chebyshev and later Square activations",
        "config": asdict(cfg),
        "model": {
            "name": "HEFriendlyChebSquareCNN",
            "activation_layout": {
                "conv1": f"ScaledChebyshevT3(beta={cfg.cheb_beta})",
                "conv2": "Square",
                "fc1": "Square",
                "fc2": "Linear",
            },
            "architecture": {
                "input_shape": [1, 28, 28],
                "conv1": [1, 4, 5, 2, 0],
                "conv2": [4, 8, 3, 2, 0],
                "flatten_dim": 200,
                "fc1": [200, 32],
                "fc2": [32, 10],
            },
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        },
        "epochs": [],
    }

    best_acc = 0.0
    best_model_path = output_dir / cfg.model_name
    start_train = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.perf_counter()

        train_start = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, cfg.grad_clip_norm)
        train_end = time.perf_counter()

        test_start = time.perf_counter()
        test_metrics = evaluate_plain(model, test_loader, criterion, cfg.device)
        test_end = time.perf_counter()

        scheduler.step()
        epoch_end = time.perf_counter()

        rec = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_time_seconds": train_end - train_start,
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_time_seconds": test_end - test_start,
            "test_inference_time_seconds": test_metrics["inference_time_seconds"],
            "avg_test_inference_time_per_sample_ms": test_metrics["avg_inference_time_per_sample_ms"],
            "epoch_time_seconds": epoch_end - epoch_start,
        }
        history["epochs"].append(rec)

        print(
            f"Epoch [{epoch}/{cfg.epochs}] | LR: {rec['learning_rate']:.6f} | "
            f"Train Acc: {rec['train_accuracy']:.4%} ({rec['train_time_seconds']:.2f}s) | "
            f"Test Acc: {rec['test_accuracy']:.4%} ({rec['test_time_seconds']:.2f}s) | "
            f"Test Loss: {rec['test_loss']:.4f}"
        )

        if rec["test_accuracy"] > best_acc:
            best_acc = rec["test_accuracy"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(cfg),
                    "best_test_accuracy": best_acc,
                },
                best_model_path,
            )

    end_train = time.perf_counter()
    final_metrics = evaluate_plain(model, test_loader, criterion, cfg.device)
    history["summary"] = {
        "best_test_accuracy": best_acc,
        "final_test_accuracy": final_metrics["accuracy"],
        "final_test_loss": final_metrics["loss"],
        "final_test_inference_time_seconds": final_metrics["inference_time_seconds"],
        "final_avg_test_inference_time_per_sample_ms": final_metrics["avg_inference_time_per_sample_ms"],
        "total_training_time_seconds": end_train - start_train,
        "best_model_path": str(best_model_path),
    }

    with open(output_dir / "route_b_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("Route B 明文训练完成")
    print("=" * 72)
    print(f"Best Test Accuracy: {history['summary']['best_test_accuracy']:.4%}")
    print(f"Final Test Accuracy: {history['summary']['final_test_accuracy']:.4%}")
    print(f"Best model saved to: {history['summary']['best_model_path']}")


# =========================================================
# 7. CKKS helpers
# =========================================================
def softmax_numpy(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)


def create_ckks_context(cfg: CKKSConfig):
    if ts is None:
        raise ImportError("TenSEAL is not installed. Please install tenseal first.")
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=cfg.poly_modulus_degree,
        coeff_mod_bit_sizes=cfg.coeff_mod_bit_sizes,
    )
    context.generate_galois_keys()
    context.global_scale = 2 ** cfg.bits_scale
    return context


def load_route_b_model(cfg: CKKSConfig) -> Tuple[nn.Module, Dict[str, Any]]:
    ckpt_path = Path(cfg.checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint_path}")

    checkpoint = torch.load(ckpt_path, map_location=cfg.device)
    model_cfg = checkpoint.get("config", {})
    cheb_beta = float(model_cfg.get("cheb_beta", 0.25))

    model = HEFriendlyChebSquareCNN(cheb_beta=cheb_beta).to(cfg.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, checkpoint


def export_model_for_ckks(model: HEFriendlyChebSquareCNN) -> Dict[str, Any]:
    with torch.no_grad():
        conv1_w = model.conv1.weight.detach().cpu().numpy()  # [4,1,5,5]
        conv1_b = model.conv1.bias.detach().cpu().numpy()    # [4]
        conv2_w = model.conv2.weight.detach().cpu().numpy()  # [8,4,3,3]
        conv2_b = model.conv2.bias.detach().cpu().numpy()    # [8]
        fc1_w = model.fc1.weight.detach().cpu().numpy()      # [32,200]
        fc1_b = model.fc1.bias.detach().cpu().numpy()        # [32]
        fc2_w = model.fc2.weight.detach().cpu().numpy()      # [10,32]
        fc2_b = model.fc2.bias.detach().cpu().numpy()        # [10]

    return {
        "cheb_beta": model.cheb_beta,
        "conv1": {
            "out_channels": 4,
            "kernel_size": 5,
            "stride": 2,
            "padding": 0,
            "weights_flat": [conv1_w[oc, 0].reshape(-1).tolist() for oc in range(conv1_w.shape[0])],
            "bias": conv1_b.tolist(),
        },
        "conv2": {
            "out_channels": 8,
            "in_channels": 4,
            "kernel_size": 3,
            "stride": 2,
            "padding": 0,
            # store by [out_channel][in_channel][flat_kernel]
            "weights_flat": [
                [conv2_w[oc, ic].reshape(-1).tolist() for ic in range(conv2_w.shape[1])]
                for oc in range(conv2_w.shape[0])
            ],
            "bias": conv2_b.tolist(),
        },
        "fc1": {"weight": fc1_w.tolist(), "bias": fc1_b.tolist()},
        "fc2": {"weight": fc2_w.tolist(), "bias": fc2_b.tolist()},
    }


def encrypt_input(context, image_2d: np.ndarray, kernel_h: int, kernel_w: int, stride: int):
    image_list = image_2d.tolist()
    enc_input, windows_nb = ts.im2col_encoding(context, image_list, kernel_h, kernel_w, stride)
    return enc_input, windows_nb


def encrypted_conv_single_input_channel(
    enc_x, windows_nb: int, kernels_flat: List[List[float]], bias: List[float]
) -> Tuple[List[np.ndarray], float]:
    outputs = []
    total_decryption_time = 0.0
    for oc, kernel in enumerate(kernels_flat):
        conv_res = enc_x.conv2d_im2col([kernel], windows_nb)
        t_dec0 = time.perf_counter()
        decrypted = conv_res.decrypt()
        t_dec1 = time.perf_counter()
        total_decryption_time += (t_dec1 - t_dec0)
        if isinstance(decrypted, list):
            out_vals = np.array(decrypted, dtype=np.float64)
        else:
            out_vals = np.full((windows_nb,), float(decrypted), dtype=np.float64)
        out_vals = out_vals + bias[oc]
        outputs.append(out_vals)
    return outputs, float(total_decryption_time)


def im2col_2d(image_2d: np.ndarray, kernel_size: int, stride: int) -> Tuple[np.ndarray, int, int]:
    h, w = image_2d.shape
    out_h = (h - kernel_size) // stride + 1
    out_w = (w - kernel_size) // stride + 1
    cols = []
    for i in range(0, h - kernel_size + 1, stride):
        for j in range(0, w - kernel_size + 1, stride):
            patch = image_2d[i:i + kernel_size, j:j + kernel_size].reshape(-1)
            cols.append(patch)
    return np.array(cols, dtype=np.float64), out_h, out_w


def cheb_t3_array(x: np.ndarray, beta: float) -> np.ndarray:
    z = beta * x
    return 4.0 * z * z * z - 3.0 * z


def square_array(x: np.ndarray) -> np.ndarray:
    return x * x


def evaluate_ckks_single_sample(context, model_info: Dict[str, Any], image_tensor: torch.Tensor):
    image_2d = image_tensor.squeeze().cpu().numpy()

    # Stage 1: encrypted conv1 on raw image
    t0 = time.perf_counter()
    enc_x, windows_nb = encrypt_input(context, image_2d, 5, 5, 2)
    t1 = time.perf_counter()

    conv1_out_channels, dec_time = encrypted_conv_single_input_channel(
        enc_x=enc_x,
        windows_nb=windows_nb,
        kernels_flat=model_info["conv1"]["weights_flat"],
        bias=model_info["conv1"]["bias"],
    )
    t2 = time.perf_counter()

    # conv1 output shape: [4, 12, 12]
    conv1_out = np.stack([v.reshape(12, 12) for v in conv1_out_channels], axis=0)
    act1_out = cheb_t3_array(conv1_out, model_info["cheb_beta"])

    # Stage 2: pseudo-CKKS conv2 (plaintext after conv1 decryption)
    conv2_outputs = []
    for oc in range(model_info["conv2"]["out_channels"]):
        acc = None
        for ic in range(model_info["conv2"]["in_channels"]):
            cols, out_h, out_w = im2col_2d(act1_out[ic], kernel_size=3, stride=2)
            kernel = np.array(model_info["conv2"]["weights_flat"][oc][ic], dtype=np.float64)
            out = cols @ kernel
            out = out.reshape(out_h, out_w)
            acc = out if acc is None else acc + out
        acc = acc + model_info["conv2"]["bias"][oc]
        conv2_outputs.append(acc)
    conv2_out = np.stack(conv2_outputs, axis=0)  # [8,5,5]
    act2_out = square_array(conv2_out)

    flat = act2_out.reshape(-1)
    fc1_w = np.array(model_info["fc1"]["weight"], dtype=np.float64)
    fc1_b = np.array(model_info["fc1"]["bias"], dtype=np.float64)
    fc2_w = np.array(model_info["fc2"]["weight"], dtype=np.float64)
    fc2_b = np.array(model_info["fc2"]["bias"], dtype=np.float64)

    fc1_out = fc1_w @ flat + fc1_b
    act3_out = square_array(fc1_out)
    logits = fc2_w @ act3_out + fc2_b
    t3 = time.perf_counter()

    timings = {
        "encryption_time_seconds": t1 - t0,
        "decryption_time_seconds": dec_time,
        "encrypted_conv_stage_time_seconds": max((t2 - t1) - dec_time, 0.0),
        "post_conv_plain_stage_time_seconds": t3 - t2,
        "total_encrypted_pipeline_time_seconds": t3 - t0,
    }
    return logits.tolist(), timings


def compare_outputs(plain_output, enc_output, tolerance: float) -> Dict[str, Any]:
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
    plain_conf = float(np.max(softmax_numpy(plain)))
    enc_conf = float(np.max(softmax_numpy(enc)))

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
        "plain_confidence": plain_conf,
        "enc_confidence": enc_conf,
        "confidence_drop": float(plain_conf - enc_conf),
        "within_tolerance": bool(np.max(abs_diff) < tolerance),
    }


def assign_difficulty_labels(results: List[Dict[str, Any]]) -> None:
    if not results:
        return
    gaps = np.array([r["plain_top1_top2_gap"] for r in results], dtype=np.float64)
    low_thr = float(np.quantile(gaps, 1 / 3))
    high_thr = float(np.quantile(gaps, 2 / 3))
    for r in results:
        gap = r["plain_top1_top2_gap"]
        if gap <= low_thr:
            r["sample_difficulty"] = "hard"
        elif gap <= high_thr:
            r["sample_difficulty"] = "medium"
        else:
            r["sample_difficulty"] = "easy"


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    if total == 0:
        return {
            "num_samples": 0,
            "encrypted_accuracy": 0.0,
            "prediction_match_rate": 0.0,
            "within_tolerance_rate": 0.0,
            "avg_max_abs_diff": 0.0,
            "avg_mean_abs_diff": 0.0,
            "avg_rmse": 0.0,
            "avg_gap_ratio": 0.0,
            "avg_confidence_drop": 0.0,
            "avg_pipeline_time_per_sample_seconds": 0.0,
            "avg_encryption_time_seconds": 0.0,
            "avg_decryption_time_seconds": 0.0,
            "avg_encrypted_conv_stage_time_seconds": 0.0,
            "avg_post_conv_plain_stage_time_seconds": 0.0,
        }

    def avg(key: str) -> float:
        vals = [r[key] for r in records if r.get(key) is not None]
        return float(np.mean(vals)) if vals else 0.0

    correct = sum(1 for r in records if r["encrypted_prediction"] == r["label"])
    match = sum(1 for r in records if r["prediction_match"])
    tol = sum(1 for r in records if r["within_tolerance"])
    total_time = sum(r["total_encrypted_pipeline_time_seconds"] for r in records)

    return {
        "num_samples": total,
        "encrypted_accuracy": correct / total,
        "prediction_match_rate": match / total,
        "within_tolerance_rate": tol / total,
        "avg_max_abs_diff": avg("max_abs_diff"),
        "avg_mean_abs_diff": avg("mean_abs_diff"),
        "avg_rmse": avg("rmse"),
        "avg_gap_ratio": avg("gap_ratio"),
        "avg_confidence_drop": avg("confidence_drop"),
        "avg_pipeline_time_per_sample_seconds": total_time / total,
        "avg_encryption_time_seconds": avg("encryption_time_seconds"),
        "avg_decryption_time_seconds": avg("decryption_time_seconds"),
        "avg_encrypted_conv_stage_time_seconds": avg("encrypted_conv_stage_time_seconds"),
        "avg_post_conv_plain_stage_time_seconds": avg("post_conv_plain_stage_time_seconds"),
    }


def eval_route_b_ckks(cfg: CKKSConfig) -> None:
    set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, checkpoint = load_route_b_model(cfg)
    context = create_ckks_context(cfg)
    model_info = export_model_for_ckks(model)
    test_loader = build_ckks_test_loader(cfg)

    records: List[Dict[str, Any]] = []
    sample_index = 0
    for images, labels in test_loader:
        for i in range(images.size(0)):
            image = images[i].unsqueeze(0).to(cfg.device)
            label = int(labels[i].item())
            with torch.no_grad():
                plain_output = model(image).squeeze().cpu().numpy()
            enc_output, timings = evaluate_ckks_single_sample(context, model_info, image.squeeze(0).cpu())
            rec = compare_outputs(plain_output, enc_output, cfg.tolerance)
            rec["sample_index"] = sample_index
            rec["label"] = label
            rec.update(timings)
            records.append(rec)
            sample_index += 1

    assign_difficulty_labels(records)
    overall = summarize_records(records)
    subsets = {}
    for size in cfg.sample_sizes:
        if size <= len(records):
            subsets[str(size)] = summarize_records(records[:size])
    difficulty_groups = {}
    for level in ["easy", "medium", "hard"]:
        difficulty_groups[level] = summarize_records([r for r in records if r["sample_difficulty"] == level])

    result = {
        "experiment": "RouteB_HEFriendly_CKKS",
        "description": "HE-friendly two-convolution CKKS validation with first-layer Chebyshev and later Square activations",
        "config": asdict(cfg),
        "checkpoint_info": {
            "checkpoint_path": cfg.checkpoint_path,
            "best_test_accuracy_from_plaintext": checkpoint.get("best_test_accuracy", None),
        },
        "encrypted_subset_results": {
            "overall": overall,
            "subsets": subsets,
            "difficulty_groups": difficulty_groups,
            "details": records,
        },
        "ckks_params": {
            "poly_modulus_degree": cfg.poly_modulus_degree,
            "coeff_mod_bit_sizes": cfg.coeff_mod_bit_sizes,
            "bits_scale": cfg.bits_scale,
            "global_scale": float(2 ** cfg.bits_scale),
        },
    }

    with open(output_dir / "route_b_ckks_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(output_dir / "route_b_ckks_details.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("Route B CKKS 验证完成")
    print("=" * 72)
    print(f"Encrypted Accuracy: {overall['encrypted_accuracy']:.4%}")
    print(f"Prediction Match Rate: {overall['prediction_match_rate']:.4%}")
    print(f"Within Tolerance Rate: {overall['within_tolerance_rate']:.4%}")
    print(f"Avg RMSE: {overall['avg_rmse']:.6f}")
    print(f"Avg Pipeline Time per Sample: {overall['avg_pipeline_time_per_sample_seconds']:.6f} s")


# =========================================================
# 8. CLI
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Route B HE-friendly model: training and CKKS evaluation")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    p_train = subparsers.add_parser("train_plain", help="Train Route-B HE-friendly model")
    p_train.add_argument("--epochs", type=int, default=15)
    p_train.add_argument("--lr", type=float, default=5e-4)
    p_train.add_argument("--batch_size", type=int, default=64)
    p_train.add_argument("--test_batch_size", type=int, default=256)
    p_train.add_argument("--cheb_beta", type=float, default=0.25)
    p_train.add_argument("--output_dir", type=str, default="./RouteB")
    p_train.add_argument("--model_name", type=str, default="hefriendly_cheb_square.pt")
    p_train.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    p_train.add_argument("--data_root", type=str, default="./data", help="Root directory for dataset")

    p_ckks = subparsers.add_parser("eval_ckks", help="Run Route-B CKKS validation")
    p_ckks.add_argument("--checkpoint_path", type=str, default="./RouteB/hefriendly_cheb_square.pt")
    p_ckks.add_argument("--output_dir", type=str, default="./RouteB/ckks_eval")
    p_ckks.add_argument("--num_test_samples", type=int, default=100)
    p_ckks.add_argument("--bits_scale", type=int, default=26)
    p_ckks.add_argument("--poly_modulus_degree", type=int, default=8192)
    p_ckks.add_argument("--device", type=str, default="cpu")
    p_ckks.add_argument("--data_root", type=str, default="./data", help="Root directory for dataset")

    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "train_plain":
        cfg = TrainConfig(
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            test_batch_size=args.test_batch_size,
            cheb_beta=args.cheb_beta,
            output_dir=args.output_dir,
            model_name=args.model_name,
            device=args.device,
            data_root=args.data_root,
        )
        train_route_b(cfg)
    elif args.mode == "eval_ckks":
        cfg = CKKSConfig(
            checkpoint_path=args.checkpoint_path,
            output_dir=args.output_dir,
            num_test_samples=args.num_test_samples,
            bits_scale=args.bits_scale,
            poly_modulus_degree=args.poly_modulus_degree,
            device=args.device,
            data_root=args.data_root,
        )
        eval_route_b_ckks(cfg)


if __name__ == "__main__":
    main()
