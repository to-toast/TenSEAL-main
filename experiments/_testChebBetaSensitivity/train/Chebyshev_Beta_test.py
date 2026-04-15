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
class PlainTrainConfig:
    seed: int = 42
    batch_size: int = 64
    test_batch_size: int = 256
    epochs: int = 15
    lr: float = 5e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 5.0
    data_root: str = "./data"
    output_root: str = "./cheb_beta_sensitivity"
    num_workers: int = 2
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    beta_values: List[float] = None

    def __post_init__(self):
        if self.beta_values is None:
            self.beta_values = [0.15, 0.20, 0.25, 0.30, 0.35]


@dataclass
class CKKSEvalConfig:
    seed: int = 42
    data_root: str = "./data"
    output_root: str = "./cheb_beta_sensitivity"
    num_workers: int = 2
    device: str = "cpu"
    test_batch_size: int = 16
    num_test_samples: int = 200
    sample_sizes: List[int] = None
    tolerance: float = 0.2
    beta_values: List[float] = None

    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: List[int] = None
    bits_scale: int = 26

    def __post_init__(self):
        if self.beta_values is None:
            self.beta_values = [0.15, 0.20, 0.25, 0.30, 0.35]
        if self.sample_sizes is None:
            default_sizes = [10, 20, 50, 100, 200]
            self.sample_sizes = [s for s in default_sizes if s <= self.num_test_samples]
            if not self.sample_sizes:
                self.sample_sizes = [self.num_test_samples]
        if self.coeff_mod_bit_sizes is None:
            self.coeff_mod_bit_sizes = [31] + [self.bits_scale] * 6 + [31]


# =========================================================
# 3. Model definition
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


class ChebFirstSquareCNN(nn.Module):
    def __init__(self, cheb_beta: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=7, stride=3, padding=0)
        self.act1 = ScaledChebyshevT3(beta=cheb_beta)
        self.fc1 = nn.Linear(4 * 8 * 8, 64)
        self.act2 = SquareActivation()
        self.fc2 = nn.Linear(64, 10)
        self.cheb_beta = float(cheb_beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.conv1(x))
        x = torch.flatten(x, 1)
        x = self.act2(self.fc1(x))
        x = self.fc2(x)
        return x


# =========================================================
# 4. Data
# =========================================================
def build_plain_dataloaders(cfg: PlainTrainConfig) -> Tuple[DataLoader, DataLoader]:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST(root=cfg.data_root, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=cfg.data_root, train=False, download=True, transform=transform)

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


def build_ckks_test_loader(cfg: CKKSEvalConfig) -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_dataset = datasets.MNIST(root=cfg.data_root, train=False, download=True, transform=transform)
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
# 5. Plain training helpers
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


# =========================================================
# 6. CKKS helpers
# =========================================================
def softmax_numpy(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def create_ckks_context(cfg: CKKSEvalConfig):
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


def export_model_for_ckks(model: ChebFirstSquareCNN) -> Dict[str, Any]:
    with torch.no_grad():
        conv_weight = model.conv1.weight.detach().cpu().numpy()
        conv_bias = model.conv1.bias.detach().cpu().numpy()
        fc1_weight = model.fc1.weight.detach().cpu().numpy()
        fc1_bias = model.fc1.bias.detach().cpu().numpy()
        fc2_weight = model.fc2.weight.detach().cpu().numpy()
        fc2_bias = model.fc2.bias.detach().cpu().numpy()

    conv_weights_flat = [conv_weight[oc, 0].reshape(-1).tolist() for oc in range(conv_weight.shape[0])]
    return {
        "cheb_beta": model.cheb_beta,
        "conv1": {
            "out_channels": 4,
            "kernel_size": 7,
            "stride": 3,
            "padding": 0,
            "weights_flat": conv_weights_flat,
            "bias": conv_bias.tolist(),
        },
        "fc1": {"weight": fc1_weight.tolist(), "bias": fc1_bias.tolist()},
        "fc2": {"weight": fc2_weight.tolist(), "bias": fc2_bias.tolist()},
    }


def encrypt_input(context, image_2d: np.ndarray, kernel_h: int, kernel_w: int, stride: int):
    image_list = image_2d.tolist()
    enc_input, windows_nb = ts.im2col_encoding(context, image_list, kernel_h, kernel_w, stride)
    return enc_input, windows_nb


def encrypted_conv1(enc_x, windows_nb: int, conv_info: Dict[str, Any]) -> List[float]:
    outputs = []
    for oc in range(conv_info["out_channels"]):
        kernel = conv_info["weights_flat"][oc]
        conv_res = enc_x.conv2d_im2col([kernel], windows_nb)
        decrypted = conv_res.decrypt()
        if isinstance(decrypted, list):
            out_vals = np.array(decrypted, dtype=np.float64)
        else:
            out_vals = np.full((windows_nb,), float(decrypted), dtype=np.float64)
        out_vals = out_vals + conv_info["bias"][oc]
        outputs.append(out_vals)
    return np.concatenate(outputs, axis=0).tolist()


def cheb_t3_list(x: List[float], beta: float) -> List[float]:
    arr = np.asarray(x, dtype=np.float64)
    z = beta * arr
    return (4.0 * z * z * z - 3.0 * z).tolist()


def square_list(x: List[float]) -> List[float]:
    arr = np.asarray(x, dtype=np.float64)
    return (arr * arr).tolist()


def fc_forward_list(x: List[float], weight: List[List[float]], bias: List[float]) -> List[float]:
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    b_arr = np.asarray(bias, dtype=np.float64)
    return (w_arr @ x_arr + b_arr).tolist()


def evaluate_ckks_single_sample(context, model_info: Dict[str, Any], image_tensor: torch.Tensor):
    image_2d = image_tensor.squeeze().cpu().numpy()
    conv1 = model_info["conv1"]

    t0 = time.perf_counter()
    enc_x, windows_nb = encrypt_input(context, image_2d, conv1["kernel_size"], conv1["kernel_size"], conv1["stride"])
    t1 = time.perf_counter()

    conv_out = encrypted_conv1(enc_x, windows_nb, conv1)
    t2 = time.perf_counter()

    act1_out = cheb_t3_list(conv_out, model_info["cheb_beta"])
    fc1_out = fc_forward_list(act1_out, model_info["fc1"]["weight"], model_info["fc1"]["bias"])
    act2_out = square_list(fc1_out)
    fc2_out = fc_forward_list(act2_out, model_info["fc2"]["weight"], model_info["fc2"]["bias"])
    t3 = time.perf_counter()

    timings = {
        "encryption_time_seconds": t1 - t0,
        "encrypted_conv_stage_time_seconds": t2 - t1,
        "post_conv_plain_stage_time_seconds": t3 - t2,
        "total_pipeline_time_seconds": t3 - t0,
    }
    return fc2_out, timings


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
            "avg_encrypted_conv_stage_time_seconds": 0.0,
            "avg_post_conv_plain_stage_time_seconds": 0.0,
        }

    def avg(key: str) -> float:
        vals = [r[key] for r in records if r.get(key) is not None]
        return float(np.mean(vals)) if vals else 0.0

    correct = sum(1 for r in records if r["encrypted_prediction"] == r["label"])
    match = sum(1 for r in records if r["prediction_match"])
    tol = sum(1 for r in records if r["within_tolerance"])
    total_time = sum(r["total_pipeline_time_seconds"] for r in records)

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
        "avg_encrypted_conv_stage_time_seconds": avg("encrypted_conv_stage_time_seconds"),
        "avg_post_conv_plain_stage_time_seconds": avg("post_conv_plain_stage_time_seconds"),
    }


# =========================================================
# 7. Plain experiment for one beta
# =========================================================
def train_one_beta(beta: float, cfg: PlainTrainConfig) -> Dict[str, Any]:
    set_seed(cfg.seed)
    train_loader, test_loader = build_plain_dataloaders(cfg)

    beta_tag = f"beta_{beta:.2f}".replace(".", "p")
    beta_dir = Path(cfg.output_root) / beta_tag
    beta_dir.mkdir(parents=True, exist_ok=True)

    model = ChebFirstSquareCNN(cheb_beta=beta).to(cfg.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history: Dict[str, Any] = {
        "experiment": "ChebBetaSensitivity_Plaintext",
        "beta": beta,
        "config": asdict(cfg),
        "epochs": [],
    }

    best_acc = 0.0
    best_model_path = beta_dir / f"cheb_beta_{beta_tag}.pt"
    training_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device, cfg.grad_clip_norm)
        test_metrics = evaluate_plain(model, test_loader, criterion, cfg.device)
        scheduler.step()
        epoch_end = time.perf_counter()

        rec = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_inference_time_seconds": test_metrics["inference_time_seconds"],
            "avg_test_inference_time_per_sample_ms": test_metrics["avg_inference_time_per_sample_ms"],
            "epoch_time_seconds": epoch_end - epoch_start,
        }
        history["epochs"].append(rec)

        print(
            f"[beta={beta:.2f}] Epoch [{epoch}/{cfg.epochs}] | LR: {rec['learning_rate']:.6f} | "
            f"Train Acc: {rec['train_accuracy']:.4%} | Test Acc: {rec['test_accuracy']:.4%} | Test Loss: {rec['test_loss']:.4f}"
        )

        if rec["test_accuracy"] > best_acc:
            best_acc = rec["test_accuracy"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {**asdict(cfg), "cheb_beta": beta},
                    "best_test_accuracy": best_acc,
                    "beta": beta,
                },
                best_model_path,
            )

    training_end = time.perf_counter()
    final_metrics = evaluate_plain(model, test_loader, criterion, cfg.device)
    history["summary"] = {
        "beta": beta,
        "best_test_accuracy": best_acc,
        "final_test_accuracy": final_metrics["accuracy"],
        "final_test_loss": final_metrics["loss"],
        "final_test_inference_time_seconds": final_metrics["inference_time_seconds"],
        "final_avg_test_inference_time_per_sample_ms": final_metrics["avg_inference_time_per_sample_ms"],
        "total_training_time_seconds": training_end - training_start,
        "best_model_path": str(best_model_path),
    }

    with open(beta_dir / "plain_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    return history["summary"]


# =========================================================
# 8. CKKS experiment for one beta
# =========================================================
def eval_one_beta_ckks(beta: float, cfg: CKKSEvalConfig) -> Dict[str, Any]:
    set_seed(cfg.seed)
    context = create_ckks_context(cfg)
    test_loader = build_ckks_test_loader(cfg)

    beta_tag = f"beta_{beta:.2f}".replace(".", "p")
    beta_dir = Path(cfg.output_root) / beta_tag
    beta_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = beta_dir / f"cheb_beta_{beta_tag}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint for beta={beta:.2f} not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=cfg.device)
    model = ChebFirstSquareCNN(cheb_beta=beta).to(cfg.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    model_info = export_model_for_ckks(model)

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
        "experiment": "ChebBetaSensitivity_CKKS",
        "beta": beta,
        "config": asdict(cfg),
        "checkpoint_info": {
            "checkpoint_path": str(checkpoint_path),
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

    with open(beta_dir / "ckks_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(beta_dir / "ckks_details.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    return {
        "beta": beta,
        **overall,
    }


# =========================================================
# 9. Summary aggregation
# =========================================================
def save_plain_summary(results: List[Dict[str, Any]], output_root: Path) -> Path:
    path = output_root / "plain_beta_summary.csv"
    with open(path, "w", encoding="utf-8") as f:
        f.write("beta,best_test_accuracy,final_test_accuracy,final_test_loss,final_avg_test_inference_time_per_sample_ms,total_training_time_seconds,best_model_path\n")
        for r in results:
            f.write(
                f"{r['beta']},{r['best_test_accuracy']},{r['final_test_accuracy']},{r['final_test_loss']},"
                f"{r['final_avg_test_inference_time_per_sample_ms']},{r['total_training_time_seconds']},{r['best_model_path']}\n"
            )
    return path


def save_ckks_summary(results: List[Dict[str, Any]], output_root: Path) -> Path:
    path = output_root / "ckks_beta_summary.csv"
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            "beta,num_samples,encrypted_accuracy,prediction_match_rate,within_tolerance_rate,"
            "avg_max_abs_diff,avg_mean_abs_diff,avg_rmse,avg_gap_ratio,avg_confidence_drop,"
            "avg_pipeline_time_per_sample_seconds,avg_encryption_time_seconds,"
            "avg_encrypted_conv_stage_time_seconds,avg_post_conv_plain_stage_time_seconds\n"
        )
        for r in results:
            f.write(
                f"{r['beta']},{r['num_samples']},{r['encrypted_accuracy']},{r['prediction_match_rate']},{r['within_tolerance_rate']},"
                f"{r['avg_max_abs_diff']},{r['avg_mean_abs_diff']},{r['avg_rmse']},{r['avg_gap_ratio']},{r['avg_confidence_drop']},"
                f"{r['avg_pipeline_time_per_sample_seconds']},{r['avg_encryption_time_seconds']},"
                f"{r['avg_encrypted_conv_stage_time_seconds']},{r['avg_post_conv_plain_stage_time_seconds']}\n"
            )
    return path


# =========================================================
# 10. Modes
# =========================================================
def run_plain_grid(cfg: PlainTrainConfig) -> None:
    output_root = Path(cfg.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    all_results = []
    for beta in cfg.beta_values:
        print("=" * 72)
        print(f"Start plaintext training for beta={beta:.2f}")
        print("=" * 72)
        summary = train_one_beta(beta, cfg)
        all_results.append(summary)

    csv_path = save_plain_summary(all_results, output_root)
    with open(output_root / "plain_beta_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("Chebyshev beta 明文敏感性实验完成")
    print("=" * 72)
    print(f"Summary CSV: {csv_path}")



def run_ckks_grid(cfg: CKKSEvalConfig) -> None:
    output_root = Path(cfg.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    all_results = []
    for beta in cfg.beta_values:
        print("=" * 72)
        print(f"Start CKKS evaluation for beta={beta:.2f}")
        print("=" * 72)
        summary = eval_one_beta_ckks(beta, cfg)
        all_results.append(summary)

    csv_path = save_ckks_summary(all_results, output_root)
    with open(output_root / "ckks_beta_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("Chebyshev beta CKKS 敏感性实验完成")
    print("=" * 72)
    print(f"Summary CSV: {csv_path}")


# =========================================================
# 11. CLI
# =========================================================
def parse_float_list(values: str) -> List[float]:
    return [float(v.strip()) for v in values.split(",") if v.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Chebyshev beta sensitivity experiment")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    p_plain = subparsers.add_parser("plain_grid", help="Run plaintext sensitivity training over beta values")
    p_plain.add_argument("--betas", type=str, default="0.15,0.20,0.25,0.30,0.35")
    p_plain.add_argument("--epochs", type=int, default=15)
    p_plain.add_argument("--lr", type=float, default=5e-4)
    p_plain.add_argument("--batch_size", type=int, default=64)
    p_plain.add_argument("--test_batch_size", type=int, default=256)
    p_plain.add_argument("--output_root", type=str, default="./cheb_beta_sensitivity")
    p_plain.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))

    p_ckks = subparsers.add_parser("ckks_grid", help="Run CKKS sensitivity evaluation over beta values")
    p_ckks.add_argument("--betas", type=str, default="0.15,0.20,0.25,0.30,0.35")
    p_ckks.add_argument("--num_test_samples", type=int, default=200)
    p_ckks.add_argument("--bits_scale", type=int, default=26)
    p_ckks.add_argument("--poly_modulus_degree", type=int, default=8192)
    p_ckks.add_argument("--output_root", type=str, default="./cheb_beta_sensitivity")
    p_ckks.add_argument("--device", type=str, default="cpu")

    return parser.parse_args()


def main():
    args = parse_args()
    betas = parse_float_list(args.betas)

    if args.mode == "plain_grid":
        cfg = PlainTrainConfig(
            beta_values=betas,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            test_batch_size=args.test_batch_size,
            output_root=args.output_root,
            device=args.device,
        )
        run_plain_grid(cfg)

    elif args.mode == "ckks_grid":
        cfg = CKKSEvalConfig(
            beta_values=betas,
            num_test_samples=args.num_test_samples,
            bits_scale=args.bits_scale,
            poly_modulus_degree=args.poly_modulus_degree,
            output_root=args.output_root,
            device=args.device,
        )
        run_ckks_grid(cfg)


if __name__ == "__main__":
    main()
