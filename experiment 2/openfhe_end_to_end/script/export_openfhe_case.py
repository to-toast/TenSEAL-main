from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2430, 0.2610)


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def result_root() -> Path:
    return experiment_root() / "openfhe_end_to_end" / "result"


@dataclass
class ModelSpec:
    experiment_name: str
    module_dir: str
    model_class: str
    checkpoint_path: str
    result_prefix: str
    label: str


@dataclass
class ExportConfig:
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
    num_samples: int = 1
    models: list[str] = field(
        default_factory=lambda: [
            "exp01_cifar10_square_x1",
            "exp02_cifar10_square_x2",
            "exp03_cifar10_cheb_square_x2",
        ]
    )
    openfhe: dict[str, Any] = field(default_factory=dict)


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


def load_config(config_path: Path | None) -> ExportConfig:
    cfg = ExportConfig()
    if config_path is None or not config_path.exists():
        return cfg
    raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    merged = asdict(cfg)
    merged.update(raw)
    return ExportConfig(**merged)


def import_model_module(module_dir: Path):
    module_path = module_dir / "model.py"
    spec = importlib.util.spec_from_file_location(f"openfhe_{module_dir.name}_model", module_path)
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


def tensor_to_json(value: torch.Tensor | np.ndarray) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64).tolist()


def state_dict_to_json(model: torch.nn.Module) -> dict[str, Any]:
    return {name: tensor_to_json(param) for name, param in model.state_dict().items()}


def build_dataset(cfg: ExportConfig):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    dataset = datasets.CIFAR10(root=cfg.data_root, train=False, download=False, transform=transform)
    indices_path = Path(cfg.sample_indices_path)
    if indices_path.exists():
        payload = json.loads(indices_path.read_text(encoding="utf-8"))
        indices = [int(item) for item in payload["indices"][: cfg.num_samples]]
    else:
        rng = np.random.default_rng(cfg.seed)
        indices = rng.choice(len(dataset), size=cfg.num_samples, replace=False).tolist()
    return Subset(dataset, indices), indices


def capture_intermediates(model: torch.nn.Module, x: torch.Tensor) -> tuple[np.ndarray, dict[str, Any]]:
    captured: dict[str, Any] = {}
    hooks = []
    layer_names = ["conv1", "act1", "conv2", "act2", "fc1", "act3", "fc2"]

    def make_hook(name: str):
        def hook(_module, _inputs, output):
            captured[name] = tensor_to_json(output.squeeze(0))

        return hook

    for name in layer_names:
        layer = getattr(model, name, None)
        if layer is not None:
            hooks.append(layer.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        logits = model(x).squeeze(0).detach().cpu().numpy()

    for hook in hooks:
        hook.remove()

    return logits, captured


def export_model_cases(cfg: ExportConfig, spec: ModelSpec, dataset: Subset, indices: list[int]) -> Path:
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_model(spec, cfg.device)
    architecture = model.architecture_dict() if hasattr(model, "architecture_dict") else {}
    samples = []

    for local_index in range(len(dataset)):
        image, label = dataset[local_index]
        x = image.unsqueeze(0).to(cfg.device)
        logits, intermediates = capture_intermediates(model, x)
        samples.append(
            {
                "dataset": "CIFAR-10 test",
                "dataset_index": int(indices[local_index]),
                "label": int(label),
                "input_chw": tensor_to_json(image),
                "plain_logits": logits.astype(np.float64).tolist(),
                "plain_prediction": int(np.argmax(logits)),
                "intermediates": intermediates,
            }
        )

    payload = {
        "format": "openfhe_cnn_case_v1",
        "model": {
            "experiment_name": spec.experiment_name,
            "label": spec.label,
            "model_class": spec.model_class,
            "checkpoint_path": spec.checkpoint_path,
            "checkpoint_config": checkpoint.get("config", {}),
            "architecture": architecture,
            "state_dict": state_dict_to_json(model),
        },
        "openfhe": cfg.openfhe,
        "sampling": {
            "seed": cfg.seed,
            "sample_indices_path": cfg.sample_indices_path,
            "num_samples": len(samples),
            "indices": indices,
        },
        "samples": samples,
    }
    path = output_dir / f"{spec.result_prefix}_openfhe_case.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--models", nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.num_samples is not None:
        cfg.num_samples = args.num_samples
    if args.models:
        cfg.models = args.models

    set_seed(cfg.seed)
    dataset, indices = build_dataset(cfg)
    written = []
    for model_name in cfg.models:
        if model_name not in MODEL_SPECS:
            raise KeyError(f"Unknown model: {model_name}")
        written.append(export_model_cases(cfg, MODEL_SPECS[model_name], dataset, indices))

    manifest = {
        "format": "openfhe_export_manifest_v1",
        "config": asdict(cfg),
        "written": [str(path) for path in written],
    }
    manifest_path = Path(cfg.output_dir) / "openfhe_export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Exported OpenFHE cases:")
    for path in written:
        print(f"- {path}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
