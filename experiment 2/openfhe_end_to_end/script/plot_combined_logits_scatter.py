import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BATCH_DIR = Path(__file__).resolve().parent.parent / "result" / "batch_outputs"
RUN_NAME = "openfhe_stratified_100_seed42"
OUTPUT = Path(__file__).resolve().parent.parent / "result" / "batch_runs" / f"{RUN_NAME}_analysis" / f"{RUN_NAME}_logits_scatter_combined.png"

MODELS = [
    ("square_x2", "Square x2"),
    ("cheb_square_x2", "Cheb+Square x2"),
]


def parse_logits(path: Path):
    expected, encrypted = [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("expected_logits: "):
            expected.extend(float(v) for v in ast.literal_eval(line.split(": ", 1)[1]))
        elif line.startswith("encrypted_logits: "):
            encrypted.extend(float(v) for v in ast.literal_eval(line.split(": ", 1)[1]))
    return np.asarray(expected), np.asarray(encrypted)


fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))

for ax, (key, label) in zip(axes, MODELS):
    path = BATCH_DIR / f"{RUN_NAME}_{key}.txt"
    exp, enc = parse_logits(path)
    rmse = np.sqrt(np.mean((exp - enc) ** 2))
    max_abs = np.max(np.abs(exp - enc))

    ax.scatter(exp, enc, s=8, alpha=0.6, color="steelblue")
    lo = min(exp.min(), enc.min())
    hi = max(exp.max(), enc.max())
    margin = (hi - lo) * 0.03
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
            color="black", linewidth=1, linestyle="--")
    ax.set_xlabel("Plaintext reference logits")
    ax.set_ylabel("OpenFHE encrypted logits")
    ax.set_title(f"{label}  (RMSE={rmse:.2e}, MaxErr={max_abs:.2e})")
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=8)

fig.suptitle("Encrypted vs Plaintext Logits — OpenFHE CKKS (100-sample stratified)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {OUTPUT}")
