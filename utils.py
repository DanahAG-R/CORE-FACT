"""
utils.py — CORE-FACT Utility Functions
Helpers for reproducibility, DP noise, metrics, and visualization.
"""

import os, math, random
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score as _acc, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)


# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─────────────────────────────────────────────
# Differential Privacy  (Section 3.5 — Eq. 16)
# ─────────────────────────────────────────────
def compute_dp_noise_std(epsilon: float, delta: float, sensitivity: float) -> float:
    """
    Eq. (16): σ_dp = sqrt(2 · ln(1.25/δ)) · Δ₂ / ε
    Standard Gaussian mechanism for (ε,δ)-DP.
    """
    return math.sqrt(2 * math.log(1.25 / delta)) * sensitivity / epsilon


def compute_privacy_budget(epsilon: float, delta: float, T: int) -> float:
    """
    Appendix B.2: ε_total = ε_per_round·T + log(1/δ)/(α-1)
    Approximation: ε_total ≈ ε·sqrt(2·T·log(1/δ)) (composition theorem).
    """
    return epsilon * math.sqrt(2 * T * math.log(1 / delta))


# ─────────────────────────────────────────────
# Metric Helpers
# ─────────────────────────────────────────────
def accuracy_score(preds: torch.Tensor, labels: torch.Tensor) -> float:
    return float((preds == labels).float().mean().item())


def compute_all_metrics(labels: np.ndarray, preds: np.ndarray,
                         probs: np.ndarray) -> dict:
    """Compute all metrics reported in Table 3 & Table 9."""
    acc  = _acc(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec  = recall_score(labels, preds,    zero_division=0)
    f1   = f1_score(labels, preds,        zero_division=0)
    try:
        auc = roc_auc_score(labels, probs)
    except Exception:
        auc = float("nan")
    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "auc_roc": auc}


# ─────────────────────────────────────────────
# Visualization — Figure 3: Loss convergence
# ─────────────────────────────────────────────
def plot_loss_convergence(train_losses: list, val_losses: list,
                          save_path: str, title: str = "Training Loss Convergence"):
    """Figure 3 in paper: training loss over communication rounds."""
    fig, ax = plt.subplots(figsize=(7, 4))
    rounds = list(range(1, len(train_losses) + 1))
    ax.plot(rounds, train_losses, label="CORE-FACT (Train)", color="steelblue", lw=2)
    ax.plot(rounds, val_losses,   label="CORE-FACT (Val)",   color="coral",     lw=2, ls="--")
    ax.set_xlabel("Communication Rounds", fontsize=12)
    ax.set_ylabel("Loss",                 fontsize=12)
    ax.set_title(title,                   fontsize=13)
    ax.legend(); ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ─────────────────────────────────────────────
# Visualization — Figure 4: Accuracy comparison
# ─────────────────────────────────────────────
def plot_accuracy_comparison(methods: dict, save_path: str,
                              dataset: str = "LIAR"):
    """
    Figure 4 / Table 3: bar chart comparing accuracy of all methods.
    `methods` = {"MethodName": accuracy_float, ...}
    """
    names = list(methods.keys())
    accs  = [methods[n] for n in names]
    colors = ["steelblue" if n != "CORE-FACT (Ours)" else "tomato" for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, accs, color=colors, edgecolor="gray", linewidth=0.5)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(f"Accuracy Comparison — {dataset}", fontsize=13)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{acc:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ─────────────────────────────────────────────
# Visualization — Figure 5: Byzantine accuracy degradation
# ─────────────────────────────────────────────
def plot_byzantine_resilience(results: dict, save_path: str):
    """
    Table 5 / Figure 5: Accuracy vs Byzantine fraction for each method.
    `results` = {"MethodName": [acc_0, acc_10, acc_20, acc_30, acc_40], ...}
    """
    fractions = [0, 10, 20, 30, 40]
    fig, ax = plt.subplots(figsize=(7, 5))
    styles = ["-o", "--s", "-.D", ":^", "-*"]
    for (method, accs), style in zip(results.items(), styles):
        lw = 2.5 if "CORE-FACT" in method else 1.5
        ax.plot(fractions, accs, style, label=method, lw=lw)
    ax.set_xlabel("Byzantine Fraction (%)", fontsize=12)
    ax.set_ylabel("Accuracy",              fontsize=12)
    ax.set_title("Byzantine Attack Resilience (Table 5)", fontsize=13)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ─────────────────────────────────────────────
# Augmentation Pipeline (text)
# ─────────────────────────────────────────────
def random_word_dropout(text: str, p: float = 0.1) -> str:
    """Simple word-level dropout augmentation for training robustness."""
    words = text.split()
    kept  = [w for w in words if random.random() > p]
    return " ".join(kept) if kept else text


def random_word_swap(text: str, n: int = 1) -> str:
    """Randomly swap n pairs of adjacent words."""
    words = text.split()
    for _ in range(n):
        if len(words) < 2:
            break
        i = random.randint(0, len(words) - 2)
        words[i], words[i + 1] = words[i + 1], words[i]
    return " ".join(words)
