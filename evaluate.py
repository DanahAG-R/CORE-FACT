"""
evaluate.py — CORE-FACT Evaluation
Reproduces Table 3 and Table 9 from the paper.
Metrics: Accuracy, Precision, Recall, F1, AUC-ROC, Latency (ms)
Also saves confusion matrix and ROC curve images.
"""

import os, time, argparse
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import BEST_MODEL_PATH, RESULTS_DIR, SEED
from model  import COREFACTModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)


def load_model(checkpoint_path: str) -> COREFACTModel:
    ckpt  = torch.load(checkpoint_path, map_location=DEVICE)
    model = COREFACTModel().to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"Loaded checkpoint from round {ckpt['round']}  (val_acc={ckpt['val_acc']:.4f})")
    return model


@torch.no_grad()
def run_evaluation(model: COREFACTModel, loader):
    """Run inference over test set, collect predictions and timings."""
    all_preds, all_probs, all_labels = [], [], []
    latencies = []

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attn_mask = batch["attention_mask"].to(DEVICE)
        labels    = batch["label"].numpy()

        t0 = time.perf_counter()
        logit, _ = model(input_ids, attn_mask)
        torch.cuda.synchronize() if DEVICE.type == "cuda" else None
        t1 = time.perf_counter()

        probs = torch.sigmoid(logit).cpu().numpy()
        preds = (probs > 0.5).astype(int)

        all_preds.extend(preds.tolist())
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.tolist())
        # Latency in ms per sample
        batch_ms = (t1 - t0) * 1000 / max(len(labels), 1)
        latencies.append(batch_ms)

    return np.array(all_labels), np.array(all_preds), np.array(all_probs), np.mean(latencies)


def print_results_table(dataset_name: str, labels, preds, probs, latency_ms):
    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec  = recall_score(labels, preds,    zero_division=0)
    f1   = f1_score(labels, preds,        zero_division=0)
    try:
        auc = roc_auc_score(labels, probs)
    except Exception:
        auc = float("nan")

    header = f"\n{'='*60}\n CORE-FACT Results — {dataset_name.upper()} (Table 3)\n{'='*60}"
    print(header)
    print(f"  Accuracy  : {acc:.4f}   (paper: LIAR 0.947 / FEVER 0.963)")
    print(f"  Precision : {prec:.4f}  (paper: LIAR 0.943 / FEVER 0.960)")
    print(f"  Recall    : {rec:.4f}   (paper: LIAR 0.950 / FEVER 0.966)")
    print(f"  F1-Score  : {f1:.4f}   (paper: LIAR 0.946 / FEVER 0.961)")
    print(f"  AUC-ROC   : {auc:.4f}   (paper: LIAR 0.984 / FEVER 0.991)")
    print(f"  Latency   : {latency_ms:.1f} ms/sample  (paper: 48.9 ms)")
    print("="*60)
    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "auc": auc, "latency_ms": latency_ms}


def save_confusion_matrix(labels, preds, dataset_name: str):
    """Save confusion matrix as PNG (Figure 5 in paper)."""
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["False", "True"], yticklabels=["False", "True"])
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual",    fontsize=11)
    ax.set_title(f"CORE-FACT Confusion Matrix — {dataset_name.upper()}", fontsize=12)
    path = os.path.join(RESULTS_DIR, f"confusion_matrix_{dataset_name}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved: {path}")


def save_roc_curve(labels, probs, dataset_name: str):
    """Save ROC curve as PNG (Figure 6 in paper)."""
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"CORE-FACT (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {dataset_name.upper()}")
    ax.legend(loc="lower right")
    path = os.path.join(RESULTS_DIR, f"roc_curve_{dataset_name}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ROC curve saved: {path}")


def main(dataset_name: str = "liar", checkpoint: str = BEST_MODEL_PATH):
    model = load_model(checkpoint)

    if dataset_name == "liar":
        from dataset import get_liar_loaders
        _, _, test_loader = get_liar_loaders()
    else:
        from dataset import get_fever_loaders
        _, _, test_loader = get_fever_loaders()

    print(f"\nRunning evaluation on {dataset_name.upper()} test set ...")
    labels, preds, probs, latency_ms = run_evaluation(model, test_loader)

    metrics = print_results_table(dataset_name, labels, preds, probs, latency_ms)
    save_confusion_matrix(labels, preds, dataset_name)
    save_roc_curve(labels, probs, dataset_name)

    # Save metrics JSON
    import json
    out_path = os.path.join(RESULTS_DIR, f"metrics_{dataset_name}.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics JSON saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    default="liar", choices=["liar","fever"])
    parser.add_argument("--checkpoint", default=BEST_MODEL_PATH)
    args = parser.parse_args()
    main(args.dataset, args.checkpoint)
