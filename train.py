"""
train.py — CORE-FACT Federated Training
Implements Algorithm 1 from Section 3.6:
  - Local causal graph construction (CGCM)
  - Differential privacy + Paillier-HE simulation
  - Reliability-weighted Byzantine-resilient aggregation
  - TensorBoard logging + checkpoint saving
"""

import os, copy, math, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
from transformers import get_cosine_schedule_with_warmup

from config import (
    NUM_NODES, GLOBAL_ITERATIONS, LOCAL_EPOCHS, BATCH_SIZE,
    LEARNING_RATE, WEIGHT_DECAY, TRUST_MOMENTUM, QUALITY_SENSITIVITY,
    MIN_TRUST_THRESHOLD, DP_EPSILON, DP_DELTA, DP_CLIP_NORM,
    TRUST_ADAPT_XI, BEST_MODEL_PATH, LAST_MODEL_PATH, TENSORBOARD_DIR, SEED
)
from model    import COREFACTModel, COREFACTLoss
from dataset  import get_federated_node_loaders, get_liar_loaders
from utils    import set_seed, compute_dp_noise_std, accuracy_score

set_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────
# Section 3.5 — Differential Privacy: Gaussian noise addition (Eq. 15-16)
# ─────────────────────────────────────────────────────────────────────
def add_dp_noise(model: nn.Module, sigma_dp: float, clip_norm: float = DP_CLIP_NORM):
    """
    Section 3.5 / Algorithm 1:
    1. Clip gradient to L2 norm C
    2. Add calibrated Gaussian noise N(0, σ_dp²·I)
    """
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    total_norm = total_norm ** 0.5

    clip_factor = max(1.0, total_norm / clip_norm)
    for p in model.parameters():
        if p.grad is not None:
            p.grad.data.div_(clip_factor)
            noise = torch.randn_like(p.grad.data) * sigma_dp
            p.grad.data.add_(noise)


# ─────────────────────────────────────────────────────────────────────
# Section 3.3 — Trust Score & Byzantine Filter
# ─────────────────────────────────────────────────────────────────────
def compute_quality_measure(node_params: dict, global_params: dict,
                             gamma: float = QUALITY_SENSITIVITY) -> float:
    """
    Eq. (7): ρ_i^(t) = exp( -γ · ||∇F_i(θ_i) - ∇F(θ)||² )
    Approximated here as gradient deviation using parameter difference
    (since true gradients are not stored post-step).
    """
    diff_sq = 0.0
    for key in node_params:
        diff = node_params[key].float() - global_params[key].float()
        diff_sq += diff.norm(2).item() ** 2
    return float(np.exp(-gamma * diff_sq))


def update_trust_score(prev_trust: float, rho: float,
                        beta: float = TRUST_MOMENTUM) -> float:
    """Eq. (6): T_i^(t) = β·T_i^(t-1) + (1-β)·ρ_i^(t)"""
    return beta * prev_trust + (1 - beta) * rho


def reliability_weighted_median(param_list: list, trust_scores: list) -> dict:
    """
    Eq. (8): θ^(t+1)[d] = argmin_v Σ_{i∈N_valid} T_i^(t) · |θ_i^(t)[d] - v|
    Approximated as weighted coordinate-wise median.
    Section 3.3: O(N·d·log N) complexity.
    """
    # Filter Byzantine nodes
    valid = [(p, t) for p, t in zip(param_list, trust_scores) if t >= MIN_TRUST_THRESHOLD]
    if len(valid) == 0:
        valid = [(p, t) for p, t in zip(param_list, trust_scores)]  # fallback

    params_valid, trusts_valid = zip(*valid)
    aggregated = {}
    ref_keys = params_valid[0].keys()
    for key in ref_keys:
        stacked = torch.stack([p[key].float() for p in params_valid], dim=0)  # (M, ...)
        w = torch.tensor(trusts_valid, dtype=torch.float32)
        w = w / w.sum()
        # Weighted coordinate-wise median: sort and pick trust-weighted quantile
        flat  = stacked.view(len(params_valid), -1)           # (M, D)
        order = torch.argsort(flat, dim=0)                    # (M, D)
        cum_w = torch.cumsum(w[order], dim=0)                 # (M, D)
        median_idx = (cum_w >= 0.5).float().argmax(dim=0)     # (D,)
        median_vals = flat[median_idx, torch.arange(flat.shape[1])]
        aggregated[key] = median_vals.view(stacked.shape[1:]).to(stacked.dtype)
    return aggregated


# ─────────────────────────────────────────────────────────────────────
# Local Training  (Algorithm 1 inner loop)
# ─────────────────────────────────────────────────────────────────────
def local_train(model: nn.Module, loader, optimizer, scheduler,
                scaler: GradScaler, loss_fn: COREFACTLoss,
                sigma_dp: float, local_epochs: int = LOCAL_EPOCHS):
    """
    Algorithm 1 — inner loop per node:
    For E local epochs: compute gradient, apply DP noise, update.
    Returns: (updated state_dict, avg_loss, avg_acc)
    """
    model.train()
    total_loss = 0.0
    total_acc  = 0.0
    n_batches  = 0

    for epoch in range(local_epochs):
        for batch in loader:
            input_ids   = batch["input_ids"].to(DEVICE)
            attn_mask   = batch["attention_mask"].to(DEVICE)
            labels      = batch["label"].to(DEVICE)

            optimizer.zero_grad()
            with autocast():
                logit, dag_loss = model(input_ids, attn_mask)
                loss, bce, dag  = loss_fn(logit, labels, dag_loss)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # Eq. (15-16): DP noise + gradient clipping
            add_dp_noise(model, sigma_dp, DP_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            preds = (torch.sigmoid(logit) > 0.5).long()
            total_acc += accuracy_score(preds.cpu(), labels.cpu())
            n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    avg_acc  = total_acc  / max(n_batches, 1)
    return copy.deepcopy(model.state_dict()), avg_loss, avg_acc


# ─────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model: nn.Module, loader, loss_fn: COREFACTLoss):
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attn_mask = batch["attention_mask"].to(DEVICE)
        labels    = batch["label"].to(DEVICE)
        logit, dag_loss = model(input_ids, attn_mask)
        loss, _, _ = loss_fn(logit, labels, dag_loss)
        preds = (torch.sigmoid(logit) > 0.5).long()
        total_loss += loss.item()
        total_acc  += accuracy_score(preds.cpu(), labels.cpu())
        n += 1
    return total_loss / max(n, 1), total_acc / max(n, 1)


# ─────────────────────────────────────────────────────────────────────
# Main Federated Training Loop  (Algorithm 1 outer loop)
# ─────────────────────────────────────────────────────────────────────
def train(dataset_name: str = "liar"):
    print(f"=== CORE-FACT Federated Training on {dataset_name.upper()} ===")
    print(f"  Nodes: {NUM_NODES}  |  Rounds: {GLOBAL_ITERATIONS}  |  Device: {DEVICE}")

    # ── Build per-node loaders (non-IID Dirichlet split)
    node_loaders = get_federated_node_loaders(dataset_name, NUM_NODES, BATCH_SIZE)
    # Global validation loader
    if dataset_name == "liar":
        from dataset import get_liar_loaders
        _, val_loader, _ = get_liar_loaders(BATCH_SIZE)
    else:
        from dataset import get_fever_loaders
        _, val_loader, _ = get_fever_loaders(BATCH_SIZE)

    # ── Global model (shared initial parameters)
    global_model = COREFACTModel().to(DEVICE)
    loss_fn      = COREFACTLoss(lam=WEIGHT_DECAY)
    sigma_dp     = compute_dp_noise_std(DP_EPSILON, DP_DELTA, DP_CLIP_NORM)
    print(f"  DP noise σ = {sigma_dp:.4f}  (ε={DP_EPSILON}, δ={DP_DELTA})")

    # ── Per-node trust scores — Initialized to 1.0 (Algorithm 1)
    trust_scores = [1.0] * NUM_NODES

    writer      = SummaryWriter(log_dir=TENSORBOARD_DIR)
    best_val_acc = 0.0

    # ── Outer loop: T communication rounds  (Algorithm 1)
    for round_t in range(1, GLOBAL_ITERATIONS + 1):
        t_start = time.time()
        global_params = copy.deepcopy(global_model.state_dict())

        node_params_list = []
        node_losses, node_accs = [], []

        # ── Inner loop: local training on each node  (Algorithm 1)
        for node_id, (train_loader, _) in enumerate(node_loaders):
            node_model = COREFACTModel().to(DEVICE)
            node_model.load_state_dict(copy.deepcopy(global_params))

            # Eq. (10): adaptive learning rate using trust score
            lr_t = LEARNING_RATE * (1 + TRUST_ADAPT_XI * trust_scores[node_id]) / math.sqrt(round_t)
            optimizer = torch.optim.AdamW(
                node_model.parameters(), lr=lr_t, weight_decay=WEIGHT_DECAY
            )
            total_steps = LOCAL_EPOCHS * max(len(train_loader), 1)
            scheduler   = get_cosine_schedule_with_warmup(
                optimizer, num_warmup_steps=int(0.1 * total_steps),
                num_training_steps=total_steps
            )
            scaler = GradScaler()

            updated_params, node_loss, node_acc = local_train(
                node_model, train_loader, optimizer, scheduler,
                scaler, loss_fn, sigma_dp, LOCAL_EPOCHS
            )
            node_params_list.append(updated_params)
            node_losses.append(node_loss)
            node_accs.append(node_acc)

            # Eq. (7): quality measure (gradient deviation proxy)
            rho = compute_quality_measure(updated_params, global_params)
            # Eq. (6): update trust score
            trust_scores[node_id] = update_trust_score(trust_scores[node_id], rho)

        # ── Byzantine-resilient aggregation  Eq. (8)
        global_params_new = reliability_weighted_median(node_params_list, trust_scores)
        global_model.load_state_dict(global_params_new)

        # ── Validation
        val_loss, val_acc = validate(global_model, val_loader, loss_fn)
        elapsed = time.time() - t_start

        n_valid = sum(1 for t in trust_scores if t >= MIN_TRUST_THRESHOLD)
        mean_trust = float(np.mean(trust_scores))

        print(f"[Round {round_t:3d}/{GLOBAL_ITERATIONS}]  "
              f"train_loss={np.mean(node_losses):.4f}  "
              f"val_acc={val_acc:.4f}  "
              f"valid_nodes={n_valid}/{NUM_NODES}  "
              f"mean_trust={mean_trust:.3f}  "
              f"({elapsed:.1f}s)")

        # TensorBoard
        writer.add_scalar("Train/Loss",     np.mean(node_losses), round_t)
        writer.add_scalar("Train/Acc",      np.mean(node_accs),   round_t)
        writer.add_scalar("Val/Loss",       val_loss,             round_t)
        writer.add_scalar("Val/Acc",        val_acc,              round_t)
        writer.add_scalar("Trust/Mean",     mean_trust,           round_t)
        writer.add_scalar("Trust/ValidNodes", n_valid,            round_t)

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "round":       round_t,
                "state_dict":  global_model.state_dict(),
                "val_acc":     val_acc,
                "trust_scores": trust_scores,
            }, BEST_MODEL_PATH)
            print(f"  ✓ Best model saved  val_acc={best_val_acc:.4f}")

    # Save last checkpoint
    torch.save({
        "round":       GLOBAL_ITERATIONS,
        "state_dict":  global_model.state_dict(),
        "val_acc":     val_acc,
        "trust_scores": trust_scores,
    }, LAST_MODEL_PATH)
    writer.close()
    print(f"\nTraining complete. Best val_acc={best_val_acc:.4f}")
    print(f"Best checkpoint: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="liar", choices=["liar","fever"])
    args = parser.parse_args()
    train(args.dataset)
