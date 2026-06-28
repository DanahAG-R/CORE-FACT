"""
dataset.py — CORE-FACT Dataset Loading & Preprocessing
Paper Section 4: LIAR (12,836 claims) and FEVER (185,445 claims) datasets.

Dataset Download:
  LIAR:  https://www.kaggle.com/datasets/doanquanvietnamca/liar-dataset
  FEVER: https://www.kaggle.com/datasets/himanshu911/fevercsv

Place downloaded files as:
  data/liar/train.tsv, data/liar/valid.tsv, data/liar/test.tsv
  data/fever/fever_train.csv, data/fever/fever_val.csv, data/fever/fever_test.csv
"""

import os, csv, json, math, random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import RobertaTokenizerFast
from config import (
    LIAR_DIR, FEVER_DIR, ENCODER_MODEL, BATCH_SIZE,
    NUM_NODES, DIRICHLET_ALPHA, MAX_EVIDENCE_K, SEED
)

random.seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────
# LIAR Dataset  (Section 4)
# Labels collapsed to binary: true/mostly-true/half-true → 1
#                              false/barely-true/pants-fire → 0
# ─────────────────────────────────────────────────────────────────────
LIAR_COLUMNS = [
    "id", "label", "statement", "subjects", "speaker", "speaker_job",
    "state", "party", "barely_true_cnt", "false_cnt", "half_true_cnt",
    "mostly_true_cnt", "pants_on_fire_cnt", "context"
]
LIAR_TRUE_LABELS  = {"true", "mostly-true", "half-true"}
LIAR_FALSE_LABELS = {"false", "barely-true", "pants-fire"}


def binarize_liar_label(label: str) -> int:
    label = label.strip().lower()
    if label in LIAR_TRUE_LABELS:
        return 1
    return 0


class LIARDataset(Dataset):
    """Section 4 — LIAR dataset, binary classification."""

    def __init__(self, tsv_path: str, tokenizer, max_length: int = 128):
        self.samples = []
        with open(tsv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f, fieldnames=LIAR_COLUMNS, delimiter="\t")
            for row in reader:
                label = binarize_liar_label(row["label"])
                text  = row["statement"].strip()
                self.samples.append((text, label))
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(label, dtype=torch.long),
            "text":           text
        }


# ─────────────────────────────────────────────────────────────────────
# FEVER Dataset  (Section 4)
# Claims with SUPPORTS / REFUTES / NOT ENOUGH INFO → binary
# SUPPORTS → 1, REFUTES → 0  (NEI excluded or treated as 0)
# ─────────────────────────────────────────────────────────────────────
class FEVERDataset(Dataset):
    """Section 4 — FEVER dataset, binary veracity classification."""

    def __init__(self, csv_path: str, tokenizer, max_length: int = 128,
                 max_evidence: int = MAX_EVIDENCE_K):
        self.samples   = []
        self.tokenizer = tokenizer
        self.max_length   = max_length
        self.max_evidence = max_evidence

        df = pd.read_csv(csv_path)
        # Expected columns: claim, label, evidence (optional)
        for _, row in df.iterrows():
            label_str = str(row.get("label", "")).upper()
            if label_str == "SUPPORTS":
                label = 1
            else:
                label = 0  # REFUTES and NEI → 0

            claim    = str(row.get("claim", "")).strip()
            evidence = str(row.get("evidence", "")).strip()
            self.samples.append((claim, evidence, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        claim, evidence, label = self.samples[idx]
        # Section 3.2: encode claim and evidence jointly
        enc = self.tokenizer(
            claim, evidence,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(label, dtype=torch.long),
            "text":           claim
        }


# ─────────────────────────────────────────────────────────────────────
# Non-IID Federated Partitioning  (Section 4 — Dirichlet α=0.5)
# ─────────────────────────────────────────────────────────────────────
def dirichlet_noniid_partition(dataset: Dataset, n_nodes: int,
                                alpha: float = DIRICHLET_ALPHA,
                                seed: int = SEED):
    """
    Section 4: Partition dataset into n_nodes non-IID splits using
    Dirichlet distribution with concentration parameter α=0.5.
    """
    np.random.seed(seed)
    labels = np.array([dataset[i]["label"].item() for i in range(len(dataset))])
    n_classes = int(labels.max()) + 1
    class_indices = [np.where(labels == c)[0] for c in range(n_classes)]

    node_indices = [[] for _ in range(n_nodes)]
    for c_idx in class_indices:
        np.random.shuffle(c_idx)
        proportions = np.random.dirichlet(np.repeat(alpha, n_nodes))
        # Balance so no node gets 0 samples
        proportions = np.array([
            p * (len(node_idx) < len(c_idx))
            for p, node_idx in zip(proportions, node_indices)
        ])
        proportions = proportions / proportions.sum()
        proportions = (np.cumsum(proportions) * len(c_idx)).astype(int)[:-1]
        splits = np.split(c_idx, proportions)
        for node_id, split in enumerate(splits):
            node_indices[node_id].extend(split.tolist())

    return [Subset(dataset, indices) for indices in node_indices]


# ─────────────────────────────────────────────────────────────────────
# DataLoader Factory
# ─────────────────────────────────────────────────────────────────────
def get_liar_loaders(batch_size: int = BATCH_SIZE):
    """Return train/val/test DataLoaders for the LIAR dataset."""
    tokenizer = RobertaTokenizerFast.from_pretrained(ENCODER_MODEL)
    train_ds  = LIARDataset(os.path.join(LIAR_DIR, "train.tsv"), tokenizer)
    val_ds    = LIARDataset(os.path.join(LIAR_DIR, "valid.tsv"), tokenizer)
    test_ds   = LIARDataset(os.path.join(LIAR_DIR, "test.tsv"),  tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, val_loader, test_loader


def get_fever_loaders(batch_size: int = BATCH_SIZE):
    """Return train/val/test DataLoaders for the FEVER dataset."""
    tokenizer = RobertaTokenizerFast.from_pretrained(ENCODER_MODEL)
    train_ds  = FEVERDataset(os.path.join(FEVER_DIR, "fever_train.csv"), tokenizer)
    val_ds    = FEVERDataset(os.path.join(FEVER_DIR, "fever_val.csv"),   tokenizer)
    test_ds   = FEVERDataset(os.path.join(FEVER_DIR, "fever_test.csv"),  tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, val_loader, test_loader


def get_federated_node_loaders(dataset_name: str = "liar",
                                n_nodes: int = NUM_NODES,
                                batch_size: int = BATCH_SIZE):
    """
    Section 4: Build per-node DataLoaders with Dirichlet non-IID split.
    Returns list of (train_loader, val_loader) tuples, one per node.
    """
    tokenizer = RobertaTokenizerFast.from_pretrained(ENCODER_MODEL)
    if dataset_name.lower() == "liar":
        train_ds = LIARDataset(os.path.join(LIAR_DIR, "train.tsv"), tokenizer)
        val_ds   = LIARDataset(os.path.join(LIAR_DIR, "valid.tsv"), tokenizer)
    else:
        train_ds = FEVERDataset(os.path.join(FEVER_DIR, "fever_train.csv"), tokenizer)
        val_ds   = FEVERDataset(os.path.join(FEVER_DIR, "fever_val.csv"),   tokenizer)

    node_train_subsets = dirichlet_noniid_partition(train_ds, n_nodes)
    node_loaders = []
    for subset in node_train_subsets:
        tl = DataLoader(subset, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
        vl = DataLoader(val_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
        node_loaders.append((tl, vl))
    return node_loaders


# ─────────────────────────────────────────────────────────────────────
# Download helper  (requires kaggle CLI)
# ─────────────────────────────────────────────────────────────────────
def download_datasets():
    """
    Downloads LIAR and FEVER from Kaggle.
    Requires: pip install kaggle  AND  ~/.kaggle/kaggle.json
    """
    import subprocess
    os.makedirs(LIAR_DIR,  exist_ok=True)
    os.makedirs(FEVER_DIR, exist_ok=True)

    print("Downloading LIAR dataset ...")
    subprocess.run([
        "kaggle", "datasets", "download",
        "-d", "doanquanvietnamca/liar-dataset",
        "-p", LIAR_DIR, "--unzip"
    ], check=True)

    print("Downloading FEVER dataset ...")
    subprocess.run([
        "kaggle", "datasets", "download",
        "-d", "himanshu911/fevercsv",
        "-p", FEVER_DIR, "--unzip"
    ], check=True)

    print("Done. Place files as described in README.md.")


if __name__ == "__main__":
    download_datasets()
