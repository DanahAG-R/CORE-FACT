"""
config.py — CORE-FACT Configuration
Paper: "Causal Optimization and Reliability-Enhanced Fact-Tracking: An NLP
Approach to Detecting Misinformation in Decentralized Online Social Behavior"
Published in: Information, Mdpi, 2026
"""

import os

# ─────────────────────────────────────────────
# Section 4 — Dataset Settings
# ─────────────────────────────────────────────
LIAR_DATASET_NAME   = "LIAR"
LIAR_KAGGLE_URL     = "https://www.kaggle.com/datasets/doanquanvietnamca/liar-dataset"
FEVER_DATASET_NAME  = "FEVER"
FEVER_KAGGLE_URL    = "https://www.kaggle.com/datasets/himanshu911/fevercsv"

DATA_DIR            = os.path.join(os.path.dirname(__file__), "data")
LIAR_DIR            = os.path.join(DATA_DIR, "liar")
FEVER_DIR           = os.path.join(DATA_DIR, "fever")

# ─────────────────────────────────────────────
# Section 4 — Model Architecture (Appendix A)
# ─────────────────────────────────────────────
ENCODER_MODEL       = "roberta-large"          # Section 4: RoBERTa-large (355M params)
ENCODER_DIM         = 768                       # RoBERTa-large hidden size
CAUSAL_HIDDEN_DIM   = 64                        # Section 3.2: d=64 causal embedding dim
NUM_ATTENTION_HEADS = 8                         # Section 4: 8-head causal attention
KNOWLEDGE_DIM       = 64                        # TransE embedding dimension (dk)
MLP_HIDDEN_DIM      = 256                       # Projection MLP hidden dimension
DROPOUT             = 0.1                       # Dropout rate

# ─────────────────────────────────────────────
# Section 4 — Federated Learning Settings
# ─────────────────────────────────────────────
NUM_NODES           = 20                        # N=20 participating nodes (Section 4)
GLOBAL_ITERATIONS   = 200                       # T=200 communication rounds (Section 4)
LOCAL_EPOCHS        = 5                         # Local epochs per round (Section 4)
BATCH_SIZE          = 32                        # Per-node batch size (Section 4)

# ─────────────────────────────────────────────
# Section 4 — Optimization (Appendix A)
# ─────────────────────────────────────────────
LEARNING_RATE       = 2e-5                      # η0=2×10^-5, cosine annealing (Section 4)
WEIGHT_DECAY        = 1e-4                      # λ=10^-4 regularization (Section 4)
OPTIMIZER           = "AdamW"                   # AdamW optimizer (Section 4)
SCHEDULER           = "cosine_annealing"        # Cosine annealing LR schedule

# ─────────────────────────────────────────────
# Section 3.3 — Trust & Reliability Settings
# ─────────────────────────────────────────────
TRUST_MOMENTUM      = 0.9                       # β=0.9 trust score momentum (Eq. 6)
QUALITY_SENSITIVITY = 0.1                       # γ=0.1 quality sensitivity (Eq. 7)
MIN_TRUST_THRESHOLD = 0.3                       # τ_min=0.3 Byzantine filter (Eq. 8)
TRUST_ADAPT_XI      = 0.1                       # ξ trust-based LR adaptation (Eq. 10)
EDGE_THRESHOLD      = 0.3                       # τ_edge for DAG binarization

# ─────────────────────────────────────────────
# Section 3.5 — Privacy Settings
# ─────────────────────────────────────────────
DP_EPSILON          = 1.0                       # ε=1.0 differential privacy budget
DP_DELTA            = 1e-5                      # δ=10^-5 privacy failure probability
DP_CLIP_NORM        = 1.0                       # L2 gradient clipping bound C=1.0
# σ_dp computed dynamically from ε, δ in privacy module

# ─────────────────────────────────────────────
# Section 3.2 — Causal Graph Settings
# ─────────────────────────────────────────────
DAG_MU              = 0.1                       # μ DAG constraint penalty (Eq. 5)
DAG_LAMBDA_REG      = 1e-2                      # Regularization in ELBO
MAX_EVIDENCE_K      = 5                         # Max evidence sentences per claim

# ─────────────────────────────────────────────
# Section 3.4 — AFTM / Temporal Settings
# ─────────────────────────────────────────────
TEMPORAL_SIGMA      = 365.0                     # σ_t temporal decay (days) (Eq. 11)
KG_EMBED_DIM        = 64                        # TransE knowledge-graph embed dim

# ─────────────────────────────────────────────
# Section 4 — Non-IID Partitioning
# ─────────────────────────────────────────────
DIRICHLET_ALPHA     = 0.5                       # Dirichlet α=0.5 for non-IID split

# ─────────────────────────────────────────────
# Paths — Checkpoints & Results
# ─────────────────────────────────────────────
CHECKPOINT_DIR      = os.path.join(os.path.dirname(__file__), "checkpoints")
RESULTS_DIR         = os.path.join(os.path.dirname(__file__), "results")
BEST_MODEL_PATH     = os.path.join(CHECKPOINT_DIR, "core_fact_best.pt")
LAST_MODEL_PATH     = os.path.join(CHECKPOINT_DIR, "core_fact_last.pt")
TENSORBOARD_DIR     = os.path.join(RESULTS_DIR, "tensorboard")

# ─────────────────────────────────────────────
# Hardware
# ─────────────────────────────────────────────
NUM_GPUS            = 4                         # Section 4: 4× NVIDIA A100 40GB
SEED                = 42

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR,    exist_ok=True)
os.makedirs(DATA_DIR,       exist_ok=True)
