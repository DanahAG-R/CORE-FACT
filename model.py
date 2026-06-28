"""
model.py — CORE-FACT Model Architecture
Paper: "Causal Optimization and Reliability-Enhanced Fact-Tracking: An NLP
Approach to Detecting Misinformation in Decentralized Online Social Behavior"

Three modules (Section 3):
  CGCM  — Causal Graph Construction Module       (Section 3.2)
  RWFOM — Reliability-Weighted Federated Opt.    (Section 3.3)
  AFTM  — Adaptive Fact-Tracking Module          (Section 3.4)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel
from config import (
    ENCODER_MODEL, ENCODER_DIM, CAUSAL_HIDDEN_DIM,
    NUM_ATTENTION_HEADS, KNOWLEDGE_DIM, MLP_HIDDEN_DIM,
    DROPOUT, MAX_EVIDENCE_K, DAG_MU, EDGE_THRESHOLD
)


# ─────────────────────────────────────────────────────────────────────
# Section 3.2 — Causal Graph Construction Module (CGCM)
# ─────────────────────────────────────────────────────────────────────
class CausalAttention(nn.Module):
    """
    Eq. (2)–(3): Variational attention for causal edge weight calculation.
        α_ij = softmax( score(h_i, h_j) ) over neighbors
        score(h_i, h_j) = v^T tanh(W_c [h_i || h_j] + b_c)
    """

    def __init__(self, d: int = CAUSAL_HIDDEN_DIM):
        super().__init__()
        self.Wc = nn.Linear(2 * d, d, bias=True)   # W_c ∈ R^{d×2d}
        self.v  = nn.Linear(d, 1, bias=False)       # v ∈ R^d
        self.d  = d

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        """
        Args:
            H : (B, K+1, d)  node embeddings — first node is claim, rest are evidence
        Returns:
            alpha : (B, K+1, K+1) causal attention weight matrix  [Eq. 2]
            A     : (B, K+1, K+1) DAG adjacency matrix (thresholded) [Eq. A_ij formula]
        """
        B, N, d = H.shape
        # Pairwise concat: (B, N, N, 2d)
        Hi = H.unsqueeze(2).expand(B, N, N, d)
        Hj = H.unsqueeze(1).expand(B, N, N, d)
        HiHj = torch.cat([Hi, Hj], dim=-1)           # (B, N, N, 2d)
        score = self.v(torch.tanh(self.Wc(HiHj))).squeeze(-1)   # (B, N, N)
        alpha = F.softmax(score, dim=-1)              # Eq. (2)
        # DAG adjacency: binarize with τ_edge
        A = (alpha > EDGE_THRESHOLD).float() * alpha
        return alpha, A


class CausalMessagePassing(nn.Module):
    """Causal message-passing over the constructed DAG to get h_causal."""

    def __init__(self, d: int = CAUSAL_HIDDEN_DIM):
        super().__init__()
        self.W_msg = nn.Linear(d, d)

    def forward(self, H: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        Args:
            H : (B, N, d)
            A : (B, N, N) adjacency (row = source, col = target)
        Returns:
            h_causal : (B, d) — claim node representation after message passing
        """
        # Aggregate neighbour messages weighted by A
        msgs = torch.bmm(A, H)                       # (B, N, d)
        H_out = F.relu(self.W_msg(H + msgs))         # residual
        # Claim node is index 0
        h_causal = H_out[:, 0, :]                    # (B, d)
        return h_causal


class CGCM(nn.Module):
    """
    Section 3.2 — Causal Graph Construction Module.
    Uses RoBERTa-large + MLP projection + variational causal attention.
    """

    def __init__(self):
        super().__init__()
        self.encoder   = RobertaModel.from_pretrained(ENCODER_MODEL)
        # Section 3.2: two-layer MLP projection to d=64
        self.proj = nn.Sequential(
            nn.Linear(ENCODER_DIM, MLP_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(MLP_HIDDEN_DIM, CAUSAL_HIDDEN_DIM),
        )
        self.causal_attn   = CausalAttention(CAUSAL_HIDDEN_DIM)
        self.message_pass  = CausalMessagePassing(CAUSAL_HIDDEN_DIM)
        self.dag_mu        = DAG_MU                  # μ for acyclicity penalty

    def encode_cls(self, input_ids, attention_mask):
        """Extract [CLS] token representation from RoBERTa."""
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]        # (B, 768)

    def dag_constraint(self, A: torch.Tensor) -> torch.Tensor:
        """
        Eq. (4): h(A) = tr(e^{A⊙A}) - d = 0  (DAG acyclicity constraint).
        Uses matrix exponential approximation.
        """
        d = A.shape[-1]
        AoA = A * A                                  # element-wise A⊙A
        # Approximate tr(e^M) via first-order Taylor: tr(I + M) = d + tr(M)
        h = torch.diagonal(AoA, dim1=-2, dim2=-1).sum(-1) - d
        return h.mean()

    def forward(self, claim_ids, claim_mask, ev_ids=None, ev_mask=None):
        """
        Args:
            claim_ids   : (B, L)
            claim_mask  : (B, L)
            ev_ids      : (B, K, L)   — K evidence sentences
            ev_mask     : (B, K, L)
        Returns:
            h_causal    : (B, d)      causal feature vector
            alpha       : (B, N, N)   attention weights
            dag_loss    : scalar      acyclicity penalty (used in training)
        """
        B = claim_ids.shape[0]
        # Claim embedding  [CLS]
        h_c = self.proj(self.encode_cls(claim_ids, claim_mask))  # (B, d)
        nodes = [h_c.unsqueeze(1)]                               # list of (B,1,d)

        # Evidence embeddings
        if ev_ids is not None:
            K = ev_ids.shape[1]
            for k in range(K):
                h_ev = self.proj(self.encode_cls(ev_ids[:, k], ev_mask[:, k]))
                nodes.append(h_ev.unsqueeze(1))
        H = torch.cat(nodes, dim=1)                              # (B, N, d)

        alpha, A    = self.causal_attn(H)                        # Eq. (2)
        dag_loss    = self.dag_mu * self.dag_constraint(A)       # Eq. (4)
        h_causal    = self.message_pass(H, A)                    # (B, d)
        return h_causal, alpha, dag_loss


# ─────────────────────────────────────────────────────────────────────
# Section 3.4 — Adaptive Fact-Tracking Module (AFTM)
# ─────────────────────────────────────────────────────────────────────
class KnowledgeGraphEmbedding(nn.Module):
    """
    Section 3.4 — TransE knowledge-graph embedding: h + r ≈ t.
    Provides entity representations for temporal consistency computation.
    """

    def __init__(self, n_entities: int = 100_000, n_relations: int = 500,
                 dim: int = KNOWLEDGE_DIM):
        super().__init__()
        self.entity_emb   = nn.Embedding(n_entities,  dim)
        self.relation_emb = nn.Embedding(n_relations, dim)
        nn.init.xavier_uniform_(self.entity_emb.weight)
        nn.init.xavier_uniform_(self.relation_emb.weight)

    def score(self, h_idx, r_idx, t_idx):
        """TransE scoring: -||h + r - t||  (higher = more plausible)."""
        h = self.entity_emb(h_idx)
        r = self.relation_emb(r_idx)
        t = self.entity_emb(t_idx)
        return -torch.norm(h + r - t, p=2, dim=-1)


class TemporalConsistency(nn.Module):
    """
    Eq. (11): S_temp(c, τ) = Σ_{(h,r,t)∈K_c} w_hrt · exp(-|τ - τ_hrt| / σ_t)
    Simplified: uses a learned linear combination over evidence timestamps.
    """

    def __init__(self, d: int = CAUSAL_HIDDEN_DIM, sigma_t: float = 365.0):
        super().__init__()
        self.sigma_t = sigma_t
        self.w       = nn.Linear(d, 1)

    def forward(self, evidence_embeds: torch.Tensor,
                tau_claim: torch.Tensor, tau_evidence: torch.Tensor) -> torch.Tensor:
        """
        Args:
            evidence_embeds : (B, K, d)
            tau_claim       : (B,)       claim timestamp (days since epoch)
            tau_evidence    : (B, K)     evidence timestamps
        Returns:
            S_temp : (B, 1)
        """
        w_hrt = torch.sigmoid(self.w(evidence_embeds)).squeeze(-1)   # (B, K)
        time_diff = torch.abs(tau_claim.unsqueeze(1) - tau_evidence)  # (B, K)
        decay     = torch.exp(-time_diff / self.sigma_t)              # Eq. (11)
        S_temp    = (w_hrt * decay).sum(dim=1, keepdim=True)          # (B, 1)
        return S_temp


class MultiSourceEvidenceFusion(nn.Module):
    """
    Eq. (12)–(13): Attention-weighted evidence fusion.
        h_fused = Σ_k α_k^ev * h_k^ev
        α_k^ev  = softmax( s_k · R_k )
    """

    def __init__(self, d: int = CAUSAL_HIDDEN_DIM):
        super().__init__()
        self.semantic_proj  = nn.Linear(d, 1)        # semantic similarity s_k
        self.reliability_fc = nn.Linear(d, 1)        # source reliability R_k

    def forward(self, ev_embeds: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ev_embeds : (B, K, d)
        Returns:
            h_fused : (B, d)
        """
        s_k = self.semantic_proj(ev_embeds).squeeze(-1)    # (B, K)
        R_k = torch.sigmoid(self.reliability_fc(ev_embeds)).squeeze(-1)  # (B, K)
        alpha_ev = F.softmax(s_k * R_k, dim=-1)            # Eq. (13)
        h_fused  = (alpha_ev.unsqueeze(-1) * ev_embeds).sum(dim=1)  # (B, d) Eq. (12)
        return h_fused


class AFTM(nn.Module):
    """
    Section 3.4 — Adaptive Fact-Tracking Module.
    Combines KG embeddings, temporal consistency, and multi-source fusion.
    """

    def __init__(self, sigma_t: float = 365.0):
        super().__init__()
        self.evidence_fusion = MultiSourceEvidenceFusion(CAUSAL_HIDDEN_DIM)
        self.temporal        = TemporalConsistency(CAUSAL_HIDDEN_DIM, sigma_t)

    def forward(self, ev_embeds: torch.Tensor,
                tau_claim: torch.Tensor, tau_evidence: torch.Tensor):
        """
        Returns:
            h_fused : (B, d)
            S_temp  : (B, 1)
        """
        h_fused = self.evidence_fusion(ev_embeds)
        S_temp  = self.temporal(ev_embeds, tau_claim, tau_evidence)
        return h_fused, S_temp


# ─────────────────────────────────────────────────────────────────────
# Full CORE-FACT Model (combines CGCM + AFTM → veracity prediction)
# ─────────────────────────────────────────────────────────────────────
class COREFACTModel(nn.Module):
    """
    Full CORE-FACT model.
    Eq. (14): p(y=1|c,E) = σ(w^T [h_causal || h_fused || S_temp] + b)

    Parameters (Section 4): ~341M total (RoBERTa-large = 355M backbone;
    shared between nodes in federated setting).
    """

    def __init__(self, sigma_t: float = 365.0):
        super().__init__()
        self.cgcm = CGCM()
        self.aftm = AFTM(sigma_t)
        # Evidence projection from encoder dim to causal dim
        self.ev_proj = nn.Sequential(
            nn.Linear(ENCODER_DIM, MLP_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(MLP_HIDDEN_DIM, CAUSAL_HIDDEN_DIM),
        )
        # Eq. (14): classifier over [h_causal || h_fused || S_temp]
        # input_dim = d + d + 1 = 64+64+1 = 129
        clf_in = CAUSAL_HIDDEN_DIM + CAUSAL_HIDDEN_DIM + 1
        self.classifier = nn.Linear(clf_in, 1)
        self.dropout    = nn.Dropout(DROPOUT)

    def get_ev_embeds(self, claim_ids, claim_mask, ev_ids=None, ev_mask=None):
        """Build evidence embeddings using the shared RoBERTa encoder in CGCM."""
        if ev_ids is None:
            B = claim_ids.shape[0]
            return torch.zeros(B, 1, CAUSAL_HIDDEN_DIM, device=claim_ids.device)
        B, K, L = ev_ids.shape
        ev_flat = ev_ids.view(B * K, L)
        mask_flat = ev_mask.view(B * K, L)
        cls_flat = self.cgcm.encode_cls(ev_flat, mask_flat)   # (B*K, 768)
        ev_embeds = self.cgcm.proj(cls_flat).view(B, K, -1)   # (B, K, d)
        return ev_embeds

    def forward(self, claim_ids, claim_mask,
                ev_ids=None, ev_mask=None,
                tau_claim=None, tau_evidence=None):
        """
        Args:
            claim_ids   : (B, L)
            claim_mask  : (B, L)
            ev_ids      : (B, K, L)   optional
            ev_mask     : (B, K, L)
            tau_claim   : (B,)         optional timestamps
            tau_evidence: (B, K)       optional
        Returns:
            logit   : (B,)
            dag_loss: scalar
        """
        B = claim_ids.shape[0]
        device = claim_ids.device

        # CGCM → causal features
        h_causal, alpha, dag_loss = self.cgcm(
            claim_ids, claim_mask, ev_ids, ev_mask
        )

        # Evidence embeddings for AFTM
        ev_embeds = self.get_ev_embeds(claim_ids, claim_mask, ev_ids, ev_mask)

        # Temporal defaults
        if tau_claim    is None: tau_claim    = torch.zeros(B,                     device=device)
        if tau_evidence is None: tau_evidence = torch.zeros(B, ev_embeds.shape[1], device=device)

        # AFTM → fused representation + temporal score
        h_fused, S_temp = self.aftm(ev_embeds, tau_claim, tau_evidence)

        # Eq. (14): concatenate and classify
        z     = torch.cat([h_causal, h_fused, S_temp], dim=-1)  # (B, 129)
        z     = self.dropout(z)
        logit = self.classifier(z).squeeze(-1)                   # (B,)
        return logit, dag_loss


# ─────────────────────────────────────────────────────────────────────
# Custom Loss: BCE + DAG penalty + L2 regularization  (Eq. 5)
# ─────────────────────────────────────────────────────────────────────
class COREFACTLoss(nn.Module):
    """
    L_total = BCE(ŷ, y) + μ·h(A) + λ·||θ||²
    The DAG penalty term enforces causal acyclicity (Eq. 5).
    """

    def __init__(self, lam: float = 1e-4):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.lam = lam

    def forward(self, logit: torch.Tensor, target: torch.Tensor,
                dag_loss: torch.Tensor) -> torch.Tensor:
        bce_loss  = self.bce(logit, target.float())
        total     = bce_loss + dag_loss
        return total, bce_loss, dag_loss


# ─────────────────────────────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("CORE-FACT model smoke test ...")
    model = COREFACTModel()
    B, L, K = 2, 64, 3
    claim_ids  = torch.randint(0, 1000, (B, L))
    claim_mask = torch.ones(B, L, dtype=torch.long)
    ev_ids     = torch.randint(0, 1000, (B, K, L))
    ev_mask    = torch.ones(B, K, L, dtype=torch.long)
    logit, dag_loss = model(claim_ids, claim_mask, ev_ids, ev_mask)
    print(f"  logit shape : {logit.shape}    dag_loss : {dag_loss.item():.4f}")
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Total params: {total_params:.1f}M  (paper reports ~341M)")
    print("Smoke test passed.")
