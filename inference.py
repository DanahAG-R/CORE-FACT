"""
inference.py — CORE-FACT Single-Claim Fact Verification
Implements Algorithm 2 from Section 3.6.
Usage:
  python inference.py --claim "The government raised corporate tax twice last year."
  python inference.py --claim "..." --evidence "Evidence sentence 1." "Evidence sentence 2."
"""

import argparse
import torch
from transformers import RobertaTokenizerFast

from config import BEST_MODEL_PATH, ENCODER_MODEL, MAX_EVIDENCE_K
from model  import COREFACTModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path: str = BEST_MODEL_PATH) -> COREFACTModel:
    ckpt  = torch.load(checkpoint_path, map_location=DEVICE)
    model = COREFACTModel().to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict(claim: str, evidence_list: list, model: COREFACTModel,
            tokenizer, max_length: int = 128) -> dict:
    """
    Algorithm 2 — CORE-FACT Inference:
      Step 1-2 : Encode claim and evidence via RoBERTa
      Step 3-4 : Compute causal attention weights, build DAG, get h_causal
      Step 5-7 : Query KG (stub), temporal consistency, fuse evidence
      Step 8-10: Concatenate, predict, threshold at 0.5
    """
    # Tokenize claim
    claim_enc = tokenizer(
        claim, max_length=max_length, padding="max_length",
        truncation=True, return_tensors="pt"
    )
    claim_ids  = claim_enc["input_ids"].to(DEVICE)
    claim_mask = claim_enc["attention_mask"].to(DEVICE)

    # Tokenize evidence (pad to MAX_EVIDENCE_K)
    ev_ids_list, ev_mask_list = [], []
    for ev in evidence_list[:MAX_EVIDENCE_K]:
        enc = tokenizer(
            ev, max_length=max_length, padding="max_length",
            truncation=True, return_tensors="pt"
        )
        ev_ids_list.append(enc["input_ids"])
        ev_mask_list.append(enc["attention_mask"])

    if ev_ids_list:
        ev_ids  = torch.cat(ev_ids_list,  dim=0).unsqueeze(0).to(DEVICE)  # (1,K,L)
        ev_mask = torch.cat(ev_mask_list, dim=0).unsqueeze(0).to(DEVICE)
    else:
        ev_ids = ev_mask = None

    logit, dag_loss = model(claim_ids, claim_mask, ev_ids, ev_mask)
    prob  = torch.sigmoid(logit).item()
    label = int(prob > 0.5)

    return {
        "claim":        claim,
        "evidence":     evidence_list,
        "probability":  round(prob, 4),
        "label":        label,
        "verdict":      "TRUE" if label == 1 else "FALSE",
        "dag_penalty":  round(dag_loss.item(), 6),
    }


def visualize_result(result: dict):
    """Print a formatted inference result to console."""
    verdict_color = "\033[92m" if result["label"] == 1 else "\033[91m"
    reset = "\033[0m"
    bar = "─" * 60
    print(f"\n{bar}")
    print(f"  CORE-FACT Fact Verification  (Algorithm 2)")
    print(bar)
    print(f"  Claim   : {result['claim']}")
    if result["evidence"]:
        for i, ev in enumerate(result["evidence"], 1):
            print(f"  Evidence {i}: {ev}")
    print(bar)
    print(f"  Probability : {result['probability']:.4f}")
    print(f"  Verdict     : {verdict_color}{result['verdict']}{reset}")
    print(f"  DAG penalty : {result['dag_penalty']:.6f}")
    print(bar + "\n")


def main():
    parser = argparse.ArgumentParser(description="CORE-FACT Inference")
    parser.add_argument("--claim",      required=True, type=str,
                        help="The claim text to verify")
    parser.add_argument("--evidence",   nargs="*", default=[],
                        help="Optional evidence sentences")
    parser.add_argument("--checkpoint", default=BEST_MODEL_PATH)
    args = parser.parse_args()

    print("Loading model ...")
    model     = load_model(args.checkpoint)
    tokenizer = RobertaTokenizerFast.from_pretrained(ENCODER_MODEL)

    result = predict(args.claim, args.evidence, model, tokenizer)
    visualize_result(result)


if __name__ == "__main__":
    main()
