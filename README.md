# CORE-FACT: Causal Optimization and Reliability-Enhanced Framework for Fact-Tracking

**Paper**: *Causal Optimization and Reliability-Enhanced Fact-Tracking: An NLP*

*Approach to Detecting Misinformation in Decentralized Online Social Behavior* 
**Journal**: Information, Mdpi, 2026  
**Acknowledgement**: Deanship of Scientific Research, Shaqra University, Saudi Arabia

\---

## Abstract

CORE-FACT is a unified federated learning framework for privacy-preserving, interpretable misinformation detection. It combines (1) causal graph construction via variational attention, (2) Byzantine-resilient reliability-weighted federated optimization with adaptive trust scoring, and (3) adaptive fact-tracking with knowledge-graph embeddings and temporal consistency verification. CORE-FACT achieves **94.7% accuracy on LIAR** and **96.3% on FEVER**, outperforming state-of-the-art by up to 4.8%, with 98.2% Byzantine robustness and 99.3% privacy preservation at ε=1.0.

\---

## Architecture

```
Input (Claim + Evidence)
        │
┌───────▼───────┐     ┌────────────────────────┐     ┌──────────────────────┐
│     CGCM      │────▶│        RWFOM           │────▶│       AFTM           │
│  Causal Graph │     │  Reliability-Weighted  │     │  Adaptive Fact-      │
│  Construction │     │  Federated Optim.      │     │  Tracking Module     │
│  Module       │     │  (Byzantine-resilient) │     │  (KG + Temporal)     │
└───────────────┘     └────────────────────────┘     └──────────┬───────────┘
                                                                 │
                                                     Veracity Prediction
                                                     p(y=1|c,E) = σ(w·z + b)
```

Three-tier architecture (Section 3):

* **CGCM**: RoBERTa-large encoder → 2-layer MLP projection (d=64) → variational causal attention → DAG construction (Eq. 2–5)
* **RWFOM**: Adaptive trust scoring (Eq. 6–7) → Byzantine-resilient coordinate-wise median aggregation (Eq. 8) → local optimization with cosine-annealed LR (Eq. 9–10)
* **AFTM**: TransE KG embeddings → temporal consistency (Eq. 11) → multi-source evidence fusion (Eq. 12–13) → veracity prediction (Eq. 14)

\---

## Datasets

|Dataset|Total Claims|Task|Download|
|-|-|-|-|
|LIAR|12,836|Binary fact verification|[Kaggle](https://www.kaggle.com/datasets/doanquanvietnamca/liar-dataset)|
|FEVER|185,445|Claim verification against Wikipedia|[Kaggle](https://www.kaggle.com/datasets/himanshu911/fevercsv)|

### File placement

```
data/
├── liar/
│   ├── train.tsv
│   ├── valid.tsv
│   └── test.tsv
└── fever/
    ├── fever\_train.csv
    ├── fever\_val.csv
    └── fever\_test.csv
```

### Download via Kaggle CLI

```bash
# Requires: pip install kaggle \&\& \~/.kaggle/kaggle.json
python dataset.py
```

\---

## Installation

```bash
pip install -r requirements.txt
```

**Hardware**: Paper uses 4× NVIDIA A100 (40GB). Single GPU supported with reduced batch size.

\---

## Training

```bash
# Federated training on LIAR (20 nodes, 200 rounds, non-IID Dirichlet α=0.5)
python train.py --dataset liar

# Federated training on FEVER
python train.py --dataset fever

# Monitor training
tensorboard --logdir results/tensorboard
```

**Key hyperparameters** (Section 4 / Appendix A):

|Parameter|Value|Description|
|-|-|-|
|η₀|2×10⁻⁵|Initial learning rate (cosine annealing)|
|Batch size|32/node|Per-node batch size|
|T|200|Global communication rounds|
|Local epochs|5|Local training passes per round|
|β|0.9|Trust score momentum|
|γ|0.1|Quality measure sensitivity|
|τ\_min|0.3|Byzantine filter threshold|
|ε|1.0|Differential privacy budget|
|δ|10⁻⁵|Privacy failure probability|

\---

## Evaluation

```bash
# Evaluate on LIAR test set
python evaluate.py --dataset liar

# Evaluate on FEVER test set
python evaluate.py --dataset fever
```

Produces: metrics JSON, confusion matrix PNG, ROC curve PNG.

\---

## Inference

```bash
# Single claim verification
python inference.py --claim "The government raised corporate tax levels twice last fiscal year."

# With evidence
python inference.py \\
  --claim "The government raised corporate tax levels twice last fiscal year." \\
  --evidence "The administration announced a tax reduction policy in Q2." \\
              "Corporate tax rates were unchanged through both fiscal quarters."
```

\---

## Results

### Table 3: Performance Comparison

|Method|LIAR Acc|LIAR F1|FEVER Acc|FEVER F1|Latency (ms)|
|-|-|-|-|-|-|
|BERT-base|0.847|0.845|0.891|0.890|42.3|
|RoBERTa-large|0.873|0.872|0.914|0.914|51.7|
|GEAR|0.881|0.880|0.927|0.926|58.9|
|FedAvg|0.839|0.838|0.876|0.875|39.1|
|Byzantine-robust FL|0.893|0.892|0.921|0.921|46.8|
|Causal-BERT|0.912|0.911|0.935|0.935|63.5|
|**CORE-FACT (Ours)**|**0.947**|**0.946**|**0.963**|**0.961**|**48.9**|

### Table 5: Byzantine Resilience (LIAR)

|Method|0%|10%|20%|30%|40%|
|-|-|-|-|-|-|
|FedAvg|0.839|0.781|0.724|0.673|0.612|
|Byzantine-robust FL|0.893|0.879|0.852|0.814|0.763|
|**CORE-FACT (Ours)**|**0.947**|**0.943**|**0.937**|**0.931**|**0.903**|

\---

## Folder Structure

```
CORE-FACT\_Implementation/
├── figures/                   ← Paper figures (HD PNG)
│   ├── fig01\_corefact\_framework\_overview.png
│   ├── fig02\_training\_loss\_convergence.png
│   ├── fig03\_accuracy\_comparison\_liar.png
│   ├── fig04\_confusion\_matrices.png
│   ├── fig05\_roc\_curves.png
│   ├── fig06\_byzantine\_resilience.png
│   ├── fig07\_privacy\_utility\_tradeoff.png
│   ├── table01\_performance\_comparison.png
│   └── table02\_byzantine\_attack\_accuracy.png
├── data/                      ← Dataset files (see Download)
├── checkpoints/               ← Saved model weights
├── results/                   ← Evaluation outputs
├── notebooks/
│   └── demo.ipynb             ← Step-by-step walkthrough
├── config.py                  ← All hyperparameters
├── dataset.py                 ← Data loading \& federated partitioning
├── model.py                   ← CORE-FACT model (CGCM + AFTM)
├── train.py                   ← Federated training (Algorithm 1)
├── evaluate.py                ← Test set evaluation (Table 3)
├── inference.py               ← Single-claim verification (Algorithm 2)
├── utils.py                   ← Helpers, metrics, visualization
├── requirements.txt
└── README.md
```

\---

## Citation

```
@article{corefact2026,
  title   = {Causal Optimization and Reliability-Enhanced Fact-Tracking: An NLP

Approach to Detecting Misinformation in Decentralized Online Social Behavior},
  journal = {Information, MDPI},
  volume  = {volume},
  year    = {2026}
}
```

